use scarp::{
    diagnostics::DiagnosticKind as Kind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    numeric::{self, Builtin as B},
    value::{Value, ValueType, MAX_TEXT_BYTES},
    ExecutionOptions, RunError,
};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

const UNARY: [(&str, B); 2] = [
    ("text_trim_start", B::TextTrimStart),
    ("text_trim_end", B::TextTrimEnd),
];
const BINARY: [(&str, B); 2] = [
    ("text_remove_prefix", B::TextRemovePrefix),
    ("text_remove_suffix", B::TextRemoveSuffix),
];

fn host(function: B, arguments: &[Value]) -> Value {
    numeric::evaluate(function, arguments, u64::MAX).unwrap()
}

fn text(function: B, input: &str, affix: &str) -> Value {
    host(function, &[Value::from(input), Value::from(affix)])
}

fn output(source: &str) -> String {
    let mut stdout = Vec::new();
    scarp::run(source, &mut stdout).unwrap();
    String::from_utf8(stdout).unwrap()
}

fn shared(before: &Value, after: Value) {
    let (Value::String(before), Value::String(after)) = (before, after) else {
        panic!("expected strings");
    };
    assert!(Arc::ptr_eq(before, &after));
}

#[test]
fn public_signatures_have_exact_types_and_arity() {
    for (name, function) in UNARY.into_iter().chain(BINARY) {
        let parameters = if UNARY.iter().any(|(_, candidate)| *candidate == function) {
            vec![ValueType::String]
        } else {
            vec![ValueType::String, ValueType::String]
        };
        assert_eq!(B::from_name(name), Some(function));
        assert_eq!(function.parameter_types(), parameters);
        assert_eq!(function.result_type(), ValueType::String);
        assert!(function.accepts_arity(parameters.len()));
        assert!(!function.accepts_arity(parameters.len() + 1));
        assert_eq!(
            numeric::evaluate(function, &[], 100).unwrap_err().kind,
            Kind::CallArguments,
            "{name}"
        );
        for position in 0..parameters.len() {
            let mut wrong = vec![Value::from("x"); parameters.len()];
            wrong[position] = Value::Integer(1);
            assert_eq!(
                numeric::evaluate(function, &wrong, 100).unwrap_err().kind,
                Kind::TypeMismatch,
                "{name}, argument {position}"
            );
        }
    }
}

#[test]
fn one_sided_trim_covers_unicode_whitespace_without_touching_the_other_side() {
    // Unicode White_Space scalars; BOM, combining marks and format characters
    // are tested separately because visually blank does not mean whitespace.
    let whitespace = [
        '\u{0009}', '\u{000a}', '\u{000b}', '\u{000c}', '\u{000d}', '\u{0020}', '\u{0085}',
        '\u{00a0}', '\u{1680}', '\u{2000}', '\u{2001}', '\u{2002}', '\u{2003}', '\u{2004}',
        '\u{2005}', '\u{2006}', '\u{2007}', '\u{2008}', '\u{2009}', '\u{200a}', '\u{2028}',
        '\u{2029}', '\u{202f}', '\u{205f}', '\u{3000}',
    ];
    let center = "e\u{301}\0\u{1f642}";
    for ch in whitespace {
        let input = format!("{ch}{center}{ch}");
        assert_eq!(
            host(B::TextTrimStart, &[Value::from(input.as_str())]).as_str(),
            Some(format!("{center}{ch}").as_str()),
            "U+{:04X}",
            ch as u32,
        );
        assert_eq!(
            host(B::TextTrimEnd, &[Value::from(input.as_str())]).as_str(),
            Some(format!("{ch}{center}").as_str()),
            "U+{:04X}",
            ch as u32,
        );
    }
    let all: String = whitespace.into_iter().collect();
    for (_, builtin) in UNARY {
        assert_eq!(
            host(builtin, &[Value::from(all.as_str())]).as_str(),
            Some("")
        );
    }
    let input = format!("{all}a  b{all}");
    assert_eq!(
        host(B::TextTrimStart, &[Value::from(input.as_str())]).as_str(),
        Some(format!("a  b{all}").as_str())
    );
    assert_eq!(
        host(B::TextTrimEnd, &[Value::from(input)]).as_str(),
        Some(format!("{all}a  b").as_str())
    );
}

#[test]
fn trim_preserves_non_whitespace_at_the_boundary() {
    for ch in [
        '\0', '\u{180e}', '\u{200b}', '\u{200c}', '\u{200d}', '\u{2060}', '\u{feff}', '\u{301}',
    ] {
        let text = format!("{ch} \u{1f30d} {ch}");
        let input = Value::from(text.as_str());
        for (_, builtin) in UNARY {
            let after = numeric::evaluate_with_text_limit(
                builtin,
                std::slice::from_ref(&input),
                text.len() as u64,
                0,
            )
            .unwrap();
            assert_eq!(after.as_str(), Some(text.as_str()));
            shared(&input, after);
        }
    }
}

#[test]
fn affix_removal_is_exact_once_and_unicode_safe() {
    for (input, affix, prefix, suffix) in [
        ("", "", "", ""),
        ("abc", "", "abc", "abc"),
        ("", "abc", "", ""),
        ("abc", "abc", "", ""),
        ("aaaaa", "aa", "aaa", "aaa"),
        ("abXab", "ab", "Xab", "abX"),
        ("xaba", "ab", "xaba", "xaba"),
        ("abx", "abc", "abx", "abx"),
        ("a\0b\0", "\0", "a\0b\0", "a\0b"),
        ("\0\0z", "\0", "\0z", "\0\0z"),
        (
            "\u{1f30d}e\u{301}",
            "\u{1f30d}",
            "e\u{301}",
            "\u{1f30d}e\u{301}",
        ),
        ("e\u{301}", "\u{e9}", "e\u{301}", "e\u{301}"),
        (
            "\u{e9}x\u{e9}",
            "e\u{301}",
            "\u{e9}x\u{e9}",
            "\u{e9}x\u{e9}",
        ),
        ("Aaa", "a", "Aaa", "Aa"),
        ("\r\nX\r\n", "\r\n", "X\r\n", "\r\nX"),
    ] {
        assert_eq!(
            text(B::TextRemovePrefix, input, affix).as_str(),
            Some(prefix),
            "{input:?} / {affix:?}"
        );
        assert_eq!(
            text(B::TextRemoveSuffix, input, affix).as_str(),
            Some(suffix),
            "{input:?} / {affix:?}"
        );
    }
}

fn strings(alphabet: &[char], depth: usize) -> Vec<String> {
    let mut all = vec![String::new()];
    let mut current = all.clone();
    for _ in 0..depth {
        let mut next = Vec::new();
        for prefix in &current {
            for &ch in alphabet {
                let mut word = prefix.clone();
                word.push(ch);
                next.push(word);
            }
        }
        all.extend(next.iter().cloned());
        current = next;
    }
    all
}

fn scalar_affix_oracle(text: &str, affix: &str, suffix: bool) -> String {
    let characters: Vec<_> = text.chars().collect();
    let pattern: Vec<_> = affix.chars().collect();
    if pattern.len() > characters.len() {
        return text.to_owned();
    }
    let begin = if suffix {
        characters.len() - pattern.len()
    } else {
        0
    };
    if !pattern
        .iter()
        .enumerate()
        .all(|(i, &x)| characters[begin + i] == x)
    {
        return text.to_owned();
    }
    characters
        .iter()
        .enumerate()
        .filter(|(i, _)| *i < begin || *i >= begin + pattern.len())
        .map(|(_, ch)| *ch)
        .collect()
}

#[test]
fn exhaustive_small_affixes_match_independent_scalar_oracle() {
    let alphabet = ['a', 'b', '\0', '\u{301}', '\u{2003}', '\u{1f642}'];
    let texts = strings(&alphabet, 3);
    let affixes = strings(&alphabet, 2);
    for input in &texts {
        for affix in &affixes {
            for (builtin, suffix) in [(B::TextRemovePrefix, false), (B::TextRemoveSuffix, true)] {
                let expected = scalar_affix_oracle(input, affix, suffix);
                let arguments = [Value::from(input.as_str()), Value::from(affix.as_str())];
                let materialized = expected != *input;
                let budget = affix.len().max(1) as u64
                    + if materialized {
                        expected.len().max(1) as u64
                    } else {
                        0
                    };
                let payload = if materialized { expected.len() } else { 0 };
                let actual =
                    numeric::evaluate_with_text_limit(builtin, &arguments, budget, payload)
                        .unwrap();
                assert_eq!(actual.as_str(), Some(expected.as_str()));
                if !materialized {
                    shared(&arguments[0], actual);
                }
            }
        }
    }
}

#[test]
fn exact_work_and_payload_boundaries_cover_changed_and_empty_results() {
    for (builtin, input, affix, expected) in [
        (B::TextTrimStart, "\u{2003}\0x ", None, "\0x "),
        (B::TextTrimEnd, " x\u{3000}", None, " x"),
        (B::TextTrimStart, "\u{3000}\t", None, ""),
        (B::TextTrimEnd, " \n", None, ""),
        (
            B::TextRemovePrefix,
            "\u{1f30d}e\u{301}",
            Some("\u{1f30d}"),
            "e\u{301}",
        ),
        (
            B::TextRemoveSuffix,
            "\0\u{e9}\u{3000}",
            Some("\u{3000}"),
            "\0\u{e9}",
        ),
        (B::TextRemovePrefix, "abc", Some("abc"), ""),
        (B::TextRemoveSuffix, "abc", Some("abc"), ""),
    ] {
        let mut args = vec![Value::from(input)];
        let scan = if let Some(affix) = affix {
            args.push(Value::from(affix));
            affix.len().max(1)
        } else {
            input.len().max(1)
        };
        let work = (scan + expected.len().max(1)) as u64;
        let result =
            numeric::evaluate_with_text_limit(builtin, &args, work, expected.len()).unwrap();
        assert_eq!(result.as_str(), Some(expected));
        let (Value::String(before), Value::String(after)) = (&args[0], result) else {
            panic!("expected strings");
        };
        assert!(!Arc::ptr_eq(before, &after));
        assert_eq!(
            numeric::evaluate_with_text_limit(builtin, &args, work - 1, expected.len())
                .unwrap_err()
                .kind,
            Kind::ExecutionLimit,
            "{input:?}"
        );
        if !expected.is_empty() {
            assert_eq!(
                numeric::evaluate_with_text_limit(builtin, &args, work, expected.len() - 1)
                    .unwrap_err()
                    .kind,
                Kind::TextConstruction
            );
        }
    }
}

#[test]
fn unchanged_values_charge_comparison_work_but_not_payload() {
    for (builtin, input, affix) in [
        (B::TextTrimStart, "x  ", None),
        (B::TextTrimEnd, "  x", None),
        (B::TextTrimStart, "", None),
        (B::TextTrimEnd, "", None),
        (B::TextRemovePrefix, "abc", Some("")),
        (B::TextRemoveSuffix, "abc", Some("")),
        (B::TextRemovePrefix, "xabc", Some("abc")),
        (B::TextRemoveSuffix, "abcx", Some("abc")),
        (B::TextRemovePrefix, "a", Some("longer")),
        (B::TextRemoveSuffix, "a", Some("longer")),
    ] {
        let mut args = vec![Value::from(input)];
        let work = if let Some(pattern) = affix {
            args.push(Value::from(pattern));
            pattern.len().max(1)
        } else {
            input.len().max(1)
        } as u64;
        let result = numeric::evaluate_with_text_limit(builtin, &args, work, 0).unwrap();
        shared(&args[0], result);
        assert_eq!(
            numeric::evaluate_with_text_limit(builtin, &args, work - 1, 0)
                .unwrap_err()
                .kind,
            Kind::ExecutionLimit
        );
    }
}

#[test]
fn maximum_length_input_charges_only_result_payload() {
    let input = "x".repeat(MAX_TEXT_BYTES);
    let result_bytes = MAX_TEXT_BYTES - 1;
    let args = [Value::from(input), Value::from("x")];
    for (_, builtin) in BINARY {
        let result =
            numeric::evaluate_with_text_limit(builtin, &args, MAX_TEXT_BYTES as u64, result_bytes)
                .unwrap();
        assert_eq!(result.as_str().unwrap().len(), result_bytes);
        assert_eq!(
            numeric::evaluate_with_text_limit(
                builtin,
                &args,
                MAX_TEXT_BYTES as u64,
                result_bytes - 1,
            )
            .unwrap_err()
            .kind,
            Kind::TextConstruction
        );
    }
}

#[test]
fn source_functions_contracts_defaults_and_immutable_aliases() {
    let source = r#"
        pure funcra clean(s: string = "  prefix:payload!  ")->string
            ensures text_len(result) == 7; {
            return text_remove_suffix(
                text_remove_prefix(text_trim_end(text_trim_start(s)), "prefix:"),
                "!");
        }
        var source = "  prefix:payload!  ";
        bind snapshot = source;
        source = clean(source);
        print(source,clean(),snapshot== "  prefix:payload!  ");
    "#;
    assert_eq!(output(source), "payload payload true\n");
    for (name, _) in UNARY.into_iter().chain(BINARY) {
        let shadow =
            format!("pure funcra {name}(n:integer)->integer{{return n+1;}} print({name}(9));");
        assert_eq!(output(&shadow), "10\n");
    }
}

#[test]
fn source_calls_reject_bad_arity_and_types_statically() {
    for (source, kind) in [
        ("print(text_trim_start(1));", Kind::TypeMismatch),
        ("print(text_trim_end(true));", Kind::TypeMismatch),
        ("print(text_remove_prefix(1,\"x\"));", Kind::TypeMismatch),
        ("print(text_remove_suffix(\"x\",1));", Kind::TypeMismatch),
        ("print(text_trim_start());", Kind::CallArguments),
        ("print(text_trim_end(\"x\",\"y\"));", Kind::CallArguments),
        ("print(text_remove_prefix(\"x\"));", Kind::CallArguments),
        (
            "print(text_remove_suffix(\"x\",\"y\",\"z\"));",
            Kind::CallArguments,
        ),
    ] {
        assert_eq!(scarp::compile(source).unwrap_err().kind, kind, "{source}");
    }
}

#[test]
fn source_text_budget_and_failed_execution_are_atomic() {
    let source =
        r#"print(9); eprint(8); bind x="abc!"; bind a="!"; print(text_remove_suffix(x,a));"#;
    let exact = ExecutionOptions {
        max_text_bytes: 8,
        ..ExecutionOptions::default()
    };
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::check_with_options(source, exact).unwrap();
    scarp::run_with_io_and_options(source, &mut out, &mut err, exact).unwrap();
    assert_eq!(out, b"9\nabc\n");
    assert_eq!(err, b"8\n");
    let insufficient = ExecutionOptions {
        max_text_bytes: 7,
        ..ExecutionOptions::default()
    };
    let expected = scarp::check_with_options(source, insufficient).unwrap_err();
    assert_eq!(expected.kind, Kind::TextConstruction);
    out.clear();
    err.clear();
    let RunError::Diagnostic(actual) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, insufficient).unwrap_err()
    else {
        panic!("expected diagnostic")
    };
    assert_eq!(actual, expected);
    assert!(out.is_empty() && err.is_empty());

    let unchanged = r#"bind x="abc!"; bind a="?"; print(text_remove_suffix(x,a));"#;
    let quota = ExecutionOptions {
        max_text_bytes: 5,
        ..ExecutionOptions::default()
    };
    assert!(scarp::check_with_options(unchanged, quota).is_ok());
    let skipped = r#"if false { print(text_remove_prefix("abc","a")); }"#;
    assert!(scarp::check_with_options(
        skipped,
        ExecutionOptions {
            max_text_bytes: 0,
            ..ExecutionOptions::default()
        }
    )
    .is_ok());
}

#[test]
fn module_runtime_support_and_owning_diagnostic_spans() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "main.srp",
            r#"import "lib.srp" as lib; print(lib.clean("  x")); "#,
        )
        .unwrap();
    loader
        .insert(
            "lib.srp",
            r#"pub pure funcra clean(s:string)->string{return text_trim_start(s);}"#,
        )
        .unwrap();
    let compiled =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    compiled
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, b"x\n");
    assert!(err.is_empty());
    let error = compiled
        .check(ExecutionOptions {
            max_text_bytes: 3,
            ..ExecutionOptions::default()
        })
        .unwrap_err();
    assert_eq!(error.diagnostic.kind, Kind::TextConstruction);
    assert!(error.render().contains("lib.srp:"));
    assert!(error.render().contains("main.srp:"));
}

#[test]
fn module_constant_calls_and_native_backends_remain_explicitly_rejected() {
    for expression in [
        r#"text_trim_start(" a")"#,
        r#"text_trim_end("a ")"#,
        r#"text_remove_prefix("ab","a")"#,
        r#"text_remove_suffix("ab","b")"#,
    ] {
        let mut loader = MemorySourceLoader::new();
        loader
            .insert("main.srp", r#"import "lib.srp" as lib; print(lib.value);"#)
            .unwrap();
        loader
            .insert("lib.srp", &format!("pub bind value={expression};"))
            .unwrap();
        assert_eq!(
            modules::compile_with_loader("main.srp", &loader, ModuleLimits::default())
                .unwrap_err()
                .diagnostic
                .kind,
            Kind::ModuleSyntax
        );
        let source = format!("print({expression});");
        assert_eq!(
            scarp::c_backend::emit_c(&source).unwrap_err().kind,
            Kind::NativeUnsupported
        );
        assert_eq!(
            scarp::native_object::emit_elf64_integer_kernel(&source)
                .unwrap_err()
                .kind,
            Kind::NativeUnsupported
        );
    }
}

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new(source: &str) -> Self {
        let directory = std::env::temp_dir().join(format!(
            "scarp-text-affix-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let file = directory.join("affix example.srp");
        fs::write(&file, source).unwrap();
        Self(file)
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .args(args)
            .arg(&self.0)
            .output()
            .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(self.0.parent().unwrap());
    }
}

#[test]
fn cli_modes_and_quota_gates_preserve_exact_output() {
    let input = Fixture::new(r#"print(text_remove_prefix(text_trim_start("  @x"),"@"));"#);
    for mode in ["verify", "check"] {
        let result = input.run(&[mode]);
        assert!(result.status.success());
        assert!(result.stdout.is_empty() && result.stderr.is_empty());
    }
    for mode in ["exec", "run"] {
        let result = input.run(&[mode]);
        assert!(result.status.success());
        assert_eq!(result.stdout, b"x\n");
        assert!(result.stderr.is_empty());
    }
    let input = Fixture::new(
        r#"print(9); eprint(8); bind x="abc!"; bind a="!"; print(text_remove_suffix(x,a));"#,
    );
    for mode in ["exec", "check"] {
        let result = input.run(&[mode, "--max-text-bytes", "7", "--diagnostic-format=json"]);
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains("E0048"), "{stderr}");
    }
}
