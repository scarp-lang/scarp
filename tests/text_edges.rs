use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    modules::{self, MemorySourceLoader, ModuleLimits},
    numeric::{self, Builtin as B},
    value::{Value, ValueType},
    ExecutionOptions, RunError,
};
use std::sync::Arc;

const OPERATIONS: [(&str, B, &[ValueType]); 4] = [
    ("text_trim_start", B::TextTrimStart, &[ValueType::String]),
    ("text_trim_end", B::TextTrimEnd, &[ValueType::String]),
    (
        "text_strip_prefix",
        B::TextStripPrefix,
        &[ValueType::String, ValueType::String],
    ),
    (
        "text_strip_suffix",
        B::TextStripSuffix,
        &[ValueType::String, ValueType::String],
    ),
];

fn evaluate(
    op: B,
    text: &str,
    affix: Option<&str>,
    work: u64,
    bytes: usize,
) -> Result<Value, Diagnostic> {
    let args: Vec<_> = std::iter::once(Value::from(text))
        .chain(affix.map(Value::from))
        .collect();
    numeric::evaluate_with_text_limit(op, &args, work, bytes)
}

fn options(bytes: usize) -> ExecutionOptions {
    ExecutionOptions {
        max_text_bytes: bytes,
        ..ExecutionOptions::default()
    }
}

fn assert_changed(op: B, text: &str, affix: Option<&str>, expected: &str) {
    let initial = affix.unwrap_or(text).len().max(1) as u64;
    let bytes = expected.len();
    let work = initial + bytes.max(1) as u64;
    assert_eq!(
        evaluate(op, text, affix, work, bytes).unwrap().as_str(),
        Some(expected)
    );
    assert_eq!(
        evaluate(op, text, affix, work - 1, bytes).unwrap_err().kind,
        Kind::ExecutionLimit
    );
    if bytes > 0 {
        assert_eq!(
            evaluate(op, text, affix, work, bytes - 1).unwrap_err().kind,
            Kind::TextConstruction
        );
        assert_eq!(
            evaluate(op, text, affix, initial - 1, bytes - 1)
                .unwrap_err()
                .kind,
            Kind::ExecutionLimit
        );
        assert_eq!(
            evaluate(op, text, affix, initial, bytes - 1)
                .unwrap_err()
                .kind,
            Kind::TextConstruction
        );
    }
}

#[test]
fn one_sided_whitespace_uses_the_explicit_unicode_white_space_set() {
    let white_space = [
        '\t', '\n', '\u{b}', '\u{c}', '\r', ' ', '\u{85}', '\u{a0}', '\u{1680}', '\u{2000}',
        '\u{2001}', '\u{2002}', '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}', '\u{2007}',
        '\u{2008}', '\u{2009}', '\u{200a}', '\u{2028}', '\u{2029}', '\u{202f}', '\u{205f}',
        '\u{3000}',
    ];
    let padding: String = white_space.into_iter().collect();
    let interior = "सं🌍\u{301}\0न";
    let both = format!("{padding}{interior}{padding}");
    assert_changed(
        B::TextTrimStart,
        &both,
        None,
        &format!("{interior}{padding}"),
    );
    assert_changed(B::TextTrimEnd, &both, None, &format!("{padding}{interior}"));
    assert_changed(B::TextTrim, &both, None, interior);
    for marker in ['\u{180e}', '\u{200b}', '\u{feff}', '\0', '\u{301}'] {
        let interior = format!("{marker}{padding}{interior}");
        let start = format!("{padding}{interior}{marker}");
        let end = format!("{marker}{interior}{padding}");
        assert_changed(
            B::TextTrimStart,
            &start,
            None,
            &format!("{interior}{marker}"),
        );
        assert_changed(B::TextTrimEnd, &end, None, &format!("{marker}{interior}"));
    }
}

#[test]
fn affixes_match_once_and_keep_case_sensitive_unnormalized_utf8() {
    for (op, text, affix, expected) in [
        (B::TextStripPrefix, "🌍🌍न", "🌍", "🌍न"),
        (B::TextStripSuffix, "न🌍🌍", "🌍", "न🌍"),
        (B::TextStripPrefix, "\u{feff}é", "\u{feff}", "é"),
        (B::TextStripSuffix, "क\0", "\0", "क"),
        (B::TextStripSuffix, "éa\u{301}", "\u{301}", "éa"),
        (B::TextStripPrefix, "éééé", "ééé", "é"),
        (B::TextStripSuffix, "éééé", "ééé", "é"),
        (B::TextTrimStart, "\u{3000}\t", "", ""),
        (B::TextTrimEnd, "\t\u{3000}", "", ""),
        (B::TextStripPrefix, "न", "न", ""),
        (B::TextStripSuffix, "न", "न", ""),
    ] {
        let affix = matches!(op, B::TextStripPrefix | B::TextStripSuffix).then_some(affix);
        assert_changed(op, text, affix, expected);
    }
}

#[test]
fn every_non_edit_shares_original_even_at_zero_payload_budget() {
    for (op, text, affix, work) in [
        (B::TextTrimStart, "é ", None, 3),
        (B::TextTrimEnd, " é", None, 3),
        (B::TextTrimStart, "", None, 1),
        (B::TextTrimEnd, "", None, 1),
        (B::TextStripPrefix, "", Some("🌍"), 1),
        (B::TextStripSuffix, "🌍", Some("🌍🌍"), 1),
        (B::TextStripPrefix, "É", Some("é"), 2),
        (B::TextStripSuffix, "é", Some("e\u{301}"), 1),
        (B::TextStripPrefix, "e\u{301}", Some("é"), 2),
        (B::TextStripSuffix, "🌍", Some(""), 1),
        (B::TextStripPrefix, "🌍", Some(""), 1),
        (B::TextStripPrefix, "abc", Some("b"), 1),
        (B::TextStripSuffix, "abc", Some("b"), 1),
    ] {
        let original = Value::from(text);
        let args: Vec<_> = std::iter::once(original.clone())
            .chain(affix.map(Value::from))
            .collect();
        let result = numeric::evaluate_with_text_limit(op, &args, work, 0).unwrap();
        let (Value::String(left), Value::String(right)) = (&original, result) else {
            panic!("expected existing text value");
        };
        assert!(Arc::ptr_eq(left, &right));
        assert_eq!(
            evaluate(op, text, affix, work - 1, 0).unwrap_err().kind,
            Kind::ExecutionLimit
        );
    }
}

#[test]
fn published_signatures_and_native_boundary_are_explicit() {
    for (name, op, arguments) in OPERATIONS {
        assert_eq!(B::from_name(name), Some(op));
        assert_eq!(op.parameter_types(), arguments);
        assert_eq!(op.result_type(), ValueType::String);
        let wrong_type = if arguments.len() == 1 {
            format!("{name}(1)")
        } else {
            format!("{name}(\"a\",1)")
        };
        assert_eq!(
            scarp::compile(&format!("print({wrong_type});"))
                .unwrap_err()
                .kind,
            Kind::TypeMismatch
        );
        assert_eq!(
            scarp::compile(&format!("print({name}());"))
                .unwrap_err()
                .kind,
            Kind::CallArguments
        );
        let arguments = if arguments.len() == 1 {
            "\"a\""
        } else {
            "\"a\",\"a\""
        };
        let source = format!("print({name}({arguments}));");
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

#[test]
fn application_can_chain_parsing_normalization_and_typed_defaults() {
    let source = r#"
        pure funcra parse(source: string="　tag:🌍🌍.txt	")->string
            ensures text_starts_with(result, "🌍");
        {
            bind leading = text_trim_start(source);
            bind trailing = text_trim_end(leading);
            return text_strip_suffix(text_strip_prefix(trailing, "tag:"), ".txt");
        }
        print(parse());
        pure funcra text_trim_end(s: string)->string{return s;}
        print(text_bytes(text_trim_end("yo	")));
    "#;
    // Shadowing applies to the whole file, so use separate executable source.
    let (parser, shadow) = source
        .split_once("        pure funcra text_trim_end")
        .unwrap();
    let mut output = Vec::new();
    scarp::run(parser, &mut output).unwrap();
    assert_eq!(output, "🌍🌍\n".as_bytes());
    output.clear();
    scarp::run(&format!("pure funcra text_trim_end{shadow}"), &mut output).unwrap();
    assert_eq!(output, b"3\n");
}

#[test]
fn module_failure_uses_call_site_and_preserves_both_streams() {
    let main =
        "import \"lib.srp\" as lib; print(\"pending\"); eprint(\"pending\"); print(lib.cut());";
    let lib =
        "// 🚇\r\npub pure funcra cut()->string{return text_strip_prefix(\"tag:🌍\", \"tag:\");}";
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", main).unwrap();
    loader.insert("lib.srp", lib).unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    // Both literals cost 12 bytes; the retained scalar costs 4 more.
    let modules::ModuleRunError::Diagnostic(failure) = program
        .execute(&mut out, &mut err, options(15))
        .unwrap_err()
    else {
        panic!("expected text allocation diagnostic");
    };
    assert_eq!(failure.diagnostic.kind, Kind::TextConstruction);
    let location = failure
        .sources
        .locate_span(failure.diagnostic.span)
        .unwrap();
    assert!(failure.sources.files()[location.source]
        .name
        .ends_with("lib.srp"));
    assert!(out.is_empty() && err.is_empty());
    program.execute(&mut out, &mut err, options(16)).unwrap();
    assert_eq!(out, "pending\n🌍\n".as_bytes());
    assert_eq!(err, b"pending\n");
}

#[test]
fn completed_edits_do_not_refund_cumulative_payload() {
    let source = r#"bind s=" 🌍 "; repeat 2 as i {bind x=text_trim_start(s);} print(s);"#;
    // One six-byte literal plus two five-byte intermediate values.
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(failure) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options(15)).unwrap_err()
    else {
        panic!("expected text allocation diagnostic");
    };
    assert_eq!(failure.kind, Kind::TextConstruction);
    assert!(out.is_empty() && err.is_empty());
    scarp::run_with_io_and_options(source, &mut out, &mut err, options(16)).unwrap();
    assert_eq!(out, " 🌍 \n".as_bytes());
}
