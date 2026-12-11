use scarp::{c_backend, diagnostics::DiagnosticKind, ExecutionLimits, RunError};
use std::{
    ffi::OsString,
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "scarp-c-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn compiler() -> Option<OsString> {
    let cc = std::env::var_os("SCARP_CC").unwrap_or_else(|| {
        if cfg!(windows) {
            "clang".into()
        } else {
            "cc".into()
        }
    });
    if Command::new(&cc)
        .arg("--version")
        .output()
        .is_ok_and(|result| result.status.success())
    {
        Some(cc)
    } else {
        assert!(
            std::env::var_os("SCARP_REQUIRE_C").is_none(),
            "required C compiler unavailable"
        );
        eprintln!("C execution checks skipped: no compiler");
        None
    }
}

fn native(
    cc: &OsString,
    source: &str,
    limits: ExecutionLimits,
    opt: &str,
    fail: bool,
    repeats: usize,
) -> String {
    let directory = Directory::new();
    fs::write(
        directory.0.join("program.c"),
        c_backend::emit_c(source).unwrap(),
    )
    .unwrap();
    let harness = format!(
        r#"
#include "program.c"
#include <stdio.h>
static uint8_t bytes[65536]; static size_t used;
static int capture(void *context,const uint8_t *data,size_t count) {{
 size_t i; (void)context; if({fail} || count>sizeof bytes-used) return 1;
 for(i=0;i<count;++i) {{ bytes[used++]=data[i]; }} return 0;
}}
int main(void) {{
 static struct scarp_workspace workspace; struct scarp_host host; uint32_t code=0; size_t i;
 host.context=0; host.write=capture;
 for(i=0;i<{repeats};++i) {{code=scarp_run(&workspace,&host,UINT64_C({steps}),{prints});if(code) break;}}
 printf("%u:%llu:%llu:",(unsigned)code,(unsigned long long)workspace.error_start,(unsigned long long)workspace.error_end);
 for(i=0;i<used;++i) {{ printf("%02x",(unsigned)bytes[i]); }} return 0;
}}
"#,
        fail = usize::from(fail),
        steps = limits.max_steps,
        prints = limits.max_prints
    );
    fs::write(directory.0.join("host.c"), harness).unwrap();
    let executable = directory
        .0
        .join(if cfg!(windows) { "host.exe" } else { "host" });
    let mut command = Command::new(cc);
    command
        .current_dir(&directory.0)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", opt]);
    if std::env::var_os("SCARP_C_SANITIZE").is_some() {
        command.args(["-fsanitize=undefined", "-fno-sanitize-recover=all"]);
    }
    let built = command
        .arg("host.c")
        .arg("-o")
        .arg(&executable)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let result = Command::new(executable).output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout).unwrap()
}
fn reference(source: &str, limits: ExecutionLimits, repeats: usize) -> String {
    let mut bytes = Vec::new();
    let mut code = 0;
    let (mut start, mut end) = (0, 0);
    for _ in 0..repeats {
        match scarp::run_with_limits(source, &mut bytes, limits) {
            Ok(()) => {}
            Err(RunError::Diagnostic(error)) => {
                code = error.kind.code()[1..].parse::<u32>().unwrap();
                start = error.span.start;
                end = error.span.end;
                break;
            }
            other => panic!("{other:?}"),
        }
    }
    format!(
        "{code}:{start}:{end}:{}",
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )
}

fn native_batch(
    cc: &OsString,
    cases: &[(&str, ExecutionLimits)],
    optimization: &str,
) -> Vec<String> {
    let directory = Directory::new();
    let mut source = String::from("#include <stdio.h>\n");
    for (index, (program, _)) in cases.iter().enumerate() {
        source.push_str(
            &c_backend::emit_c(program)
                .unwrap()
                .replace("scarp_", &format!("scarp_case{index}_")),
        );
        source.push_str(
            "\n#undef SCARP_SLOT_COUNT\n#undef SCARP_TEMP_COUNT\n#undef SCARP_OUTPUT_ERROR\n",
        );
    }
    source.push_str("static uint8_t bytes[65536]; static size_t used;\nstatic int capture(void *context,const uint8_t *data,size_t count) {size_t i; (void)context; if(count>sizeof bytes-used) {return 1;} for(i=0;i<count;++i) {bytes[used++]=data[i];} return 0;}\nint main(void) {\n");
    for (index, (_, limits)) in cases.iter().enumerate() {
        source.push_str(&format!("{{static struct scarp_case{index}_workspace w; struct scarp_case{index}_host host; uint32_t code,checked; uint64_t start,end; size_t i; host.context=0;host.write=capture;used=0;checked=scarp_case{index}_validate(&w,UINT64_C({}),{});start=w.error_start;end=w.error_end;code=scarp_case{index}_run(&w,&host,UINT64_C({}),{});if(code!=checked||start!=w.error_start||end!=w.error_end) return 2;printf(\"%u:%llu:%llu:\",(unsigned)code,(unsigned long long)w.error_start,(unsigned long long)w.error_end);for(i=0;i<used;++i)printf(\"%02x\",(unsigned)bytes[i]);printf(\"\\n\");}}\n",limits.max_steps,limits.max_prints,limits.max_steps,limits.max_prints));
    }
    source.push_str("return 0;}\n");
    fs::write(directory.0.join("host.c"), source).unwrap();
    let executable = directory
        .0
        .join(if cfg!(windows) { "host.exe" } else { "host" });
    let mut command = Command::new(cc);
    command.current_dir(&directory.0).args([
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        optimization,
    ]);
    if std::env::var_os("SCARP_C_SANITIZE").is_some() {
        command.args(["-fsanitize=undefined", "-fno-sanitize-recover=all"]);
    }
    let built = command
        .arg("host.c")
        .arg("-o")
        .arg(&executable)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let run = Command::new(executable).output().unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8(run.stdout)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}

#[test]
fn grouped_text_literals_preserve_c_output_and_exact_work_positions() {
    let Some(cc) = compiler() else { return };
    let sources = [
        "print((\"hello\"));",
        "// नमस्ते 🌍\r\nprint(\"queued\"); print(( (\"नमस्ते 🌍\\u{0}\\n\")));",
        "print(((\"\")));",
        r##"print((r#"a"b"#));"##,
        "repeat 2 as i { if i==1 {print((((\"selected\"))));} }",
        "if false {print((\"skipped\"));} else {print(((\"taken\")));}",
        "print(((\"buffered\"))); print(1 / 0);",
    ];
    let cases = sources
        .iter()
        .flat_map(|&source| {
            (0..=24).map(move |max_steps| {
                (
                    source,
                    ExecutionLimits {
                        max_steps,
                        max_prints: 3,
                    },
                )
            })
        })
        .chain(
            sources
                .iter()
                .map(|&source| (source, ExecutionLimits::default())),
        )
        .chain([(
            "print(((\"unseen\")));",
            ExecutionLimits {
                max_steps: 100,
                max_prints: 0,
            },
        )])
        .collect::<Vec<_>>();
    for optimization in ["-O0", "-O2"] {
        let results = native_batch(&cc, &cases, optimization);
        assert_eq!(results.len(), cases.len());
        for ((source, limits), actual) in cases.iter().zip(results) {
            assert_eq!(
                actual,
                reference(source, *limits, 1),
                "{optimization}, {limits:?}: {source}"
            );
        }
    }
}

#[test]
fn grouped_text_admission_preserves_the_closed_native_subset_and_payload_cap() {
    for source in [
        r#"print(("prefix" + "suffix"));"#,
        r#"bind name = "text"; print((name));"#,
        r#"eprint(("not stdout"));"#,
        r#"print(("more"), ("arguments"));"#,
        r#"print((if true { "text" } else { "other" }));"#,
    ] {
        assert!(scarp::compile(source).is_ok(), "{source}");
        assert_eq!(
            c_backend::emit_c(source).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported,
            "{source}"
        );
    }
    let large = "é".repeat(32768);
    let source = format!(r#"print(("{large}"));"#);
    let c = c_backend::emit_c(&source).unwrap();
    assert!(c.contains("#define SCARP_TEMP_COUNT 1"));
    assert_eq!(c, c_backend::emit_c(&source).unwrap());
    for oversized in [
        format!(r#"print(("{large}x"));"#),
        format!(r#"print("{large}"); print(("x"));"#),
    ] {
        assert_eq!(
            c_backend::emit_c(&oversized).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }
    for failure in [
        scarp::native_object::emit_elf64_integer_kernel(r#"bind n=42; print(("x"));"#).unwrap_err(),
        scarp::native_object::emit_elf64_checked_integer_kernel(r#"bind n=42; print(("x"));"#)
            .unwrap_err(),
    ] {
        assert_eq!(failure.kind, DiagnosticKind::NativeUnsupported);
    }
}

#[test]
fn scalar_preflight_keeps_exact_c_workspace_and_typed_plan_parity() {
    let source = "var count=7; print(count+1); print(\"é\");";
    let typed = scarp::compile(source).unwrap();
    let emitted = c_backend::emit_c(source).unwrap();
    assert_eq!(emitted, c_backend::emit_program(&typed).unwrap());
    assert!(emitted.contains("#define SCARP_SLOT_COUNT 1\n#define SCARP_TEMP_COUNT 3\n"));
    assert!(emitted.contains("static const uint8_t text[]={195,169,0};"));

    let no_bindings = c_backend::emit_c("print(true);").unwrap();
    assert!(no_bindings.contains("#define SCARP_SLOT_COUNT 1\n#define SCARP_TEMP_COUNT 1\n"));

    // Structural acceptance is unchanged for the experimental scalar subset.
    for source in [
        "print(1.5);",
        "print();",
        "eprint(1);",
        "write(1);",
        "print(1, 2);",
    ] {
        assert_eq!(
            c_backend::emit_c(source).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported,
            "{source}"
        );
    }
}

#[test]
fn unsupported_modern_features_are_rejected_before_generating_c() {
    use DiagnosticKind::NativeUnsupported;
    for source in [
        "bind x = 1.0;",
        "bind x = \"text\";",
        "print(1.0);",
        "print(if true { 1.0 } else { 2.0 });",
        "print(if true { 1 } else { to_integer(2.0) });",
        "print(1, 2);",
        "write(1);",
        "eprint(1);",
        "print(to_float(1));",
        "funcra answer() -> integer { return 42; } print(1);",
        "print([1.0]);",
    ] {
        assert_eq!(
            c_backend::emit_c(source).unwrap_err().kind,
            NativeUnsupported,
            "{source}"
        );
    }
    for source in [
        format!("print(0{});", "+1".repeat(1024)),
        "print(1);".repeat(4097),
        (0..257)
            .map(|index| format!("bind x{index}=1;"))
            .collect::<String>(),
        format!("print(\"{}\");", "x".repeat(65537)),
    ] {
        assert_eq!(
            c_backend::emit_c(&source).unwrap_err().kind,
            NativeUnsupported
        );
    }

    assert_eq!(
        c_backend::emit_c("print(missing);").unwrap_err().kind,
        DiagnosticKind::UnknownName
    );
    assert!(c_backend::emit_c("print(1 / 0);").is_ok());
    assert!(c_backend::emit_c(&format!("print(0{});", "+1".repeat(500))).is_ok());
}

#[test]
fn emitted_scalar_c_matches_interpreter_outputs_errors_spans_and_work_budgets() {
    let Some(cc) = compiler() else { return };
    let defaults = ExecutionLimits::default();
    let cases = [
        ("", defaults),
        ("print(\"Hello 🌍\\nA\"); print(true); print(false);", defaults),
        ("print(-9223372036854775808); print(9223372036854775807); print(-9223372036854775808 * 1);", defaults),
        ("print(-7 / 2); print(-7 % 2); print(-1 >>> 1); print(-8 >> 1); print(1 << 63); print(~0);", defaults),
        ("var x = 3; { bind y = x + 1; print(y); } x *= 7; x -= 2; x /= 3; x %= 5; x |= 8; x &= 15; x ^= 3; x <<= 2; x >>= 1; x >>>= 1; print(x);", defaults),
        ("var x = 0; while x < 4 { x += 1; if x == 2 { continue; } elif x == 4 { break; } else { print(x); } }", defaults),
        ("print(false and (1 / 0 == 0)); print(true or (1 << 64 == 0)); print(not (1 < 2));", defaults),
        ("print(1); print(9223372036854775807 + 1);", defaults),
        ("print(-9223372036854775808 - 1);", defaults),
        ("print(-9223372036854775808 * -1);", defaults),
        ("print(-(-9223372036854775808));", defaults),
        ("print(1); print(2 / 0);", defaults),
        ("print(-9223372036854775808 % -1);", defaults),
        ("var x = 1; x >>>= 64;", defaults),
        ("print(1 << -1);", defaults),
        ("print(1); while true { continue; }", ExecutionLimits { max_steps: 40, max_prints: 10 }),
        ("print(\"first\"); print(2);", ExecutionLimits { max_steps: 100, max_prints: 1 }),
        ("print(1+2*3);", ExecutionLimits { max_steps: 5, max_prints: 1 }),
        ("print(\"x\");", ExecutionLimits { max_steps: 1, max_prints: 1 }),
        ("print(\"\"); print(\"नमस्ते 🌍\");", defaults),
        ("print(1 == 1); print(2 != 3); print(true == false);", defaults),
        ("var x = 1; { var x = 2; print(x); } print(x);", defaults),
        ("var x = 0; while x < 5 { x += 1; if x % 2 == 0 { print(x); } }", defaults),
        ("var x = 2; while x > 0 { x -= 1; continue; } print(x);", defaults),
        ("if false { print(1 / 0); } else { print(42); }", defaults),
        ("print(false and (9223372036854775807 + 1 > 0));", defaults),
        ("print(true or (1 / 0 == 1));", defaults),
        ("print(1 << 64);", defaults),
        ("print(1 >> -1);", defaults),
        ("print(1); print(2);", ExecutionLimits { max_steps: 100, max_prints: 0 }),
        ("var x = 0; while x < 3 { x += 1; } print(x);", ExecutionLimits { max_steps: 3, max_prints: 1 }),
        ("repeat 0 as i { print(1/0); } print(42);", defaults),
        ("repeat 1 as i { print(i); } repeat 4 as j { print(j); }", defaults),
        ("var total=0; repeat 5 as i { total+=i; } print(total);", defaults),
        ("var n=4; repeat n+1 as index { n=0; print(index); } print(n);", defaults),
        ("bind n=3; repeat n as n { print(n); } print(n);", defaults),
        ("repeat 4 as i { repeat i as j { print(i*10+j); } }", defaults),
        ("repeat 4 as i { if i==1 { continue; } if i==3 { break; } print(i); }", defaults),
        ("repeat 3 as i { repeat 5 as j { if j==1 { continue; } if j==3 { break; } print(i*10+j); } }", defaults),
        ("var x=0; while x<3 { x+=1; repeat 4 as i { if i==1 { continue; } if i==3 { break; } print(x*10+i); } }", defaults),
        ("repeat 3 as i { var j=0; while true { j+=1; if j==1 {continue;} if j==3 {break;} print(i*10+j); } }", defaults),
        ("print(1); repeat -(1+2) as i {}", defaults),
        ("repeat -9223372036854775808 as i {}", defaults),
        ("repeat 9223372036854775807 as i {}", ExecutionLimits { max_steps: 100, max_prints: 10 }),
        ("repeat 9223372036854775807 as i { print(i); break; }", defaults),
        ("repeat 999999999 as i { repeat 999999999 as j {} }", ExecutionLimits { max_steps: 100, max_prints: 10 }),
        ("print(3); repeat 3 as i { print(i); }", ExecutionLimits { max_steps: 10, max_prints: 10 }),
        ("repeat 2 as i { print(i); }", ExecutionLimits { max_steps: 100, max_prints: 1 }),
        (include_str!("../examples/native_scalar_repeat.srp"), defaults),
        ("", ExecutionLimits { max_steps: 0, max_prints: 0 }),
    ];
    for optimization in ["-O0", "-O2"] {
        let results = native_batch(&cc, &cases, optimization);
        assert_eq!(results.len(), cases.len());
        for ((source, limits), actual) in cases.iter().zip(results) {
            assert_eq!(
                actual,
                reference(source, *limits, 1),
                "{optimization}: {source}"
            );
        }
    }
}

#[test]
fn native_validation_precedes_io_and_scalar_retirement_does_not_consume_work() {
    let Some(cc) = compiler() else { return };
    let limits = ExecutionLimits::default();
    let source = "var x = 0; while x < 3 { { bind y = x; print(y); } x += 1; }";
    assert_eq!(
        native(&cc, source, limits, "-O2", false, 2),
        reference(source, limits, 2)
    );
    assert!(native(&cc, "print(1);", limits, "-O2", true, 1).starts_with("65535:"));
    let invalid = "print(1); print(1 / 0);";
    assert_eq!(
        native(&cc, invalid, limits, "-O2", true, 1),
        reference(invalid, limits, 1)
    );
}

#[test]
fn checked_integer_utilities_match_native_work_and_failures() {
    let Some(cc) = compiler() else { return };
    let sources = [
        "print(integer_abs(-2));",
        "print(integer_abs(9223372036854775807));",
        "print(integer_sign(0));",
        "print(integer_sign(-9223372036854775808));",
        "print(integer_sign(9223372036854775807));",
        "print(integer_sign(integer_abs(-17)));",
        "// नमस्ते 🌍\r\nprint(11); print(integer_abs((-9223372036854775808)));",
        "print(integer_sign(1 / 0));",
        "print(false and integer_abs(-9223372036854775808) == 0);",
        "var x=0; repeat 3 as i {x+=integer_abs(i-1);} print(integer_sign(x));",
    ];
    let cases = sources
        .iter()
        .flat_map(|&source| {
            (0..=18).map(move |max_steps| {
                (
                    source,
                    ExecutionLimits {
                        max_steps,
                        max_prints: 4,
                    },
                )
            })
        })
        .chain(
            sources
                .iter()
                .map(|&source| (source, ExecutionLimits::default())),
        )
        .chain([(
            "print(integer_abs(-9223372036854775808));",
            ExecutionLimits {
                max_steps: 100,
                max_prints: 0,
            },
        )])
        .collect::<Vec<_>>();
    for optimization in ["-O0", "-O2"] {
        let actual = native_batch(&cc, &cases, optimization);
        for ((source, limits), result) in cases.iter().zip(actual) {
            assert_eq!(
                result,
                reference(source, *limits, 1),
                "{optimization}, {limits:?}: {source}"
            );
        }
    }
}

#[test]
fn native_integer_utilities_do_not_broaden_other_call_or_target_support() {
    for source in [
        "print(integer_abs(integer_gcd(4, 7, 2)));",
        "print(integer_lcm(4, 7, 0));",
        "pure funcra integer_abs(x:integer)->integer{return x+1;} print(integer_abs(-5));",
    ] {
        assert!(scarp::compile(source).is_ok());
        assert_eq!(
            c_backend::emit_c(source).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }
    let source = "bind result=integer_abs(-2);";
    assert_eq!(
        scarp::native_object::emit_elf64_integer_kernel(source)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );
    assert_eq!(
        scarp::native_object::emit_elf64_checked_integer_kernel(source)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );
    let source = "pure funcra f(x:integer)->integer{return integer_sign(x);}";
    assert_eq!(
        scarp::native_object::emit_elf64_checked_integer_function(source)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );
    assert_eq!(
        scarp::native_object::emit_elf64_bounded_integer_function(source, 100)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );
}

#[test]
fn empty_string_output_never_calls_host_with_zero_bytes() {
    let Some(cc) = compiler() else { return };
    let directory = Directory::new();
    fs::write(
        directory.0.join("program.c"),
        c_backend::emit_c(r#"print(""); print("x");"#).unwrap(),
    )
    .unwrap();
    let host = r#"
#include "program.c"
#include <stdio.h>
#include <inttypes.h>
static int calls = 0;
static size_t total_bytes = 0;
static int write_bytes(void *ctx, const uint8_t *ptr, size_t count) {
    (void)ctx; (void)ptr;
    if (count == 0) return 1;
    ++calls;
    total_bytes += count;
    return 0;
}
int main(void) {
    struct scarp_workspace workspace;
    struct scarp_host host = {0, write_bytes};
    unsigned result = scarp_run(&workspace, &host, UINT64_C(10000), 20);
    printf("%u:%d:%" PRIuMAX "\n", result, calls, (uintmax_t)total_bytes);
    return 0;
}
"#;
    fs::write(directory.0.join("host.c"), host).unwrap();
    let executable = directory
        .0
        .join(if cfg!(windows) { "host.exe" } else { "host" });
    let built = Command::new(cc)
        .current_dir(&directory.0)
        .args([
            "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2", "host.c", "-o",
        ])
        .arg(&executable)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let run = Command::new(executable).output().unwrap();
    assert!(run.status.success(), "{run:?}");
    // LF from print(""); followed by "x" and LF: three nonempty writes.
    assert_eq!(String::from_utf8(run.stdout).unwrap().trim_end(), "0:3:3");
}

#[test]
fn freestanding_scalar_object_has_no_undefined_symbols_when_requested() {
    if std::env::var_os("SCARP_FREESTANDING").is_none() {
        return;
    }
    let cc = compiler().expect("freestanding compiler required");
    let directory = Directory::new();
    fs::write(
        directory.0.join("program.c"),
        c_backend::emit_c("print(0xFF & 7);").unwrap(),
    )
    .unwrap();
    for target in ["x86_64-unknown-none-elf", "aarch64-unknown-none-elf"] {
        let object = directory.0.join(format!("{target}.o"));
        let built = Command::new(&cc)
            .args([
                "-target",
                target,
                "-std=c11",
                "-ffreestanding",
                "-fno-builtin",
                "-fno-stack-protector",
                "-O2",
                "-c",
            ])
            .arg(directory.0.join("program.c"))
            .arg("-o")
            .arg(&object)
            .output()
            .unwrap();
        assert!(
            built.status.success(),
            "{}",
            String::from_utf8_lossy(&built.stderr)
        );
        let symbols = Command::new("readelf")
            .args(["--wide", "--symbols"])
            .arg(&object)
            .output()
            .unwrap();
        assert!(symbols.status.success());
        let inventory = String::from_utf8(symbols.stdout).unwrap();
        // ELF symtab entry zero is the mandatory undefined *null* symbol.
        // Any other UND entry would require a link-time external dependency.
        let unresolved: Vec<_> = inventory
            .lines()
            .filter(|line| {
                let fields: Vec<_> = line.split_whitespace().collect();
                fields.len() >= 7 && fields[0] != "0:" && fields[6] == "UND"
            })
            .collect();
        assert!(unresolved.is_empty(), "{target}: {unresolved:?}");
        let bytes = fs::read(object).unwrap();
        assert_eq!(&bytes[..4], b"\x7fELF");
    }
}

#[test]
fn scalar_conditional_expressions_match_selected_paths_and_exact_work() {
    let Some(cc) = compiler() else { return };
    let sources = [
        (
            "print(if true { 42 } elif 1 / 0 == 0 { 0 } else { 1 / 0 });",
            12,
        ),
        (
            "print(if false { 1 / 0 } elif true { 7 } else { 1 / 0 });",
            12,
        ),
        ("print(if false { 0 } elif false { 1 } else { -5 });", 14),
        (
            "var ready = false; ready = if 1 < 2 { not ready } else { false }; print(ready);",
            19,
        ),
        (
            "print((if true { (if false { 1 / 0 } else { 3 }) } else { 4 }) + 5);",
            19,
        ),
        (
            "print((if false { true } else { false }) and (1 / 0 == 0));",
            15,
        ),
        (
            "var total=0; repeat (if true {2} else {1/0}) as i { total += if i==0 {2} else {3}; } print(total);",
            55,
        ),
        (
            "// नमस्ते 🌍\r\nprint(99); print(if false { 0 } elif 3 / 0 > 0 { 1 } else { 2 });",
            20,
        ),
        (
            "// नमस्ते 🌍\r\nprint(99); print(if true { 1 << 64 } else { 5 });",
            16,
        ),
    ];
    let cases = sources
        .iter()
        .flat_map(|&(source, max)| {
            (0..=max).map(move |max_steps| {
                (
                    source,
                    ExecutionLimits {
                        max_steps,
                        max_prints: 4,
                    },
                )
            })
        })
        .chain([(
            "print(if 1 / 0 == 0 { 1 } else { 2 });",
            ExecutionLimits {
                max_steps: 100,
                max_prints: 0,
            },
        )])
        .collect::<Vec<_>>();
    for optimization in ["-O0", "-O2"] {
        let results = native_batch(&cc, &cases, optimization);
        assert_eq!(results.len(), cases.len());
        for ((source, limits), actual) in cases.iter().zip(results) {
            assert_eq!(
                actual,
                reference(source, *limits, 1),
                "{optimization}, {} steps: {source}",
                limits.max_steps
            );
        }
    }
}

#[test]
fn long_conditional_chains_do_not_need_deep_c_blocks() {
    let Some(cc) = compiler() else { return };
    let source = format!(
        "print(if false {{ 1 / 0 }}{} else {{ 42 }});",
        " elif false { 1 / 0 }".repeat(220)
    );
    let limits = ExecutionLimits::default();
    let emitted = c_backend::emit_c(&source).unwrap();
    assert_eq!(emitted, c_backend::emit_c(&source).unwrap());
    let expected = "0:0:0:34320a";
    assert_eq!(reference(&source, limits, 1), expected);
    assert_eq!(native(&cc, &source, limits, "-O2", false, 1), expected);
}

#[test]
fn unary_integer_bits_match_interpreter_in_checked_c11() {
    let Some(cc) = compiler() else { return };
    let sources = [
        "print(bits_count_ones(-1)); print(bits_count_ones(0));",
        "print(bits_leading_zeros(0)); print(bits_trailing_zeros(0));",
        "print(bits_leading_zeros(1)); print(bits_trailing_zeros(-9223372036854775808));",
        "print(bits_reverse(1)); print(bits_reverse(-9223372036854775808));",
        "print(bits_swap_bytes(72623859790382856)); print(bits_swap_bytes(255));",
        "print(bits_count_ones(bits_swap_bytes(bits_reverse(-9))));",
        "var x=0; repeat 4 as i { x+=bits_count_ones(i); } print(x);",
        "// नमस्ते 🌍\r\nprint(11); print(bits_reverse(1/0));",
        "print(false and bits_reverse(1/0)==0);",
    ];
    let cases: Vec<_> = sources
        .iter()
        .flat_map(|&source| {
            (0..=18).chain([1000]).map(move |max_steps| {
                (
                    source,
                    ExecutionLimits {
                        max_steps,
                        max_prints: 4,
                    },
                )
            })
        })
        .collect();
    for priority in ["-O0", "-O2"] {
        let actual = native_batch(&cc, &cases, priority);
        for ((source, limits), result) in cases.iter().zip(actual) {
            assert_eq!(
                result,
                reference(source, *limits, 1),
                "{priority}, {limits:?}: {source}"
            );
        }
    }
}

#[test]
fn scalar_bit_rotations_match_c11_at_shift_and_work_boundaries() {
    let Some(cc) = compiler() else { return };
    let sources = [
        "print(bits_rotate_left(1,0)); print(bits_rotate_right(-1,0));",
        "print(bits_rotate_left(-9223372036854775808,1)); print(bits_rotate_right(1,1));",
        "print(bits_rotate_left(1,63)); print(bits_rotate_right(-9223372036854775808,63));",
        "print(bits_rotate_right(bits_rotate_left(-123456,17),17));",
        "// नमस्ते 🌍\r\nprint(9); print(bits_rotate_left(1,(64)));",
        "print(9); print(bits_rotate_right(1,-1));",
        "print(bits_rotate_left(1 / 0,64));",
        "print(bits_rotate_right(0,1 / 0));",
        "print(false and bits_rotate_right(1,64)==0);",
    ];
    let cases: Vec<_> = sources
        .iter()
        .flat_map(|&source| {
            (0..=15).chain([1000]).map(move |max_steps| {
                (
                    source,
                    ExecutionLimits {
                        max_steps,
                        max_prints: 3,
                    },
                )
            })
        })
        .collect();
    for optimization in ["-O0", "-O2"] {
        let actual = native_batch(&cc, &cases, optimization);
        for ((source, limits), result) in cases.iter().zip(actual) {
            assert_eq!(
                result,
                reference(source, *limits, 1),
                "{optimization}, {limits:?}: {source}"
            );
        }
    }
}

#[test]
fn binary_gcd_and_lcm_lower_to_checked_c11() {
    let source = "print(integer_gcd(-54,24)); print(integer_lcm(-54,24));";
    assert!(scarp::compile(source).is_ok());
    c_backend::emit_c(source).unwrap();
    let Some(cc) = compiler() else { return };
    let sources = [
        (source, 26),
        ("print(integer_gcd(0,0)); print(integer_lcm(0,0));", 15),
        ("print(integer_lcm(-9223372036854775808,0)); print(integer_lcm(0,-9223372036854775808));", 20),
        ("print(integer_gcd(-9223372036854775808,-3));", 15),
        ("print(integer_gcd(-9223372036854775808,0));", 13),
        ("print(integer_gcd(0,-9223372036854775808));", 13),
        ("// नमस्ते 🌍\r\nprint(11); print(integer_lcm(9223372036854775807,2));", 17),
        ("print(integer_lcm(-9223372036854775808,1));", 13),
        ("print(integer_lcm(-9223372036854775808,-9223372036854775808));", 13),
        ("print(integer_lcm(9223372036854775807,-1));", 13),
        ("print(integer_gcd(7540113804746346429,4660046610375530309));", 100),
        ("print(integer_gcd(1/0,2)); print(integer_lcm(1,1));", 15),
        ("print(integer_lcm(0,1/0));", 13),
        ("print(false and integer_gcd(-9223372036854775808,0)==1);", 13),
        ("print(integer_abs(integer_gcd(-21, integer_lcm(3, 7))));", 30),
    ];
    let cases: Vec<_> = sources
        .iter()
        .flat_map(|&(source, end)| {
            (0..=end).chain([1000]).map(move |max_steps| {
                (
                    source,
                    ExecutionLimits {
                        max_steps,
                        max_prints: 3,
                    },
                )
            })
        })
        .chain([(
            "print(integer_gcd(0,-9223372036854775808));",
            ExecutionLimits {
                max_steps: 1000,
                max_prints: 0,
            },
        )])
        .collect();
    for optimization in ["-O0", "-O2"] {
        for batch in cases.chunks(48) {
            let results = native_batch(&cc, batch, optimization);
            assert_eq!(batch.len(), results.len());
            for ((source, limits), result) in batch.iter().zip(results) {
                assert_eq!(
                    result,
                    reference(source, *limits, 1),
                    "{optimization}, {limits:?}: {source}"
                );
            }
        }
    }
}

#[test]
fn native_gcd_lcm_do_not_change_elf64_or_accept_variadic_calls() {
    for expression in ["integer_gcd(54,24)", "integer_lcm(-54,24)"] {
        let source = format!("bind result = {expression};");
        assert_eq!(
            scarp::native_object::emit_elf64_checked_integer_kernel(&source)
                .unwrap_err()
                .kind,
            DiagnosticKind::NativeUnsupported
        );
    }
    for source in ["print(integer_gcd(54,24,6));", "print(integer_lcm(0,2,3));"] {
        assert!(scarp::compile(source).is_ok());
        assert_eq!(
            c_backend::emit_c(source).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }
}
