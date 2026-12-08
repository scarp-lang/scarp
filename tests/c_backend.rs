use scarp::{c_backend, diagnostics::DiagnosticKind, ExecutionLimits, RunError};
use std::{
    collections::HashMap,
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
    let mut implementations = HashMap::new();
    let mut case_ids = Vec::with_capacity(cases.len());
    for &(program, _) in cases {
        // Budget sweeps can reuse one compiled function for the same source.
        let index = implementations.len();
        let entry = implementations.entry(program);
        if let std::collections::hash_map::Entry::Occupied(entry) = entry {
            case_ids.push(*entry.get());
            continue;
        }
        entry.or_insert(index);
        case_ids.push(index);
        source.push_str(
            &c_backend::emit_c(program)
                .unwrap()
                .replace("scarp_", &format!("scarp_case{index}_")),
        );
        source.push_str(
            "\n#undef SCARP_SLOT_COUNT\n#undef SCARP_TEMP_COUNT\n#undef SCARP_OUTPUT_ERROR\n",
        );
    }
    source.push_str(
        "static uint8_t bytes[65536]; static size_t used;\n\
         static int capture(void *context,const uint8_t *data,size_t count) {\n\
         size_t i; (void)context; if(!count || count>sizeof bytes-used) return 1;\n\
         for(i=0;i<count;++i) {bytes[used++]=data[i];} return 0;}\n\
         static void report(uint32_t code,uint64_t start,uint64_t end) {\n\
         size_t i; printf(\"%u:%llu:%llu:\",(unsigned)code,(unsigned long long)start,(unsigned long long)end);\n\
         for(i=0;i<used;++i) {printf(\"%02x\",(unsigned)bytes[i]);} printf(\"\\n\");}\n",
    );
    for index in 0..implementations.len() {
        source.push_str(&format!(
            "static int run_case_{index}(uint64_t steps,size_t prints) {{\n\
             static struct scarp_case{index}_workspace w;\n\
             const struct scarp_case{index}_host host={{0,capture}};\n\
             uint32_t code,checked; uint64_t start,end; used=0;\n\
             checked=scarp_case{index}_validate(&w,steps,prints);start=w.error_start;end=w.error_end;\n\
             code=scarp_case{index}_run(&w,&host,steps,prints);\n\
             if(code!=checked||start!=w.error_start||end!=w.error_end) return 0;\n\
             report(code,w.error_start,w.error_end);return 1;}}\n"
        ));
    }
    source.push_str(
        "struct test_case {int (*run)(uint64_t,size_t); uint64_t steps; size_t prints;};\n\
         static const struct test_case cases[] = {\n",
    );
    for (index, (_, limits)) in case_ids.into_iter().zip(cases) {
        source.push_str(&format!(
            "{{run_case_{index},UINT64_C({}),{}}},\n",
            limits.max_steps, limits.max_prints,
        ));
    }
    source.push_str(
        "};\nint main(void) {\n\
         size_t i; for(i=0;i<sizeof cases/sizeof cases[0];++i) {\n\
         if(!cases[i].run(cases[i].steps,cases[i].prints)) return 2;} return 0;}\n",
    );
    fs::write(directory.0.join("host.c"), source).unwrap();
    let executable = directory
        .0
        .join(if cfg!(windows) { "host.exe" } else { "host" });
    let mut command = Command::new(cc);
    command.current_dir(&directory.0).args([
        "-std=c11",
        "-pedantic-errors",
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
fn scalar_preflight_keeps_exact_c_workspace_and_typed_plan_parity() {
    let source = "var count=7; print(count+1); print(\"é\");";
    let typed = scarp::compile(source).unwrap();
    let emitted = c_backend::emit_c(source).unwrap();
    assert_eq!(emitted, c_backend::emit_program(&typed).unwrap());
    assert!(emitted.contains("#define SCARP_SLOT_COUNT 1\n#define SCARP_TEMP_COUNT 3\n"));
    assert!(emitted.contains("static const uint8_t text0[]={195,169,};"));

    let no_bindings = c_backend::emit_c("print(true);").unwrap();
    assert!(no_bindings.contains("#define SCARP_SLOT_COUNT 1\n#define SCARP_TEMP_COUNT 1\n"));

    for source in ["print(1.5);", "eprint(1);", r#"write("x", 1.0);"#] {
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
        "print(1, 2.0);",
        "ewrite(1);",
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
fn scalar_conditional_expressions_preserve_selected_results_and_guard_budgets() {
    let Some(cc) = compiler() else { return };
    let fixtures = [
        "print(if true { 42 } elif 1 / 0 == 0 { 7 } else { 1 / 0 });",
        "print(if false { 1 / 0 } elif false { 1 / 0 } else { 9 });",
        "print(if false { 3 } elif true { if false { 1 / 0 } else { 11 } } else { 1 / 0 });",
        "print(if false { 1 / 0 } elif 1 / 0 == 0 { 0 } else { 9 });",
        "print(\"café🌍\"); print(if true { 1 / 0 } else { 5 });",
        "print(false and if true { 1 / 0 == 0 } else { true });",
        "print(true and if false { 1 / 0 == 0 } else { false });",
        "print(\"café🌍\"); bind a = if false { true } elif 2 > 1 { false } else { true }; print(not a);",
        "var x = 3; x += if x > 2 { 2 } else { 1 / 0 }; print(x);",
        "repeat if true { 2 } else { -1 } as index { print(index); }",
    ];
    let cases: Vec<_> = fixtures
        .into_iter()
        .flat_map(|source| {
            (0..=24).map(move |max_steps| {
                (
                    source,
                    ExecutionLimits {
                        max_steps,
                        max_prints: 2,
                    },
                )
            })
        })
        .collect();
    for optimization in ["-O0", "-O2"] {
        let outputs = native_batch(&cc, &cases, optimization);
        assert_eq!(outputs.len(), cases.len());
        for ((source, limits), actual) in cases.iter().zip(outputs) {
            assert_eq!(
                actual,
                reference(source, *limits, 1),
                "{optimization} at {} steps: {source}",
                limits.max_steps
            );
        }
    }
}

#[test]
fn scalar_conditional_expression_support_does_not_expand_binding_only_elf64() {
    let source = "bind value = if true { 5 } else { 6 };";
    assert!(c_backend::emit_c(source).is_ok());
    assert_eq!(
        scarp::native_object::emit_elf64_integer_kernel(source)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );
    assert_eq!(
        c_backend::emit_c("print(if true { 1.5 } else { 2.5 });")
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );
}

#[test]
fn scalar_stdout_forms_match_interpreter_bytes_errors_and_exact_budgets() {
    let Some(cc) = compiler() else { return };
    let fixtures = [
        "print(); println(); write(); write(\"\"); print(\"\");",
        "write(\"\", \"\", \"\"); print(\"\", \"\", \"\"); print();",
        "write(\"नमस्ते 🌍\", true, -9223372036854775808); println(9223372036854775807, false, \"\");",
        "write(\"café\", 1, if true { 4 } else { 1 / 0 }); print(false and (1 / 0 == 0), 9);",
        "write(\"prefix\"); println(\"do not publish\", 1 / 0, 2);",
        "write(\"prefix\"); print(1 << 64, 1 / 0); write(\"unreachable\");",
        "write(\"prefix\"); print(9223372036854775807 + 1, 1 / 0);",
        "var n=0; repeat 3 as i { n+=i; write(i, n); print(); }",
        "write(\"join\", 0); write(true); write(false, \"tail\"); print(\"\", 1);",
    ];
    let mut cases = Vec::new();
    for source in fixtures {
        for max_prints in [0, 1, 2, 4, 8] {
            for max_steps in 0..=30 {
                cases.push((
                    source,
                    ExecutionLimits {
                        max_steps,
                        max_prints,
                    },
                ));
            }
        }
    }
    for optimization in ["-O0", "-O2"] {
        let outputs = native_batch(&cc, &cases, optimization);
        assert_eq!(outputs.len(), cases.len());
        for ((source, limits), actual) in cases.iter().zip(outputs) {
            assert_eq!(
                actual,
                reference(source, *limits, 1),
                "{optimization} at limits {limits:?}: {source}",
            );
        }
    }
}

#[test]
fn stdout_callback_failures_follow_validation_and_nonempty_fragments() {
    let Some(cc) = compiler() else { return };
    let limits = ExecutionLimits::default();
    let empty = "write(); write(\"\");";
    assert_eq!(native(&cc, empty, limits, "-O2", true, 2), "0:0:0:");

    let separator = "write(\"\", \"\");";
    assert_eq!(
        native(&cc, separator, limits, "-O2", true, 1),
        format!("65535:0:{}:", separator.len()),
    );

    let late_error = "write(\"prefix\", 1); print(\"before\", 1 / 0);";
    let result = native(&cc, late_error, limits, "-O2", true, 1);
    assert!(result.starts_with("8:"), "{result}");
    assert_eq!(result, reference(late_error, limits, 1));
}

#[test]
fn scalar_assertions_and_integer_matches_preserve_exact_control_flow_and_budgets() {
    let Some(cc) = compiler() else { return };
    let mut fixtures = vec![
        r#"write("café 🌍", 1); assert(false); print(8);"#.to_owned(),
        "assert(1 / 0 == 0); print(0);".to_owned(),
        "assert(false and (1 / 0 == 0));".to_owned(),
        "if false { assert(false); } assert(true or (1 / 0 == 0)); print(true);".to_owned(),
        "repeat 4 as i { assert(i < 4); print(i); }".to_owned(),
        "print(7); match on 1 / 0 { case 0 {print(0);} case _ {print(1);} }".to_owned(),
        "match on 3 { case 3 {bind x=7; print(x);} case 8 {assert(false);} case _ {assert(false);} } print(9);".to_owned(),
        "match on 8 { case 3 {assert(false);} case 8 {print(8);} case _ {assert(false);} }".to_owned(),
        "match on 5 { case 3 {assert(false);} case 8 {assert(false);} case _ {print(5);} }".to_owned(),
        "match on -9223372036854775808 { case 9223372036854775807 {assert(false);} case -9223372036854775808 {print(1);} case _ {assert(false);} }".to_owned(),
        "repeat 4 as i { match on i { case 0 {continue;} case 3 {break;} case _ {print(i);} } print(9); }".to_owned(),
    ];
    let dense_cases = (0..16)
        .rev()
        .map(|value| format!("case {value} {{ print({value}); }}"))
        .collect::<String>();
    fixtures.push(format!(
        "repeat 4 as i {{ match on i*7 {{ {dense_cases} case _ {{ print(-1); }} }} }}"
    ));
    let mut cases = Vec::new();
    for source in &fixtures {
        for max_prints in [1, 9] {
            for max_steps in 0..=84 {
                cases.push((
                    source.as_str(),
                    ExecutionLimits {
                        max_steps,
                        max_prints,
                    },
                ));
            }
        }
    }
    for optimization in ["-O0", "-O2"] {
        let outputs = native_batch(&cc, &cases, optimization);
        assert_eq!(outputs.len(), cases.len());
        for ((source, limits), actual) in cases.iter().zip(outputs) {
            assert_eq!(
                actual,
                reference(source, *limits, 1),
                "{optimization} with {limits:?}: {source}",
            );
        }
    }
}

#[test]
fn c11_control_flow_keeps_target_and_unsupported_payload_boundaries() {
    let bare = "assert(true);";
    assert!(c_backend::emit_c(bare).is_ok());
    assert_eq!(
        scarp::native_object::emit_elf64_integer_kernel(bare)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported,
    );
    for source in [
        r#"assert(false, "custom text");"#,
        r#"match on "x" { case "x" { print(1); } case _ { print(0); } }"#,
    ] {
        assert_eq!(
            c_backend::emit_c(source).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported,
            "{source}",
        );
    }
}

#[test]
fn boolean_match_dispatch_is_atomic_and_metered_without_integer_match_probe_cost() {
    let Some(cc) = compiler() else { return };
    let fixtures = [
        "match on false { case true {assert(false);} case false {print(0);} }",
        "match on true { case false {assert(false);} case true {print(1);} }",
        "match on true { case true {print(7);} case _ {assert(false);} }",
        "match on false { case true {assert(false);} case _ {print(9);} }",
        r#"write("हिंदी 🌍"); match on 1 / 0 == 0 { case _ {print(9);} }"#,
        "match on true or (1 / 0 == 0) { case _ {print(8);} }",
        r#"var n=2; match on n<3 { case true {bind x=n+1; write(x, true);} case false {bind x=4; write(x, false);} } print(n);"#,
        "repeat 5 as i { match on i==1 { case true {continue;} case false {match on i==3 { case true {break;} case _ {print(i);} } } } }",
        "repeat 2 as i { match on i==1 { case false {write(9);} case true {assert(false);} } }",
    ];
    let mut cases = Vec::new();
    for source in fixtures {
        for max_prints in [0, 1, 3, 8] {
            for max_steps in 0..=54 {
                cases.push((
                    source,
                    ExecutionLimits {
                        max_steps,
                        max_prints,
                    },
                ));
            }
        }
    }
    for optimization in ["-O0", "-O2"] {
        let outputs = native_batch(&cc, &cases, optimization);
        assert_eq!(outputs.len(), cases.len());
        for ((source, limits), actual) in cases.iter().zip(outputs) {
            assert_eq!(
                actual,
                reference(source, *limits, 1),
                "{optimization} with {limits:?}: {source}",
            );
        }
    }
}
