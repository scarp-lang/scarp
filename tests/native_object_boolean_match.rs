use scarp::{
    diagnostics::DiagnosticKind,
    native_object::{emit_elf64_bounded_integer_function, emit_elf64_checked_integer_function},
};

const DECISION: &str = r#"// निर्णय
pure funcra f(n: integer) -> integer {
    match on n > 0 {
        case false { return -3; }
        case true { return 12 / n; }
    }
}"#;

const MERGE: &str = r#"pure funcra f(n: integer) -> integer {
    var offset = 9;
    match on n == 0 {
        case true { offset = 42; }
        case _ {
            match on n != 1 {
                case true { offset = 13; }
                case false { offset = n; }
            }
        }
    }
    return offset;
}"#;

const SUBJECT_FAULT: &str = r#"// विभाजन
pure funcra f(n: integer) -> integer {
    match on 8 / n >= 1 {
        case false { return 11; }
        case _ { return 19; }
    }
}"#;

const WILDCARD: &str = r#"pure funcra f(n: integer) -> integer {
    match on 8 / n >= 1 { case _ { return 27; } }
}"#;

const LOOPS: &str = r#"pure funcra f(n: integer) -> integer {
    var total = 0;
    repeat 5 as i {
        match on n == i {
            case true { break; }
            case false {
                match on i == 1 {
                    case false { total += i; }
                    case true { continue; }
                }
            }
        }
    }
    return total;
}"#;

#[test]
fn only_the_bounded_scalar_function_gate_is_expanded() {
    for source in [DECISION, MERGE, SUBJECT_FAULT, WILDCARD, LOOPS] {
        scarp::compile(source).unwrap();
        assert_eq!(
            emit_elf64_bounded_integer_function(source, 100).unwrap(),
            emit_elf64_bounded_integer_function(source, 100).unwrap()
        );
        assert_eq!(
            emit_elf64_checked_integer_function(source)
                .unwrap_err()
                .kind,
            DiagnosticKind::NativeUnsupported
        );
    }
    for source in [
        "pure funcra f() -> integer { match on \"x\" { case \"x\" { return 1; } case _ { return 2; } } }",
        "variant Flag { Off, On } pure funcra f() -> integer { match on new Flag::On() { case Off { return 1; } case On { return 2; } } }",
    ] {
        scarp::compile(source).unwrap();
        assert_eq!(
            emit_elf64_bounded_integer_function(source, 100).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linked_boolean_dispatch_matches_interpreter_at_each_work_boundary() {
    let arguments = [i64::MIN, -41, -4, -1, 0, 1, 2, 3, 4, 5, 8, 20, i64::MAX];
    let allowances: Vec<_> = (0..22).chain([28, 42, 63, 96, 128]).collect();
    linked_dispatch(
        "boolean",
        &[
            (DECISION, 2),
            (MERGE, 3),
            (SUBJECT_FAULT, 2),
            (WILDCARD, 2),
            (LOOPS, 5),
        ],
        &allowances,
        &arguments,
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn wide_signed_integer_dispatch_retains_source_order_probe_debits() {
    use std::fmt::Write;
    let keys = [
        i64::MAX,
        -17,
        4,
        200_000,
        -9_000_000_000,
        -130,
        2,
        -10,
        1024,
        i64::MIN,
        8,
        -16,
        -81,
        0,
        18,
        i64::from(i32::MIN),
        29,
        -6,
        10_000,
        17,
        8_000_000_000,
        42,
        -35,
        9,
        99,
        -802,
        128,
        i64::from(i32::MAX),
        -1,
        27,
        -2,
        5,
    ];
    let mut source = "// शर्त
pure funcra f(n: integer) -> integer { match on n {
"
    .to_owned();
    for (i, key) in keys.iter().enumerate() {
        writeln!(source, "case {key} {{ return {}; }}", i + 1).unwrap();
    }
    source.push_str("case _ { return 77; } } }");
    // Statement metering and all 32 original probes share this source span.
    // Optimized lookup should retain only one probe failure entry, not 32.
    let match_span = scarp::diagnostics::Span::new(source.find("match").unwrap(), source.len() - 2);
    let artifact = emit_elf64_bounded_integer_function(&source, 127).unwrap();
    assert_eq!(
        artifact
            .failure_spans
            .iter()
            .filter(|&&span| span == match_span)
            .count(),
        2,
    );
    let arguments: Vec<_> = keys
        .into_iter()
        .chain([-36, 7, 512, i64::MIN + 1, i64::MAX - 1])
        .collect();
    let allowances: Vec<_> = (0..=36).chain([127]).collect();
    linked_dispatch("integer", &[(&source, 2)], &allowances, &arguments);
}

const NEEDS_ORDER: &str = r#"// प्रवेश
pure funcra f(n: integer) -> integer
    needs n != 0;
    needs 20 / n > 1;
{
    return 99 / n;
}"#;

const NEEDS_WITH_BODY_EDGES: &str = r#"pure funcra f(n: integer) -> integer
    needs n >= -7;
{
    var total = 0;
    repeat 5 as i {
        match on i == n {
            case true { continue; }
            case false { total += i; }
        }
        if total > 2 { break; }
    }
    match on total {
        case 3 { return 11; }
        case _ { return total; }
    }
}"#;

const NEEDS_SHORT_CIRCUIT: &str = r#"pure funcra f(n: integer) -> integer
    needs n == 0 or 8 / n > 1;
{
    if n == 0 { return 12; }
    return 19;
}"#;

const NEEDS_OVERFLOW: &str = r#"pure funcra f(n: integer) -> integer
    needs n + 1 > n;
{
    return n;
}"#;

#[test]
fn only_single_bounded_scalar_functions_accept_preconditions() {
    use scarp::native_object::emit_elf64_bounded_integer_entry;

    for source in [
        NEEDS_ORDER,
        NEEDS_WITH_BODY_EDGES,
        NEEDS_SHORT_CIRCUIT,
        NEEDS_OVERFLOW,
    ] {
        let first = emit_elf64_bounded_integer_function(source, 100).unwrap();
        assert_eq!(
            first,
            emit_elf64_bounded_integer_function(source, 100).unwrap()
        );
        assert_eq!(
            emit_elf64_checked_integer_function(source)
                .unwrap_err()
                .kind,
            DiagnosticKind::NativeUnsupported
        );
        assert_eq!(
            emit_elf64_bounded_integer_entry(source, "f", 100)
                .unwrap_err()
                .kind,
            DiagnosticKind::NativeUnsupported
        );
    }
    for source in [
        "pure funcra f(n: integer = 1) -> integer needs n != 0; { return n; }",
        "pure funcra f(n: integer) -> integer needs n != 0; { assert(n > 0, \"reason\"); return n; }",
    ] {
        scarp::compile(source).unwrap();
        assert_eq!(
            emit_elf64_bounded_integer_function(source, 100).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn bounded_preconditions_match_interpreter_order_work_and_source_spans() {
    let arguments = [i64::MIN, -8, -7, -1, 0, 1, 2, 3, 4, 5, 8, 10, 11, i64::MAX];
    let allowances: Vec<_> = (0..26).chain([28, 42, 80]).collect();
    linked_dispatch(
        "needs",
        &[
            (NEEDS_ORDER, 2),
            (NEEDS_WITH_BODY_EDGES, 5),
            (NEEDS_SHORT_CIRCUIT, 2),
            (NEEDS_OVERFLOW, 2),
        ],
        &allowances,
        &arguments,
    );
}

const ENSURES_ORDER: &str = r#"// परिणाम
pure funcra f(n: integer) -> integer
    needs n >= 0;
    ensures result >= n;
    ensures 12 / (result - n) > 0;
{
    if n == 0 { return -1; }
    return n;
}"#;

const ENSURES_LOCALS: &str = r#"pure funcra f(n: integer) -> integer
    ensures result > n;
    ensures result == n + 1;
{
    bind a = 1;
    if n < 0 { return 0; }
    return n + a;
}"#;

const ENSURES_LOOPS: &str = r#"pure funcra f(n: integer) -> integer
    ensures result != n;
{
    var i = n;
    while i > 0 { i -= 1; }
    return i;
}"#;

const ENSURES_RETURN_FAULT: &str = r#"pure funcra f(n: integer) -> integer
    ensures result >= 0;
{
    return 12 / n;
}"#;

#[test]
fn only_single_bounded_scalar_functions_accept_postconditions() {
    use scarp::native_object::emit_elf64_bounded_integer_entry;

    for source in [
        ENSURES_ORDER,
        ENSURES_LOCALS,
        ENSURES_LOOPS,
        ENSURES_RETURN_FAULT,
    ] {
        let artifact = emit_elf64_bounded_integer_function(source, 100)
            .unwrap_or_else(|error| panic!("{source}: {error:?}"));
        assert_eq!(
            artifact,
            emit_elf64_bounded_integer_function(source, 100).unwrap()
        );
        assert_eq!(
            emit_elf64_checked_integer_function(source)
                .unwrap_err()
                .kind,
            DiagnosticKind::NativeUnsupported
        );
        assert_eq!(
            emit_elf64_bounded_integer_entry(source, "f", 100)
                .unwrap_err()
                .kind,
            DiagnosticKind::NativeUnsupported
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn bounded_postconditions_match_interpreter_on_early_and_loop_returns() {
    let arguments = [i64::MIN, -11, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12, i64::MAX];
    let allowances: Vec<_> = (0..30).chain([40, 72, 100]).collect();
    linked_dispatch(
        "ensures",
        &[
            (ENSURES_ORDER, 2),
            (ENSURES_LOCALS, 3),
            (ENSURES_LOOPS, 3),
            (ENSURES_RETURN_FAULT, 2),
        ],
        &allowances,
        &arguments,
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn linked_dispatch(label: &str, programs: &[(&str, u64)], allowances: &[u32], arguments: &[i64]) {
    use scarp::{
        diagnostics::Span,
        native_object::{
            CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_INTEGER_OVERFLOW,
            CHECKED_KERNEL_POSTCONDITION_FAILURE, CHECKED_KERNEL_PRECONDITION_FAILURE,
            CHECKED_KERNEL_WORK_LIMIT,
        },
        resolver::CallableCatalog,
        value::Value,
        ExecutionLimits, ExecutionOptions, RunError,
    };
    use std::{fs, path::PathBuf, process::Command};

    let cc = std::env::var_os("SCARP_CC").unwrap_or_else(|| "cc".into());
    if Command::new(&cc).arg("--version").output().is_err() {
        assert!(
            std::env::var_os("SCARP_REQUIRE_C").is_none(),
            "C compiler required"
        );
        return;
    }
    struct TempDirectory(PathBuf);
    impl Drop for TempDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let directory = TempDirectory(
        std::env::temp_dir().join(format!("scarp-native-{label}-match-{}", std::process::id())),
    );
    fs::create_dir(&directory.0).unwrap();
    let object = directory.0.join("function.o");
    let harness = directory.0.join("harness.c");
    let binary = directory.0.join("harness");
    fs::write(
        &harness,
        r#"#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
struct result { int64_t value; uint32_t status; uint32_t span_id; };
extern struct result scarp_bounded_integer_function(int64_t);
int main(int argc, char **argv) {
    alarm(5);
    for (int i = 1; i < argc; ++i) {
        int64_t arg = strtoll(argv[i], NULL, 10);
        struct result r = scarp_bounded_integer_function(arg);
        struct result again = scarp_bounded_integer_function(arg);
        if (r.value != again.value || r.status != again.status || r.span_id != again.span_id)
            return 2;
        printf("%" PRId64 " %" PRIu32 " %" PRIu32 "\n", r.value, r.status, r.span_id);
    }
    return 0;
}
"#,
    )
    .unwrap();

    let mut comparisons = 0;
    for &(source, slots) in programs {
        let interpreter = CallableCatalog::from_program(scarp::compile(source).unwrap())
            .bind_exact(0)
            .unwrap();
        for &allowance in allowances {
            let artifact = emit_elf64_bounded_integer_function(source, allowance).unwrap();
            fs::write(&object, &artifact.object).unwrap();
            let linked = Command::new(&cc)
                .args([
                    "-std=c11",
                    "-O2",
                    "-pedantic",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                ])
                .arg(&harness)
                .arg(&object)
                .arg("-o")
                .arg(&binary)
                .output()
                .unwrap();
            assert!(
                linked.status.success(),
                "{}",
                String::from_utf8_lossy(&linked.stderr)
            );
            let native = Command::new(&binary)
                .args(arguments.iter().map(i64::to_string))
                .output()
                .unwrap();
            assert!(native.status.success());
            let stdout = std::str::from_utf8(&native.stdout).unwrap();
            let rows: Vec<_> = stdout.lines().collect();
            assert_eq!(rows.len(), arguments.len());
            for (row, &argument) in rows.into_iter().zip(arguments) {
                let fields: Vec<_> = row.split_whitespace().collect();
                assert_eq!(fields.len(), 3);
                let value = fields[0].parse::<i64>().unwrap();
                let status = fields[1].parse::<u32>().unwrap();
                let span_id = fields[2].parse::<usize>().unwrap();
                // Rust-host invocation charges one frame setup event plus
                // its slot count before the first native-metered event.
                let mut output = Vec::new();
                let mut errors = Vec::new();
                let options = ExecutionOptions {
                    limits: ExecutionLimits {
                        max_steps: u64::from(allowance) + 1 + slots,
                        ..ExecutionLimits::default()
                    },
                    ..ExecutionOptions::default()
                };
                match interpreter.invoke_with_io_and_options(
                    vec![Value::Integer(argument)],
                    &mut output,
                    &mut errors,
                    options,
                ) {
                    Ok(expected) => {
                        assert_eq!((status, span_id), (0, 0));
                        assert_eq!(Value::Integer(value), expected);
                    }
                    Err(RunError::Diagnostic(error)) => {
                        let expected_status = match error.kind {
                            DiagnosticKind::ExecutionLimit => CHECKED_KERNEL_WORK_LIMIT,
                            DiagnosticKind::DivisionByZero => CHECKED_KERNEL_DIVISION_BY_ZERO,
                            DiagnosticKind::ArithmeticOverflow => CHECKED_KERNEL_INTEGER_OVERFLOW,
                            DiagnosticKind::ContractViolation => {
                                if error.message.starts_with("ensures") {
                                    CHECKED_KERNEL_POSTCONDITION_FAILURE
                                } else {
                                    CHECKED_KERNEL_PRECONDITION_FAILURE
                                }
                            }
                            _ => panic!("{error:?}"),
                        };
                        let span = artifact
                            .failure_spans
                            .get(span_id)
                            .copied()
                            .unwrap_or(Span::default());
                        assert_eq!(
                            (value, status, span),
                            (0, expected_status, error.span),
                            "source={source}, argument={argument}, allowance={allowance}"
                        );
                    }
                    Err(error) => panic!("{error:?}"),
                }
                assert!(output.is_empty() && errors.is_empty());
                comparisons += 1;
            }
        }
    }
    assert_eq!(
        comparisons,
        programs.len() * allowances.len() * arguments.len()
    );
}
