use scarp::{diagnostics::DiagnosticKind, ExecutionLimits, RunError};

const BIG: &str = "1.7976931348623157e308";

fn source(tail: &str) -> String {
    format!("print(sum([{BIG}, {BIG}, -{BIG}, -{BIG}, {tail}]));")
}

fn run(program: &str) -> String {
    let mut output = Vec::new();
    scarp::run(program, &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn finite_results_survive_overflowing_prefixes() {
    for (tail, expected) in [
        ("1.0", "1.0\n"),
        ("-1.0", "-1.0\n"),
        ("5e-324", "5e-324\n"),
        ("-5e-324", "-5e-324\n"),
        ("-0.0", "0.0\n"),
        ("2.2250738585072014e-308", "2.2250738585072014e-308\n"),
    ] {
        assert_eq!(run(&source(tail)), expected);
    }
    let mirrored = format!("print(sum([-{BIG}, -{BIG}, {BIG}, {BIG}, -1.0]));");
    assert_eq!(run(&mirrored), "-1.0\n");
}

#[test]
fn exact_retry_rounds_halfway_to_even_and_keeps_sticky_bits() {
    for (tail, expected) in [
        ("1.0, 1.1102230246251565e-16", "1.0\n"),
        (
            "1.0, 1.1102230246251565e-16, 5e-324",
            "1.0000000000000002\n",
        ),
        ("1.0, 3.3306690738754696e-16", "1.0000000000000004\n"),
        (
            "-1.0, -1.1102230246251565e-16, -5e-324",
            "-1.0000000000000002\n",
        ),
    ] {
        assert_eq!(run(&source(tail)), expected);
    }
}

#[test]
fn max_finite_rescue_and_true_overflow_are_distinct() {
    assert_eq!(
        run(&source("1.7976931348623157e308, 4.9896007738368e291")),
        format!("{BIG}\n")
    );
    for tail in [
        "1.7976931348623157e308, 9.9792015476736e291",
        "-1.7976931348623157e308, -9.9792015476736e291",
        "1.7976931348623157e308, 1.7976931348623157e308",
    ] {
        let mut output = Vec::new();
        let program = format!("print(\"queued\"); {}", source(tail));
        let RunError::Diagnostic(diagnostic) = scarp::run(&program, &mut output).unwrap_err()
        else {
            panic!("expected a structured numeric failure");
        };
        assert_eq!(diagnostic.kind, DiagnosticKind::NonFiniteNumber);
        assert!(output.is_empty());
    }
}

#[test]
fn ordinary_compensation_retains_output_and_empty_behavior() {
    assert_eq!(
        run("print(sum([1e16, 1.0, -1e16])); print(sum([-0.0, -0.0])); print(sum([]));"),
        "1.0\n0.0\n0.0\n"
    );
}

#[test]
fn overflow_retry_prepays_work_without_emitting_partial_output() {
    let program = format!("print(\"queued\"); {}", source("1.0"));
    let mut output = Vec::new();
    let limits = ExecutionLimits {
        max_steps: 100,
        ..ExecutionLimits::default()
    };
    let RunError::Diagnostic(error) =
        scarp::run_with_limits(&program, &mut output, limits).unwrap_err()
    else {
        panic!("expected an exact-retry work diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::ExecutionLimit);
    assert!(output.is_empty());
}
