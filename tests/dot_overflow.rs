use scarp::{diagnostics::DiagnosticKind, ExecutionLimits, RunError};

fn run(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn vector_dot_recovers_from_product_and_sum_overflow() {
    assert_eq!(
        run("print(dot([1e308, 1e308, 4.0], [2.0, -2.0, 0.25]));
             print(dot([1e308, 1e308, -1e308], [1.0, 1.0, 1.0]));
             print(dot([1e308, 1e308], [2.0, -2.0]));
             print(dot([1e308, 1e308, -4.0], [2.0, -2.0, 0.25]));"),
        "1.0\n1e308\n0.0\n-1.0\n"
    );
}

#[test]
fn retry_rounds_ties_in_subnormal_and_normal_ranges() {
    assert_eq!(
        run("bind a = [1e308, 1e308, 5e-324];
             print(dot(a, [2.0, -2.0, 0.5]));
             print(dot(a, [2.0, -2.0, -0.5]));
             print(dot(a, [2.0, -2.0, 1.5]));
             print(dot([1e308, 1e308, 1.0, 1.0], [2.0, -2.0, 1.0, 1.1102230246251565e-16]));
             print(dot([1e308, 1e308, 1.0, 1.0], [2.0, -2.0, 1.0, 3.3306690738754696e-16]));
             print(dot([1e308, 1e308, 1.7976931348623157e308], [2.0, -2.0, 1.0]));"),
        "0.0\n-0.0\n1e-323\n1.0\n1.0000000000000004\n1.7976931348623157e308\n"
    );
}

#[test]
fn true_rounded_overflow_still_rejects_before_output() {
    let source = "print(42); print(dot([1e308, 1e308, 1.7976931348623157e308, 1.0],
                                         [2.0, -2.0, 1.0, 9.9792015476736e291]));";
    let mut output = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut output).unwrap_err() else {
        panic!("expected a numeric diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::NonFiniteNumber);
    assert!(output.is_empty());
}

#[test]
fn overflow_retry_is_metered_before_accumulating() {
    let source = "print(42); print(dot([1e308, 1e308], [2.0, -2.0]));";
    let mut output = Vec::new();
    let limits = ExecutionLimits {
        max_steps: 100,
        ..ExecutionLimits::default()
    };
    let RunError::Diagnostic(error) =
        scarp::run_with_limits(source, &mut output, limits).unwrap_err()
    else {
        panic!("expected a work-budget diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::ExecutionLimit);
    assert!(output.is_empty());
}
