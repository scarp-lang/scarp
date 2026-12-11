use scarp::{
    diagnostics::DiagnosticKind,
    numeric::{self, Builtin},
    value::{NumericVector, Value},
};

fn pair(logits: &[f64], gradients: &[f64]) -> [Value; 2] {
    [
        Value::Vector(NumericVector::new(logits).unwrap()),
        Value::Vector(NumericVector::new(gradients).unwrap()),
    ]
}

fn gradient(input: &[Value; 2], work: u64) -> Vec<f64> {
    numeric::evaluate(Builtin::SoftmaxBackward, input, work)
        .unwrap()
        .as_vector()
        .unwrap()
        .as_slice()
        .iter()
        .map(|lane| lane.get())
        .collect()
}

fn close_bits(actual: f64, expected: f64, tolerance: u64) {
    assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
    assert!(
        actual.to_bits().abs_diff(expected.to_bits()) <= tolerance,
        "{actual:?} != {expected:?}"
    );
}

#[test]
fn zeros_and_subnormals_are_lifted_before_weighting() {
    // Reference: exp(shift) times represented 1e308, rounded to binary64.
    // A unique leading zero upstream makes the opposite lane exactly the
    // negative of the tail at binary64 precision.
    for (shift, expected) in [
        (-750.0, 1.901_684_963_475_006_4e-18),
        (-1430.0, 9.096_846_748e-314),
        (-1455.0, 0.0),
    ] {
        for sign in [-1.0, 1.0] {
            let values = gradient(&pair(&[0.0, shift], &[0.0, sign * 1e308]), 44);
            if expected == 0.0 {
                assert_eq!(values, [0.0, 0.0]);
            } else {
                close_bits(values[0], -sign * expected, 4);
                close_bits(values[1], sign * expected, 4);
            }
        }
    }
    let result = gradient(&pair(&[0.0, 0.0, -710.0], &[0.0, 0.0, 1e308]), 56);
    close_bits(result[2], 0.223_814_311_283_756_5, 4);
    close_bits(result[0], -result[2] / 2.0, 1);
    assert_eq!(result[0], result[1]);
}

#[test]
fn work_is_charged_before_each_weighted_retry() {
    let deep = pair(&[0.0, -750.0], &[0.0, 1e308]);
    for steps in [33, 43] {
        let error = numeric::evaluate(Builtin::SoftmaxBackward, &deep, steps).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::ExecutionLimit);
    }
    assert_ne!(gradient(&deep, 44)[1], 0.0);
    let ordinary = pair(&[0.0, 0.0], &[0.0, 8.0]);
    assert_eq!(gradient(&ordinary, 24), [-2.0, 2.0]);
    let constant = pair(&[0.0, -750.0], &[1e308, 1e308]);
    assert_eq!(gradient(&constant, 24), [0.0, 0.0]);
}
