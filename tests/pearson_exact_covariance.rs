use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::{self, Builtin},
    value::{NumericVector, Value},
};

fn pair(left: &[f64], right: &[f64]) -> [Value; 2] {
    [
        Value::Vector(NumericVector::new(left).unwrap()),
        Value::Vector(NumericVector::new(right).unwrap()),
    ]
}

fn pearson(left: &[f64], right: &[f64]) -> f64 {
    numeric::evaluate(Builtin::PearsonCorrelation, &pair(left, right), u64::MAX)
        .unwrap()
        .as_float()
        .unwrap()
}

#[test]
fn apparent_zero_after_lossy_pivot_retries_exact_covariance() {
    let tiny = f64::from_bits(1);
    let y = [1.0, 1.0, 1.0, -1.0];
    for (large, small) in [(1.0, 1e-30), (f64::MAX, 1.0), (1.0, tiny), (f64::MAX, tiny)] {
        // x sums to zero and x*y sums to exactly 2*small. The square
        // of the tiny scale ratio does not affect the binary64 norm.
        let expected = (2.0 / 6.0_f64.sqrt()) * (small / large);
        let x = [large, -large, small, -small];
        let actual = pearson(&x, &y);
        if expected.is_subnormal() || expected == 0.0 {
            assert_eq!(actual.to_bits().abs_diff(expected.to_bits()), 0);
        } else {
            assert!((actual / expected - 1.0).abs() < 6.0 * f64::EPSILON);
        }
        let negative = [large, -large, -small, small];
        assert_eq!(pearson(&negative, &y).to_bits(), (-actual).to_bits());
        // Exact cancellation must not create a nonzero residual.
        assert_eq!(pearson(&x, &[1.0, 1.0, -1.0, -1.0]), 0.0);
    }
}

#[test]
fn exact_covariance_retry_is_prepaid_without_vector_scratch() {
    let inputs = pair(&[1.0, -1.0, 1e-30, -1e-30], &[1.0, 1.0, 1.0, -1.0]);
    let work = 12 * 4 + 200 * 4 + 12_000;
    assert_eq!(
        numeric::evaluate_with_vector_limit(Builtin::PearsonCorrelation, &inputs, work - 1, 0)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    let value = numeric::evaluate_with_vector_limit(Builtin::PearsonCorrelation, &inputs, work, 0)
        .unwrap()
        .as_float()
        .unwrap();
    assert!(value > 0.0);

    let ordinary_orthogonal = pair(&[-1.0, 0.0, 1.0], &[1.0, -2.0, 1.0]);
    assert_eq!(
        numeric::evaluate_with_vector_limit(
            Builtin::PearsonCorrelation,
            &ordinary_orthogonal,
            36,
            0
        )
        .unwrap()
        .as_float(),
        Some(0.0)
    );
}
