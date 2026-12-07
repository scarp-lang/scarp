use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{math_unary_backward, TensorLimits, TensorMathUnary},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 100,
    max_vector_bytes: 32,
};

fn t(values: &[f64]) -> NumericTensor {
    NumericTensor::new(values, &[values.len()]).unwrap()
}

#[test]
fn large_unweighted_slopes_are_not_materialized_before_a_tiny_cotangent() {
    let x = 2.0_f64.powi(-600);
    let grads = math_unary_backward(
        TensorMathUnary::Reciprocal,
        &t(&[x, -x, x, -x]),
        &t(&[x, x, -x, 0.0]),
        LIMITS,
    )
    .unwrap();
    assert_eq!(grads, t(&[-1.0 / x, -1.0 / x, 1.0 / x, 0.0]));
}

#[test]
fn tiny_slopes_need_not_round_to_zero_before_weighting() {
    let x = 2.0_f64.powi(600);
    let values = t(&[x, -x, x, -x]);
    let cotangents = t(&[x, x, -x, 0.0]);
    for operation in [TensorMathUnary::Atan, TensorMathUnary::Softsign] {
        let gradients = math_unary_backward(operation, &values, &cotangents, LIMITS).unwrap();
        assert_eq!(gradients, t(&[1.0 / x, 1.0 / x, -1.0 / x, 0.0]));
    }
    let gradients =
        math_unary_backward(TensorMathUnary::Reciprocal, &values, &cotangents, LIMITS).unwrap();
    assert_eq!(gradients, t(&[-1.0 / x, -1.0 / x, 1.0 / x, 0.0]));
}

#[test]
fn asinh_uses_the_weighted_hypot_without_rounding_a_subnormal_slope_first() {
    let max = f64::MAX;
    let gradients = math_unary_backward(
        TensorMathUnary::Asinh,
        &t(&[max, -max, max, 0.0]),
        &t(&[max, max, -max, -1.0]),
        LIMITS,
    )
    .unwrap();
    assert_eq!(gradients, t(&[1.0, 1.0, -1.0, -1.0]));
}

#[test]
fn weighted_slopes_retain_error_precedence_zero_weight_and_work_limits() {
    let root = TensorMathUnary::Reciprocal;
    assert_eq!(
        math_unary_backward(root, &t(&[0.0]), &t(&[0.0]), LIMITS)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
    assert_eq!(
        math_unary_backward(root, &t(&[f64::from_bits(1)]), &t(&[0.0]), LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
    let tiny = t(&[2.0_f64.powi(-600)]);
    assert_eq!(
        math_unary_backward(root, &tiny, &t(&[1.0]), LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
    assert_eq!(
        math_unary_backward(root, &tiny, &t(&[0.0]), LIMITS).unwrap(),
        t(&[0.0])
    );
    assert_eq!(
        math_unary_backward(
            root,
            &tiny,
            &t(&[0.0]),
            TensorLimits {
                max_steps: 19,
                max_vector_bytes: 8
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        math_unary_backward(
            root,
            &tiny,
            &t(&[0.0]),
            TensorLimits {
                max_steps: 20,
                max_vector_bytes: 7
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn source_backward_uses_the_range_safe_kernels() {
    let source = r#"
        bind tiny: tensor<float, 1> = [1.0e-200];
        bind huge: tensor<float, 1> = [1.0e200];
        print(tensor_reciprocal_backward(tiny, tiny)[0]);
        print(tensor_atan_backward(huge, huge)[0]);
        print(tensor_softsign_backward(huge, huge)[0]);
    "#;
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    let lines: Vec<f64> = String::from_utf8(bytes)
        .unwrap()
        .lines()
        .map(|line| line.parse().unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    for (actual, expected) in lines.into_iter().zip([-1.0e200, 1.0e-200, 1.0e-200]) {
        assert!((actual / expected - 1.0).abs() <= 2.0 * f64::EPSILON);
    }
}
