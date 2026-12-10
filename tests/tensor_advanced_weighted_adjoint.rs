use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{math_unary_backward, TensorLimits, TensorMathUnary},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 1000,
    max_vector_bytes: 1000,
};

fn tensor(values: &[f64]) -> NumericTensor {
    NumericTensor::new(values, &[values.len()]).unwrap()
}

fn near(actual: f64, expected: f64) {
    assert!(actual.is_finite(), "{actual}");
    assert_ne!(actual, 0.0, "lost expected {expected}");
    assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
    assert!(
        actual.to_bits().abs_diff(expected.to_bits()) <= 4,
        "{actual:?} is not within four ulps of {expected:?}"
    );
}

#[test]
fn wide_weight_recovers_positive_and_negative_tails() {
    let x = tensor(&[1e200, -1e200, 1e300, -1e300]);
    let g = tensor(&[1e300, -1e300, 1e300, -1e300]);
    for (op, sign) in [
        (TensorMathUnary::Atan, 1.0),
        (TensorMathUnary::Softsign, 1.0),
        (TensorMathUnary::Reciprocal, -1.0),
    ] {
        let actual = math_unary_backward(op, &x, &g, LIMITS).unwrap();
        assert_eq!(actual.shape(), [4]);
        for (actual, expected) in actual
            .cells()
            .iter()
            .zip([1e-100, -1e-100, 1e-300, -1e-300])
        {
            near(actual.get(), sign * expected);
        }
    }
}

#[test]
fn reciprocal_weights_before_local_overflow_and_retains_subnormal_result() {
    let x = tensor(&[1e-200, -1e-200, 1e160, -1e160]);
    let g = tensor(&[1e-300, -1e-300, 5e-4, -5e-4]);
    let actual = math_unary_backward(TensorMathUnary::Reciprocal, &x, &g, LIMITS).unwrap();
    near(actual.cells()[0].get(), -1e100);
    near(actual.cells()[1].get(), 1e100);
    assert_eq!(
        actual.cells()[2].get().to_bits(),
        (-f64::from_bits(1)).to_bits()
    );
    assert_eq!(
        actual.cells()[3].get().to_bits(),
        f64::from_bits(1).to_bits()
    );
}

#[test]
fn reciprocal_still_checks_forward_domain_and_true_weighted_overflow() {
    for (x, g, expected) in [
        (0.0, 0.0, DiagnosticKind::NumericDomain),
        (-0.0, 0.0, DiagnosticKind::NumericDomain),
        (f64::from_bits(1), 0.0, DiagnosticKind::NonFiniteNumber),
        (1e-200, 1.0, DiagnosticKind::NonFiniteNumber),
    ] {
        let actual = math_unary_backward(
            TensorMathUnary::Reciprocal,
            &tensor(&[x]),
            &tensor(&[g]),
            LIMITS,
        );
        assert_eq!(actual.unwrap_err().kind, expected);
    }
    let zero = math_unary_backward(
        TensorMathUnary::Reciprocal,
        &tensor(&[1e-200]),
        &tensor(&[-0.0]),
        LIMITS,
    )
    .unwrap();
    assert_eq!(zero.cells()[0].get().to_bits(), 0);
}

#[test]
fn source_tape_applies_the_same_weighted_rule_as_explicit_backward() {
    let cases = [
        ("atan", "1e200", "1e300", 1e-100),
        ("softsign", "-1e300", "-1e300", -1e-300),
        ("reciprocal", "1e-200", "1e-300", -1e100),
    ];
    for (name, point, seed, expected) in cases {
        let source = format!(
            "bind x:tensor<float,1>=[{point}]; bind g:tensor<float,1>=[{seed}];\n\
             print(tensor_{name}_backward(x,g)[0]);\n\
             bind tape = tensor_value_grad(x, tensor_sum(tensor_{name}(x) * g));\n\
             print(tape[1][0]);"
        );
        let mut out = Vec::new();
        scarp::run(&source, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let mut lines = text.lines();
        let direct = lines.next().unwrap().parse().unwrap();
        let taped: f64 = lines.next().unwrap().parse().unwrap();
        assert_eq!(direct, taped);
        assert!(lines.next().is_none());
        near(direct, expected);
    }
}

#[test]
fn weighted_adjoint_keeps_the_existing_shape_and_accounted_operation_budget() {
    let x = tensor(&[1e200]);
    let g = tensor(&[1e300]);
    let exact = TensorLimits {
        max_steps: 20,
        max_vector_bytes: std::mem::size_of::<f64>(),
    };
    math_unary_backward(TensorMathUnary::Atan, &x, &g, exact).unwrap();
    let tight = TensorLimits {
        max_steps: 19,
        ..exact
    };
    assert_eq!(
        math_unary_backward(TensorMathUnary::Atan, &x, &g, tight)
            .unwrap_err()
            .kind,
        DiagnosticKind::ExecutionLimit
    );
    let wrong = NumericTensor::new(&[1e300], &[1, 1]).unwrap();
    assert_eq!(
        math_unary_backward(TensorMathUnary::Atan, &x, &wrong, exact)
            .unwrap_err()
            .kind,
        DiagnosticKind::VectorLength
    );
}
