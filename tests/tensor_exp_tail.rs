use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{math_unary, math_unary_backward, TensorLimits, TensorMathUnary},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 10_000,
    max_vector_bytes: 10_000,
};

fn tensor(items: &[f64]) -> NumericTensor {
    NumericTensor::new(items, &[items.len()]).unwrap()
}

fn within_ulps(actual: f64, expected: f64, max: u64) {
    assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
    assert!(
        actual.to_bits().abs_diff(expected.to_bits()) <= max,
        "{actual:e}, expected {expected:e}"
    );
}

#[test]
fn separately_rounded_exponential_does_not_destroy_a_weighted_tail() {
    // References computed from the exact stored binary64 inputs using
    // 95-digit independent decimal exponentiation.
    let x = [-708.5, -750.0, -1000.0, -1024.0, -1024.25, -1300.0];
    let expected = [
        2.0061323053313058e-8,
        1.9016849634750064e-26,
        5.075958897549457e-135,
        1.91624277794798e-145,
        1.492371376020811e-145,
        2.6132052725318353e-265,
    ];
    for operation in [TensorMathUnary::Expm1, TensorMathUnary::Elu] {
        for sign in [1.0, -1.0] {
            let a =
                math_unary_backward(operation, &tensor(&x), &tensor(&[sign * 1e300; 6]), LIMITS)
                    .unwrap();
            for (actual, expect) in a.cells().iter().zip(expected) {
                within_ulps(actual.get(), expect * sign, 4);
            }
        }
    }
}

#[test]
fn weighted_tail_preserves_subnormal_and_zero_results() {
    for operation in [TensorMathUnary::Expm1, TensorMathUnary::Elu] {
        let x = tensor(&[-1454.0, -1454.0, -1455.0, -1501.0, -750.0, -750.0]);
        let g = tensor(&[f64::MAX, -f64::MAX, f64::MAX, -f64::MAX, 0.0, 5e-324]);
        let result = math_unary_backward(operation, &x, &g, LIMITS).unwrap();
        let expected = [1, (1 << 63) | 1, 0, 1 << 63, 0, 0];
        for (actual, bits) in result.cells().iter().zip(expected) {
            assert_eq!(actual.get().to_bits(), bits);
        }
    }
}

#[test]
fn residual_is_not_rounded_twice_near_the_three_factor_boundary() {
    // The exact results are 0.49, 0.51, 1.49 and 1.51 minimum units.
    // Multiplying by both fixed factors before the residual exponential
    // can move a rounded intermediate over the final half-unit boundary.
    let x = tensor(&[-1024.125; 4]);
    let g = tensor(&[
        1.4315845939939552e121,
        1.4900166182386064e121,
        4.353185806226517e121,
        4.411617830471168e121,
    ]);
    for operation in [TensorMathUnary::Expm1, TensorMathUnary::Elu] {
        let result = math_unary_backward(operation, &x, &g, LIMITS).unwrap();
        for (actual, expected) in result.cells().iter().zip([0, 1, 1, 2]) {
            assert_eq!(actual.get().to_bits(), expected);
        }
    }
}

#[test]
fn tail_work_is_prepaid_and_ordinary_and_zero_seed_costs_are_unchanged() {
    let exact = TensorLimits {
        max_steps: 25,
        max_vector_bytes: 8,
    };
    for operation in [TensorMathUnary::Expm1, TensorMathUnary::Elu] {
        let x = tensor(&[-750.0]);
        let g = tensor(&[1e300]);
        math_unary_backward(operation, &x, &g, exact).unwrap();
        let short = TensorLimits {
            max_steps: 24,
            ..exact
        };
        assert_eq!(
            math_unary_backward(operation, &x, &g, short)
                .unwrap_err()
                .kind,
            DiagnosticKind::ExecutionLimit
        );
        let ordinary = TensorLimits {
            max_steps: 20,
            ..exact
        };
        math_unary_backward(operation, &tensor(&[-2.0]), &g, ordinary).unwrap();
        math_unary_backward(operation, &x, &tensor(&[0.0]), ordinary).unwrap();
    }
    assert_eq!(
        math_unary(TensorMathUnary::Expm1, &tensor(&[1000.0]), exact)
            .unwrap_err()
            .kind,
        DiagnosticKind::NonFiniteNumber
    );
    assert_eq!(
        math_unary_backward(
            TensorMathUnary::Expm1,
            &tensor(&[1000.0]),
            &tensor(&[0.0]),
            exact
        )
        .unwrap_err()
        .kind,
        DiagnosticKind::NonFiniteNumber
    );
}

#[test]
fn source_vjps_keep_representable_tail_and_do_not_change_forward_output() {
    let source = r#"
        bind x:tensor<float,1>=[-750.0];
        bind g:tensor<float,1>=[1e300];
        print(tensor_expm1(x)[0], tensor_elu(x)[0]);
        print(tensor_expm1_backward(x,g)[0] > 1.9e-26);
        print(tensor_elu_backward(x,g)[0] > 1.9e-26);
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"-1.0 -1.0\ntrue\ntrue\n");
}
