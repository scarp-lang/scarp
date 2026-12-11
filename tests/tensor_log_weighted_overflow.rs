use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{math_unary_backward, TensorLimits, TensorMathUnary},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 10_000,
    max_vector_bytes: 10_000,
};

fn weighted(op: TensorMathUnary, x: f64, g: f64) -> Result<u64, Kind> {
    let input = NumericTensor::new(&[x], &[1]).unwrap();
    let upstream = NumericTensor::new(&[g], &[1]).unwrap();
    math_unary_backward(op, &input, &upstream, LIMITS)
        .map(|out| out.cells()[0].get().to_bits())
        .map_err(|err| err.kind)
}

#[test]
fn overflowing_local_log_slopes_have_finite_weighted_gradients() {
    let unit = f64::from_bits(1);
    for (op, expected) in [
        (TensorMathUnary::Log2, 1.442_695_040_888_963_4_f64),
        (TensorMathUnary::Log10, 0.434_294_481_903_251_8_f64),
    ] {
        for power in [1, 2, 8, 16, 1024, 1 << 40] {
            let x = f64::from_bits(power);
            assert_eq!(weighted(op, x, x), Ok(expected.to_bits()));
            assert_eq!(weighted(op, x, -x), Ok((-expected).to_bits()));
        }
        assert_eq!(weighted(op, unit, 0.0), Ok(0.0_f64.to_bits()));
        assert_eq!(weighted(op, unit, -0.0), Ok(0.0_f64.to_bits()));
        assert_eq!(weighted(op, unit, 1.0), Err(Kind::NonFiniteNumber));
        assert_eq!(weighted(op, 0.0, 0.0), Err(Kind::NumericDomain));
    }
}

#[test]
fn log10_can_rescue_a_quotient_that_already_overflowed() {
    let q = f64::from_bits(1);
    // 2^-50 / 2^-1074 is 2^1024, just outside binary64.
    let g = 8.881_784_197_001_252e-16_f64;
    assert!((g / q).is_infinite());
    let want = 7.807_282_086_260_621e307_f64;
    for sign in [1.0, -1.0] {
        assert_eq!(
            weighted(TensorMathUnary::Log10, q, sign * g),
            Ok((sign * want).to_bits())
        );
        assert_eq!(
            weighted(TensorMathUnary::Log2, q, sign * g),
            Err(Kind::NonFiniteNumber)
        );
    }
}

#[test]
fn ordinary_gradients_keep_staged_rounding() {
    for (op, inv_ln) in [
        (TensorMathUnary::Log2, 1.0 / std::f64::consts::LN_2),
        (TensorMathUnary::Log10, 1.0 / std::f64::consts::LN_10),
    ] {
        for x in [2.0e-308, 0.125, 0.7, 2.0, 33.0, f64::MAX] {
            for g in [-0.9_f64, -0.25, 0.25, 0.9] {
                assert_eq!(weighted(op, x, g), Ok((g * (inv_ln / x)).to_bits()));
            }
        }
    }
}

#[test]
fn scarp_direct_and_graph_forms_weight_before_rounding() {
    let source = r#"
        bind x: tensor<float, 1> = [4.9406564584124654e-324];
        bind g: tensor<float, 1> = x;
        print(tensor_log2_backward(x, g)[0]);
        print(tensor_log10_backward(x, g)[0]);
        bind a = tensor_value_grad(x, tensor_sum(tensor_log2(x) * g));
        bind b = tensor_value_grad(x, tensor_sum(tensor_log10(x) * g));
        print(a[1][0]);
        print(b[1][0]);
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "1.4426950408889634\n0.4342944819032518\n1.4426950408889634\n0.4342944819032518\n"
    );
}

#[test]
fn weighted_gradient_overflow_classification_uses_the_exact_midpoint() {
    let x = f64::from_bits(3);
    let finite = 1.846_915_102_347_988_6e-15_f64;
    assert!(((finite / x) * std::f64::consts::LOG2_E).is_infinite());
    let too_large = f64::from_bits(finite.to_bits() + 1);
    for sign in [1.0, -1.0] {
        assert_eq!(
            weighted(TensorMathUnary::Log2, x, sign * finite),
            Ok((sign * f64::MAX).to_bits())
        );
        assert_eq!(
            weighted(TensorMathUnary::Log2, x, sign * too_large),
            Err(Kind::NonFiniteNumber)
        );
    }

    let x = f64::from_bits(264_394_569_244_181);
    let too_large = 0.540_715_022_810_041_6_f64;
    assert_eq!((too_large * std::f64::consts::LOG10_E) / x, f64::MAX);
    let finite = f64::from_bits(too_large.to_bits() - 1);
    for sign in [1.0, -1.0] {
        let result = f64::from_bits(weighted(TensorMathUnary::Log10, x, sign * finite).unwrap());
        assert_eq!(result.signum(), sign);
        assert!(result.abs().to_bits() >= f64::MAX.to_bits() - 2);
        assert_eq!(
            weighted(TensorMathUnary::Log10, x, sign * too_large),
            Err(Kind::NonFiniteNumber)
        );
    }
}
