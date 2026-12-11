use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{math_unary, math_unary_backward, TensorLimits, TensorMathUnary},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 1_000,
    max_vector_bytes: 1_000,
};

fn tensor(values: &[f64]) -> NumericTensor {
    NumericTensor::new(values, &[values.len()]).unwrap()
}

#[test]
fn gelu_negative_shoulder_retains_small_values_and_slopes() {
    let input = tensor(&[-7.999_999_999_999_999, -7.5, -7.0, -6.0, -4.0]);
    let output = math_unary(TensorMathUnary::Gelu, &input, LIMITS).unwrap();
    let gradient =
        math_unary_backward(TensorMathUnary::Gelu, &input, &tensor(&[1.0; 5]), LIMITS).unwrap();
    // Rounded from a 100-digit calculation with the binary64 coefficients
    // and input values. Rounding in the inner polynomial is still permitted.
    let expected = [
        (0xbbad_5a28_7743_46b6_u64, 0xbbeb_d4c7_e923_8eaa_u64),
        (0xbc52_8592_962f_856b, 0xbc8f_4383_ae8f_5aa5),
        (0xbce4_db0b_ddce_48f2, 0xbd1f_21e8_7bed_5824),
        (0xbdd7_32df_96e7_5a62, 0xbe0a_7dc3_c93f_6b8b),
        (0xbf12_6a20_335d_dd3a, 0xbf35_f66f_2bf9_4de6),
    ];
    for ((y, g), (expected_y, expected_g)) in
        output.cells().iter().zip(gradient.cells()).zip(expected)
    {
        assert!(y.get().to_bits().abs_diff(expected_y) <= 128, "{y:?}");
        assert!(g.get().to_bits().abs_diff(expected_g) <= 128, "{g:?}");
    }
}

#[test]
fn gelu_preserves_saturation_and_zero_cotangent_conventions() {
    let input = tensor(&[-f64::MAX, -8.0, -7.5, 8.0, f64::MAX]);
    let output = math_unary(TensorMathUnary::Gelu, &input, LIMITS).unwrap();
    let gradient = math_unary_backward(
        TensorMathUnary::Gelu,
        &input,
        &tensor(&[1.0, 1.0, -0.0, 1.0, -2.0]),
        LIMITS,
    )
    .unwrap();
    assert_eq!(output.cells()[0].get().to_bits(), 0);
    assert_eq!(output.cells()[1].get().to_bits(), 0);
    assert_eq!(output.cells()[3].get(), 8.0);
    assert_eq!(output.cells()[4].get(), f64::MAX);
    for value in &gradient.cells()[..3] {
        assert_eq!(value.get().to_bits(), 0);
    }
    assert_eq!(gradient.cells()[3].get(), 1.0);
    assert_eq!(gradient.cells()[4].get(), -2.0);
}

#[test]
fn gelu_shoulder_does_not_change_fixed_per_cell_work() {
    let input = tensor(&[-7.5]);
    let upstream = tensor(&[1.0]);
    for (steps, backward) in [(10, false), (20, true)] {
        let apply = |max_steps| {
            let limits = TensorLimits {
                max_steps,
                ..LIMITS
            };
            if backward {
                math_unary_backward(TensorMathUnary::Gelu, &input, &upstream, limits)
            } else {
                math_unary(TensorMathUnary::Gelu, &input, limits)
            }
        };
        assert!(apply(steps).unwrap().cells()[0].get() < 0.0);
        assert_eq!(
            apply(steps - 1).unwrap_err().kind,
            DiagnosticKind::ExecutionLimit
        );
    }
}

#[test]
fn gelu_ambiguous_zero_boundary_keeps_the_published_result() {
    let x = -7.999_999_999_999_999;
    let weight = 5.239_535_819_833_14e-305;
    let input = tensor(&[x, x, x, x]);
    let upstream = tensor(&[weight, -weight, weight * 2.0, -weight * 2.0]);
    let apply = |max_steps| {
        math_unary_backward(
            TensorMathUnary::Gelu,
            &input,
            &upstream,
            TensorLimits {
                max_steps,
                ..LIMITS
            },
        )
    };
    let output = apply(100).unwrap();
    let bits: Vec<_> = output
        .cells()
        .iter()
        .map(|cell| cell.get().to_bits())
        .collect();
    assert_eq!(bits, [0, 1_u64 << 63, (1_u64 << 63) | 1, 1]);
    assert_eq!(apply(99).unwrap_err().kind, DiagnosticKind::ExecutionLimit);
}

#[test]
fn positive_weighted_and_graph_gelu_use_the_same_shoulder_slope() {
    let source = r#"
        bind x: tensor<float, 1> = [-7.5];
        bind g: tensor<float, 1> = [2.0];
        bind direct = tensor_gelu_backward(x, g);
        bind graph = tensor_value_grad(x, tensor_sum(tensor_gelu(x) * g));
        print(direct[0], graph[1][0]);
    "#;
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    let values: Vec<f64> = text
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(values.len(), 2);
    assert_eq!(values[0].to_bits(), values[1].to_bits());
    assert!(values[0] < -1.0e-16);
}
