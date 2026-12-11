use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{math_unary, TensorLimits, TensorMathUnary},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 10_000,
    max_vector_bytes: 10_000,
};

fn swish(input: &[f64]) -> Vec<u64> {
    let tensor = NumericTensor::new(input, &[input.len()]).unwrap();
    math_unary(TensorMathUnary::Swish, &tensor, LIMITS)
        .unwrap()
        .cells()
        .iter()
        .map(|value| value.get().to_bits())
        .collect()
}

#[test]
fn swish_keeps_weighted_subnormals_after_sigmoid_rounds_to_zero() {
    // Independently rounded exact-input references, not rounded sigmoids.
    let result = swish(&[-720.0, -742.0, -746.0, -747.0, -750.0, -751.0]);
    let want = [0x1aef6cac6366, 0x2142, 0x9d, 0x3a, 3, 1];
    for (bits, magnitude) in result.into_iter().zip(want) {
        assert_eq!(bits, (1 << 63) | magnitude);
    }
}

#[test]
fn adjacent_underflow_boundary_preserves_true_negative_zero() {
    // These two adjacent inputs bracket the first rounded nonzero Swish
    // on the monotone negative tail; double-checked using exact-input
    // decimal exponentiation.
    let first_nonzero = f64::from_bits(0xc087_7e0b_87f5_4f94);
    let last_zero = f64::from_bits(first_nonzero.to_bits() + 1);
    assert_eq!(
        swish(&[-f64::MAX, -1_500.0, -800.0, last_zero, first_nonzero]),
        [1 << 63, 1 << 63, 1 << 63, 1 << 63, (1 << 63) | 1]
    );
}

#[test]
fn ordinary_path_matches_existing_bytes_and_shape() {
    let input: [f64; 11] = [
        -708.396_418_532_264_1,
        -708.0,
        -700.0,
        -2.0,
        -0.5,
        -0.0,
        0.0,
        0.5,
        1.0,
        37.0,
        f64::MAX,
    ];
    let expected = input.map(|x| {
        let sigmoid = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let exp = x.exp();
            exp / (1.0 + exp)
        };
        (x * sigmoid).to_bits()
    });
    assert_eq!(swish(&input), expected);
}

#[test]
fn swish_tail_does_not_change_the_per_lane_budget() {
    let run = |x, max_steps| {
        math_unary(
            TensorMathUnary::Swish,
            &NumericTensor::new(&[x], &[1]).unwrap(),
            TensorLimits {
                max_steps,
                ..LIMITS
            },
        )
    };
    for x in [-750.0, 3.0] {
        assert!(run(x, 10).is_ok());
        assert_eq!(run(x, 9).unwrap_err().kind, DiagnosticKind::ExecutionLimit,);
    }
}

#[test]
fn public_scarp_expression_retains_tail_value() {
    let source = r#"
        bind x: tensor<float, 1> = [-750.0];
        print(tensor_swish(x)[0]);
    "#;
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(
        String::from_utf8(output)
            .unwrap()
            .trim()
            .parse::<f64>()
            .unwrap()
            .to_bits(),
        (1 << 63) | 3
    );
}
