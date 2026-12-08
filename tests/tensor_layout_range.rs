use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{layout, repeat_axis_backward, TensorLimits},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 32_000_000,
    max_vector_bytes: 2_000_000,
};
const LARGE: f64 = f64::MAX;
const TINY: f64 = 5e-324; // Smallest positive binary64 subnormal.

fn tensor(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn cell(output: NumericTensor) -> f64 {
    assert_eq!(output.cells().len(), 1);
    output.cells()[0].get()
}

fn repeat(values: &[f64]) -> f64 {
    cell(
        repeat_axis_backward(
            &[1],
            0,
            values.len(),
            &tensor(values, &[values.len()]),
            LIMITS,
        )
        .unwrap(),
    )
}

#[test]
fn displaced_batched_traces_preserve_subnormal_residuals() {
    let terms = [LARGE, LARGE, -LARGE, -LARGE, TINY];
    let mut planes = [0.0; 2 * 5 * 6];
    for (row, value) in terms.iter().enumerate() {
        planes[row * 6 + row + 1] = *value;
        planes[30 + row * 6 + row + 1] = -*value;
    }
    let traced = layout::trace(&tensor(&planes, &[2, 5, 6]), 1, LIMITS).unwrap();
    assert_eq!(traced, tensor(&[TINY, -TINY], &[2]));
}

#[test]
fn repeated_axis_gradients_keep_each_strided_cell_independent() {
    let g = tensor(
        &[
            LARGE, -LARGE, LARGE, -LARGE, -LARGE, LARGE, -LARGE, LARGE, TINY, 3.0,
        ],
        &[5, 2],
    );
    let expected = tensor(&[TINY, 3.0], &[1, 2]);
    assert_eq!(
        repeat_axis_backward(&[1, 2], 0, 5, &g, LIMITS).unwrap(),
        expected
    );
    assert_eq!(
        layout::repeat_axis_backward(&[1, 2], 0, 5, &g, LIMITS).unwrap(),
        expected
    );
}

#[test]
fn exact_replay_rounds_halfway_and_sticky_bits_correctly() {
    let halfway = f64::EPSILON / 2.0;
    let next = 1.0 + f64::EPSILON;
    let even = next + f64::EPSILON;
    let common = [LARGE, LARGE, -LARGE, -LARGE];
    for (remaining, expected) in [
        (vec![1.0, halfway], 1.0),
        (vec![next, halfway], even),
        (vec![1.0, halfway, TINY], next),
        (vec![-1.0, -halfway, -TINY], -next),
        (
            vec![f64::MIN_POSITIVE, -TINY],
            f64::from_bits((1 << 52) - 1),
        ),
        (vec![1.0, -1.0], 0.0),
    ] {
        assert_eq!(
            repeat(&[common.as_slice(), &remaining].concat()).to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn exact_replay_is_metered_but_true_overflow_still_fails() {
    let values = tensor(&[LARGE, LARGE, -LARGE, -LARGE, TINY], &[5]);
    // Ordinary repeat tariff is 5+2; replay is 34*(2*5+8).
    let limits = TensorLimits {
        max_steps: 619,
        max_vector_bytes: 8,
    };
    assert_eq!(
        cell(repeat_axis_backward(&[1], 0, 5, &values, limits).unwrap()),
        TINY
    );
    for (limits, kind) in [
        (
            TensorLimits {
                max_steps: 618,
                ..limits
            },
            DiagnosticKind::ExecutionLimit,
        ),
        (
            TensorLimits {
                max_vector_bytes: 7,
                ..limits
            },
            DiagnosticKind::VectorBudget,
        ),
    ] {
        assert_eq!(
            repeat_axis_backward(&[1], 0, 5, &values, limits)
                .unwrap_err()
                .kind,
            kind
        );
    }
    assert_eq!(
        repeat_axis_backward(&[1], 0, 2, &tensor(&[LARGE, LARGE], &[2]), LIMITS)
            .unwrap_err()
            .kind,
        DiagnosticKind::NonFiniteNumber
    );
}

#[test]
fn maximum_repeat_count_cannot_wrap_the_fixed_accumulator() {
    let count = scarp::value::MAX_VECTOR_LENGTH;
    let mut values = vec![LARGE; count];
    values[count / 2..].fill(-LARGE);
    values[count - 1] = -LARGE / 2.0;
    assert_eq!(repeat(&values), LARGE / 2.0);
}

#[test]
fn source_autodiff_uses_real_repeat_adjoint_with_extreme_cotangents() {
    let source = r#"
        bind x: tensor<float,1> = [0.0];
        bind incoming: tensor<float,5> = [1.7976931348623157e308,1.7976931348623157e308,
                                          -1.7976931348623157e308,-1.7976931348623157e308,3.0];
        print(tensor_repeat_axis_backward(x,0,5,incoming));
        print(tensor_value_grad(x,tensor_sum(tensor_repeat_axis(x,0,5)*incoming)));
    "#;
    let mut stdout = Vec::new();
    scarp::run(source, &mut stdout).unwrap();
    let text = String::from_utf8(stdout).unwrap();
    assert_eq!(text.matches("tensor<float, 1> [3.0]").count(), 2, "{text}");
}
