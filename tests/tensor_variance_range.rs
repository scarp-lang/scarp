//! Range and representation boundaries for shifted population variance.
use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{variance_axis, variance_axis_backward, TensorLimits},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 10_000_000,
    max_vector_bytes: 1_000_000,
};

fn tensor(cells: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(cells, shape).unwrap()
}

fn output(tensor: &NumericTensor) -> Vec<f64> {
    tensor.cells().iter().map(|cell| cell.get()).collect()
}

fn pow2(exp: i32) -> f64 {
    f64::from_bits(((exp + 1023) as u64) << 52)
}

#[test]
fn adjacent_large_values_are_centered_before_rounding_the_mean() {
    for exp in [20, 52, 90, 300, 499, 550] {
        let low = pow2(exp);
        let high = f64::from_bits(low.to_bits() + 1);
        let ulp = pow2(exp - 52);
        for (cells, gradient) in [
            ([low, high], [-ulp * 0.5, ulp * 0.5]),
            ([high, low], [ulp * 0.5, -ulp * 0.5]),
            ([-low, -high], [ulp * 0.5, -ulp * 0.5]),
        ] {
            let input = tensor(&cells, &[2]);
            let upstream = tensor(&[1.0], &[]);
            assert_eq!(
                output(&variance_axis(&input, 0, false, LIMITS).unwrap()),
                [ulp * ulp * 0.25]
            );
            assert_eq!(
                output(&variance_axis_backward(&input, 0, false, &upstream, LIMITS).unwrap()),
                gradient
            );
        }
    }
}

#[test]
fn backward_retains_subnormal_center_and_opposite_extreme_spread() {
    let tiny = f64::from_bits(1);
    let input = tensor(&[0.0, tiny], &[2]);
    let upstream = tensor(&[pow2(1023)], &[]);
    assert_eq!(
        output(&variance_axis(&input, 0, false, LIMITS).unwrap()),
        [0.0]
    );
    assert_eq!(
        output(&variance_axis_backward(&input, 0, false, &upstream, LIMITS).unwrap()),
        [-pow2(-52), pow2(-52)]
    );

    let maximum = f64::MAX;
    let input = tensor(&[maximum, -maximum, -maximum], &[3]);
    let upstream = tensor(&[0.25], &[]);
    let got = output(&variance_axis_backward(&input, 0, false, &upstream, LIMITS).unwrap());
    for (value, expected) in got.into_iter().zip([2.0 / 9.0, -1.0 / 9.0, -1.0 / 9.0]) {
        assert!((value / maximum - expected).abs() <= f64::EPSILON);
    }
    let zero = tensor(&[0.0], &[]);
    assert_eq!(
        output(&variance_axis_backward(&input, 0, false, &zero, LIMITS).unwrap()),
        [0.0; 3]
    );
    assert_eq!(
        variance_axis(&input, 0, false, LIMITS).unwrap_err().kind,
        DiagnosticKind::NonFiniteNumber
    );
    let large = tensor(&[4.0], &[]);
    assert_eq!(
        variance_axis_backward(&input, 0, false, &large, LIMITS)
            .unwrap_err()
            .kind,
        DiagnosticKind::NonFiniteNumber
    );
}

#[test]
fn forward_can_return_a_subnormal_variance() {
    let x = pow2(-536);
    let input = tensor(&[-x, x], &[2]);
    assert_eq!(
        output(&variance_axis(&input, 0, false, LIMITS).unwrap()),
        [f64::from_bits(4)]
    );
}

#[test]
fn strided_gradients_charge_only_the_final_row_major_payload() {
    let base = pow2(100);
    let ulp = pow2(48);
    let input = tensor(
        &[base, 4.0, base + ulp, 8.0, base + 2.0 * ulp, 12.0],
        &[3, 2],
    );
    let upstream = tensor(&[3.0, -3.0], &[1, 2]);
    let limits = TensorLimits {
        max_vector_bytes: 6 * 8,
        ..LIMITS
    };
    let grad = variance_axis_backward(&input, 0, true, &upstream, limits).unwrap();
    assert_eq!(grad.shape(), [3, 2]);
    assert_eq!(output(&grad), [-2.0 * ulp, 8.0, 0.0, 0.0, 2.0 * ulp, -8.0]);
    assert_eq!(
        variance_axis_backward(
            &input,
            0,
            true,
            &upstream,
            TensorLimits {
                max_vector_bytes: 6 * 8 - 1,
                ..limits
            }
        )
        .unwrap_err()
        .kind,
        DiagnosticKind::VectorBudget
    );
}

#[test]
fn balanced_reverse_keeps_a_tiny_middle_coordinate_in_a_wide_axis() {
    let input = tensor(&[f64::MAX, pow2(-900), -f64::MAX], &[3]);
    let upstream = tensor(&[pow2(700)], &[]);
    // A separate wide-scale case with finite cotangent outputs preserves tiny
    // middle coordinates even if normalized division would round them to 0.
    let limited = tensor(&[pow2(700), pow2(-800), -pow2(700)], &[3]);
    let grad = output(
        &variance_axis_backward(&limited, 0, false, &tensor(&[pow2(100)], &[]), LIMITS).unwrap(),
    );
    assert_eq!(grad[1], pow2(-700) * (4.0 / 9.0));
    assert_eq!(
        variance_axis_backward(&input, 0, false, &upstream, LIMITS)
            .unwrap_err()
            .kind,
        DiagnosticKind::NonFiniteNumber
    );
}
