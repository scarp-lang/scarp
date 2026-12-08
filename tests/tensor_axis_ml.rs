use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        cumulative_sum_axis, cumulative_sum_axis_backward, log_softmax_axis,
        log_softmax_axis_backward, logsumexp_axis, logsumexp_axis_backward, mean_axis,
        mean_axis_backward, normalize_axis, normalize_axis_backward, permute_axes,
        permute_axes_backward, reverse_axis, rms_axis, rms_axis_backward, slice_axis,
        slice_axis_backward, softmax_axis, softmax_axis_backward, variance_axis,
        variance_axis_backward, TensorLimits,
    },
    value::{NumericTensor, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 32_000_000,
    max_vector_bytes: 8_000_000,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn values(tensor: &NumericTensor) -> Vec<f64> {
    tensor.cells().iter().map(|cell| cell.get()).collect()
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tolerance * scale,
        "{actual} != {expected}"
    );
}

fn close_tensor(actual: &NumericTensor, expected: &NumericTensor, tolerance: f64) {
    assert_eq!(actual.shape(), expected.shape());
    for (actual, expected) in actual.cells().iter().zip(expected.cells()) {
        close(actual.get(), expected.get(), tolerance);
    }
}

fn dot(left: &NumericTensor, right: &NumericTensor) -> f64 {
    assert_eq!(left.shape(), right.shape());
    left.cells()
        .iter()
        .zip(right.cells())
        .map(|(a, b)| a.get() * b.get())
        .sum()
}

fn product(shape: &[usize]) -> usize {
    if shape.contains(&0) {
        0
    } else {
        shape.iter().product()
    }
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut result = vec![1; shape.len()];
    let mut stride = 1;
    for axis in (0..shape.len()).rev() {
        result[axis] = stride;
        stride *= shape[axis];
    }
    result
}

fn coordinates(flat: usize, shape: &[usize]) -> Vec<usize> {
    let strides = strides(shape);
    shape
        .iter()
        .zip(strides)
        .map(|(&extent, stride)| {
            if extent == 0 {
                0
            } else {
                (flat / stride) % extent
            }
        })
        .collect()
}

fn reduced_shape(shape: &[usize], axis: usize, keep: bool) -> Vec<usize> {
    if keep {
        let mut result = shape.to_vec();
        result[axis] = 1;
        result
    } else {
        let mut result = shape.to_vec();
        result.remove(axis);
        result
    }
}

fn reference_reduce(
    input: &NumericTensor,
    axis: usize,
    keep: bool,
    operation: impl Fn(&[f64]) -> f64,
) -> NumericTensor {
    let target = reduced_shape(input.shape(), axis, keep);
    let count = product(&target);
    let mut output = vec![0.0; count];
    for (flat, result) in output.iter_mut().enumerate() {
        let reduced = coordinates(flat, &target);
        let mut group = Vec::with_capacity(input.shape()[axis]);
        for selected in 0..input.shape()[axis] {
            let mut source = Vec::with_capacity(input.rank());
            let mut cursor = 0;
            for source_axis in 0..input.rank() {
                if source_axis == axis {
                    source.push(selected);
                    if keep {
                        cursor += 1;
                    }
                } else {
                    source.push(reduced[cursor]);
                    cursor += 1;
                }
            }
            group.push(input.get(&source).unwrap().get());
        }
        *result = operation(&group);
    }
    t(&output, &target)
}

fn reference_mean(group: &[f64]) -> f64 {
    group.iter().sum::<f64>() / group.len() as f64
}

fn reference_variance(group: &[f64]) -> f64 {
    let mean = reference_mean(group);
    group
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / group.len() as f64
}

fn reference_rms(group: &[f64]) -> f64 {
    (group.iter().map(|value| value * value).sum::<f64>() / group.len() as f64).sqrt()
}

fn reference_lse(group: &[f64]) -> f64 {
    let maximum = group.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    maximum
        + group
            .iter()
            .map(|value| (value - maximum).exp())
            .sum::<f64>()
            .ln()
}

#[test]
fn axis_reductions_match_reference_on_each_axis() {
    let input = t(
        &(1..=24)
            .map(|value| value as f64 - 12.5)
            .collect::<Vec<_>>(),
        &[2, 3, 4],
    );
    for axis in 0..3 {
        for keep in [false, true] {
            close_tensor(
                &mean_axis(&input, axis, keep, LIMITS).unwrap(),
                &reference_reduce(&input, axis, keep, reference_mean),
                1e-12,
            );
            close_tensor(
                &variance_axis(&input, axis, keep, LIMITS).unwrap(),
                &reference_reduce(&input, axis, keep, reference_variance),
                1e-12,
            );
            close_tensor(
                &rms_axis(&input, axis, keep, LIMITS).unwrap(),
                &reference_reduce(&input, axis, keep, reference_rms),
                1e-12,
            );
            close_tensor(
                &logsumexp_axis(&input, axis, keep, LIMITS).unwrap(),
                &reference_reduce(&input, axis, keep, reference_lse),
                1e-12,
            );
        }
    }
}

#[test]
fn reductions_keep_or_drop_exact_axis_shape() {
    let input = t(&[1.0; 24], &[2, 3, 4]);
    assert_eq!(
        mean_axis(&input, 0, false, LIMITS).unwrap().shape(),
        &[3, 4]
    );
    assert_eq!(
        mean_axis(&input, 1, false, LIMITS).unwrap().shape(),
        &[2, 4]
    );
    assert_eq!(
        mean_axis(&input, 2, false, LIMITS).unwrap().shape(),
        &[2, 3]
    );
    assert_eq!(
        mean_axis(&input, 0, true, LIMITS).unwrap().shape(),
        &[1, 3, 4]
    );
    assert_eq!(
        mean_axis(&input, 1, true, LIMITS).unwrap().shape(),
        &[2, 1, 4]
    );
    assert_eq!(
        mean_axis(&input, 2, true, LIMITS).unwrap().shape(),
        &[2, 3, 1]
    );
}

#[test]
fn scalar_has_no_valid_reduction_axis() {
    let scalar = t(&[1.0], &[]);
    for operation in [
        mean_axis(&scalar, 0, false, LIMITS),
        variance_axis(&scalar, 0, false, LIMITS),
        rms_axis(&scalar, 0, false, LIMITS),
        logsumexp_axis(&scalar, 0, false, LIMITS),
    ] {
        assert_eq!(operation.unwrap_err().kind, Kind::VectorLength);
    }
}

#[test]
fn statistical_reductions_reject_empty_selected_axes() {
    for axis in 0..3 {
        let mut shape = [2, 3, 4];
        shape[axis] = 0;
        let input = t(&[], &shape);
        for result in [
            mean_axis(&input, axis, false, LIMITS),
            variance_axis(&input, axis, false, LIMITS),
            rms_axis(&input, axis, false, LIMITS),
            logsumexp_axis(&input, axis, false, LIMITS),
        ] {
            assert_eq!(result.unwrap_err().kind, Kind::NumericDomain);
        }
    }
}

#[test]
fn empty_nonselected_axes_produce_empty_reductions() {
    let input = t(&[], &[0, 3, 4]);
    assert_eq!(
        mean_axis(&input, 1, false, LIMITS).unwrap(),
        t(&[], &[0, 4])
    );
    assert_eq!(
        variance_axis(&input, 2, true, LIMITS).unwrap(),
        t(&[], &[0, 3, 1])
    );
    assert_eq!(rms_axis(&input, 1, false, LIMITS).unwrap(), t(&[], &[0, 4]));
    assert_eq!(
        logsumexp_axis(&input, 2, false, LIMITS).unwrap(),
        t(&[], &[0, 3])
    );
}

#[test]
fn mean_retains_cancellation_residuals() {
    let input = t(&[1e16, 1.0, -1e16], &[3]);
    assert_eq!(
        mean_axis(&input, 0, false, LIMITS).unwrap(),
        t(&[1.0 / 3.0], &[])
    );
}

#[test]
fn mean_handles_large_finite_values_when_the_mean_is_finite() {
    let input = t(&[f64::MAX, f64::MAX], &[2]);
    let result = mean_axis(&input, 0, false, LIMITS).unwrap();
    assert_eq!(result.cells()[0].get(), f64::MAX);
}

#[test]
fn variance_is_translation_invariant_for_ordinary_values() {
    let a = t(&[-3.0, 1.0, 4.0, 9.0], &[4]);
    let b = t(&[97.0, 101.0, 104.0, 109.0], &[4]);
    close(
        variance_axis(&a, 0, false, LIMITS).unwrap().cells()[0].get(),
        variance_axis(&b, 0, false, LIMITS).unwrap().cells()[0].get(),
        1e-12,
    );
}

#[test]
fn rms_scales_before_squaring_extreme_inputs() {
    let input = t(&[f64::MAX, f64::MAX], &[2]);
    let result = rms_axis(&input, 0, false, LIMITS).unwrap();
    assert_eq!(result.cells()[0].get(), f64::MAX);
}

#[test]
fn logsumexp_is_stable_for_extreme_logits() {
    let input = t(&[1000.0, 1000.0], &[2]);
    let result = logsumexp_axis(&input, 0, false, LIMITS).unwrap();
    close(result.cells()[0].get(), 1000.0 + 2.0f64.ln(), 1e-12);

    let input = t(&[-1000.0, 1000.0], &[2]);
    let result = logsumexp_axis(&input, 0, false, LIMITS).unwrap();
    assert_eq!(result.cells()[0].get(), 1000.0);
}

fn centered_gradient(point: &[f64], objective: impl Fn(&[f64]) -> f64, step: f64) -> Vec<f64> {
    (0..point.len())
        .map(|index| {
            let mut plus = point.to_vec();
            let mut minus = point.to_vec();
            plus[index] += step;
            minus[index] -= step;
            (objective(&plus) - objective(&minus)) / (2.0 * step)
        })
        .collect()
}

#[test]
fn mean_backward_matches_finite_differences() {
    let point = [0.25, -0.75, 1.5, 2.25, -1.0, 0.5];
    let shape = [2, 3];
    for axis in 0..2 {
        let forward = mean_axis(&t(&point, &shape), axis, false, LIMITS).unwrap();
        let upstream = t(
            &(0..forward.len())
                .map(|i| i as f64 + 1.0)
                .collect::<Vec<_>>(),
            forward.shape(),
        );
        let actual = mean_axis_backward(&shape, axis, false, &upstream, LIMITS).unwrap();
        let expected = centered_gradient(
            &point,
            |candidate| {
                let result = mean_axis(&t(candidate, &shape), axis, false, LIMITS).unwrap();
                dot(&result, &upstream)
            },
            1e-6,
        );
        for (actual, expected) in actual.cells().iter().zip(expected) {
            close(actual.get(), expected, 2e-9);
        }
    }
}

#[test]
fn variance_backward_matches_finite_differences() {
    let point = [0.25, -0.75, 1.5, 2.25, -1.0, 0.5];
    let shape = [2, 3];
    for axis in 0..2 {
        let forward = variance_axis(&t(&point, &shape), axis, false, LIMITS).unwrap();
        let upstream = t(
            &(0..forward.len())
                .map(|i| 0.5 + i as f64)
                .collect::<Vec<_>>(),
            forward.shape(),
        );
        let actual =
            variance_axis_backward(&t(&point, &shape), axis, false, &upstream, LIMITS).unwrap();
        let expected = centered_gradient(
            &point,
            |candidate| {
                let result = variance_axis(&t(candidate, &shape), axis, false, LIMITS).unwrap();
                dot(&result, &upstream)
            },
            1e-6,
        );
        for (actual, expected) in actual.cells().iter().zip(expected) {
            close(actual.get(), expected, 2e-7);
        }
    }
}

#[test]
fn variance_gradient_sums_to_zero_within_each_reduced_group() {
    let input = t(&[1.0, 2.0, 4.0, 10.0, 12.0, 18.0], &[2, 3]);
    let upstream = t(&[1.0, 2.0], &[2]);
    let gradient = variance_axis_backward(&input, 1, false, &upstream, LIMITS).unwrap();
    for row in 0..2 {
        let sum: f64 = gradient.cells()[row * 3..row * 3 + 3]
            .iter()
            .map(|cell| cell.get())
            .sum();
        close(sum, 0.0, 1e-12);
    }
}

#[test]
fn rms_backward_matches_finite_differences_away_from_zero() {
    let point = [0.25, -0.75, 1.5, 2.25, -1.0, 0.5];
    let shape = [2, 3];
    for axis in 0..2 {
        let forward = rms_axis(&t(&point, &shape), axis, false, LIMITS).unwrap();
        let upstream = t(
            &(0..forward.len())
                .map(|i| 1.5 - i as f64 * 0.25)
                .collect::<Vec<_>>(),
            forward.shape(),
        );
        let actual = rms_axis_backward(&t(&point, &shape), axis, false, &upstream, LIMITS).unwrap();
        let expected = centered_gradient(
            &point,
            |candidate| {
                let result = rms_axis(&t(candidate, &shape), axis, false, LIMITS).unwrap();
                dot(&result, &upstream)
            },
            1e-6,
        );
        for (actual, expected) in actual.cells().iter().zip(expected) {
            close(actual.get(), expected, 2e-8);
        }
    }
}

#[test]
fn rms_zero_group_uses_zero_subgradient() {
    let input = t(&[0.0, -0.0, 0.0], &[3]);
    let upstream = t(&[f64::MAX], &[]);
    assert_eq!(
        rms_axis_backward(&input, 0, false, &upstream, LIMITS).unwrap(),
        t(&[0.0, 0.0, 0.0], &[3])
    );
}

#[test]
fn logsumexp_backward_matches_finite_differences() {
    let point = [0.25, -0.75, 1.5, 2.25, -1.0, 0.5];
    let shape = [2, 3];
    for axis in 0..2 {
        let forward = logsumexp_axis(&t(&point, &shape), axis, false, LIMITS).unwrap();
        let upstream = t(
            &(0..forward.len())
                .map(|i| 1.0 + i as f64)
                .collect::<Vec<_>>(),
            forward.shape(),
        );
        let actual =
            logsumexp_axis_backward(&t(&point, &shape), axis, false, &upstream, LIMITS).unwrap();
        let expected = centered_gradient(
            &point,
            |candidate| {
                let result = logsumexp_axis(&t(candidate, &shape), axis, false, LIMITS).unwrap();
                dot(&result, &upstream)
            },
            1e-6,
        );
        for (actual, expected) in actual.cells().iter().zip(expected) {
            close(actual.get(), expected, 2e-8);
        }
    }
}

#[test]
fn logsumexp_backward_weights_exponential_tails_before_underflow() {
    let x = t(&[0.0, -800.0, -1400.0, -1600.0], &[4]);
    let upstream = 2.0_f64.powi(1000);
    let limits = TensorLimits {
        max_steps: 64,
        max_vector_bytes: 32,
    };
    for sign in [-1.0, 1.0] {
        let g = t(&[sign * upstream], &[]);
        let grad = values(&logsumexp_axis_backward(&x, 0, false, &g, limits).unwrap());
        assert_eq!(grad[0], sign * upstream);
        // Decimal reference: 2^1000 * exp(-x), rounded to binary64.
        // The denominator differs from one by less than 10^-347.
        assert_eq!(grad[1].signum(), sign);
        assert_eq!(grad[2].signum(), sign);
        assert!(grad[1].abs().to_bits().abs_diff(0x364c_b83c_5252_2378) <= 7);
        assert!(grad[2].abs().to_bits().abs_diff(0x0032_b9c3_3b18_b060) <= 7);
        assert_eq!(grad[3], 0.0);
        assert_eq!(
            logsumexp_axis_backward(
                &x,
                0,
                false,
                &g,
                TensorLimits {
                    max_steps: 63,
                    ..limits
                }
            )
            .unwrap_err()
            .kind,
            Kind::ExecutionLimit
        );
        assert_eq!(
            logsumexp_axis_backward(
                &x,
                0,
                false,
                &g,
                TensorLimits {
                    max_vector_bytes: 31,
                    ..limits
                }
            )
            .unwrap_err()
            .kind,
            Kind::VectorBudget
        );
    }
}

#[test]
fn backward_reductions_require_exact_upstream_shape() {
    let input = t(&[1.0; 6], &[2, 3]);
    let wrong = t(&[1.0, 1.0], &[2, 1]);
    assert_eq!(
        mean_axis_backward(&[2, 3], 1, false, &wrong, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    for result in [
        variance_axis_backward(&input, 1, false, &wrong, LIMITS),
        rms_axis_backward(&input, 1, false, &wrong, LIMITS),
        logsumexp_axis_backward(&input, 1, false, &wrong, LIMITS),
    ] {
        assert_eq!(result.unwrap_err().kind, Kind::VectorLength);
    }
}

fn group_sums(input: &NumericTensor, axis: usize) -> Vec<f64> {
    let shape = input.shape();
    let outer: usize = shape[..axis].iter().product();
    let extent = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let mut result = vec![0.0; outer * inner];
    for outer_index in 0..outer {
        for inner_index in 0..inner {
            let group = outer_index * inner + inner_index;
            for selected in 0..extent {
                let index = (outer_index * extent + selected) * inner + inner_index;
                result[group] += input.cells()[index].get();
            }
        }
    }
    result
}

#[test]
fn softmax_groups_sum_to_one_on_all_axes() {
    let input = t(
        &(0..24).map(|i| (i as f64 - 11.0) / 3.0).collect::<Vec<_>>(),
        &[2, 3, 4],
    );
    for axis in 0..3 {
        let result = softmax_axis(&input, axis, LIMITS).unwrap();
        assert_eq!(result.shape(), input.shape());
        for sum in group_sums(&result, axis) {
            close(sum, 1.0, 2e-12);
        }
    }
}

#[test]
fn softmax_is_stable_for_huge_equal_logits() {
    let input = t(&[f64::MAX, f64::MAX], &[2]);
    assert_eq!(
        softmax_axis(&input, 0, LIMITS).unwrap(),
        t(&[0.5, 0.5], &[2])
    );
}

#[test]
fn softmax_saturates_without_nonfinite_intermediate() {
    let input = t(&[-f64::MAX, f64::MAX], &[2]);
    assert_eq!(
        softmax_axis(&input, 0, LIMITS).unwrap(),
        t(&[0.0, 1.0], &[2])
    );
}

#[test]
fn softmax_backward_matches_finite_differences() {
    let point = [0.25, -0.75, 1.5, 2.25, -1.0, 0.5];
    let shape = [2, 3];
    let upstream = t(&[1.0, -2.0, 0.5, -0.25, 2.0, 1.5], &shape);
    for axis in 0..2 {
        let actual = softmax_axis_backward(&t(&point, &shape), axis, &upstream, LIMITS).unwrap();
        let expected = centered_gradient(
            &point,
            |candidate| {
                dot(
                    &softmax_axis(&t(candidate, &shape), axis, LIMITS).unwrap(),
                    &upstream,
                )
            },
            1e-6,
        );
        for (actual, expected) in actual.cells().iter().zip(expected) {
            close(actual.get(), expected, 3e-8);
        }
    }
}

#[test]
fn softmax_backward_annihilates_constant_upstream() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let upstream = t(&[f64::MAX; 4], &[2, 2]);
    let gradient = softmax_axis_backward(&input, 1, &upstream, LIMITS).unwrap();
    for value in gradient.cells() {
        close(value.get() / f64::MAX, 0.0, 1e-15);
    }
}

#[test]
fn axis_log_softmax_stays_in_shifted_coordinates_at_huge_offsets() {
    let huge = t(
        &[1e200, f64::MAX, 1e200, f64::MAX, 1e200, f64::MAX],
        &[3, 2],
    );
    for v in values(&log_softmax_axis(&huge, 0, LIMITS).unwrap()) {
        close(v, -3.0_f64.ln(), 2e-15);
    }
    // Both axes must preserve normalization where adding the log partition
    // to the maximum rounds it away, including at the finite endpoint.
    let rows = t(&[1e200; 6], &[2, 3]);
    for v in values(&log_softmax_axis(&rows, 1, LIMITS).unwrap()) {
        close(v, -3.0_f64.ln(), 2e-15);
    }
}

#[test]
fn axis_softmax_backward_preserves_dominant_residual_on_strided_groups() {
    let x = t(&[0.0, 1.0e200, -40.0, 1.0e200, -75.0, 1.0e200], &[3, 2]);
    let g = t(&[1.0, f64::MAX, -1.0, f64::MAX, 2.0, f64::MAX], &[3, 2]);
    let limits = TensorLimits {
        max_steps: 192,
        max_vector_bytes: 96,
    };
    let grad = values(&softmax_axis_backward(&x, 0, &g, limits).unwrap());
    assert_eq!(grad[0], -grad[2] - grad[4]);
    assert!(grad[0] > 0.0);
    assert!((grad[0] / 8.496708510583176e-18_f64 - 1.0).abs() < 6e-16);
    assert_eq!([grad[1], grad[3], grad[5]], [0.0; 3]);
    assert_eq!(
        softmax_axis_backward(
            &x,
            0,
            &g,
            TensorLimits {
                max_steps: 191,
                ..limits
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        softmax_axis_backward(
            &x,
            0,
            &g,
            TensorLimits {
                max_vector_bytes: 95,
                ..limits
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn axis_softmax_backward_weights_before_unrepresentable_subtraction() {
    let x = t(&[0.0; 3], &[1, 3]);
    let g = t(&[f64::MAX, f64::MAX, -f64::MAX], &[1, 3]);
    let grad = values(&softmax_axis_backward(&x, 1, &g, LIMITS).unwrap());
    close(grad[0] / f64::MAX, 2.0 / 9.0, 5e-16);
    close(grad[1] / f64::MAX, 2.0 / 9.0, 5e-16);
    close(grad[2] / f64::MAX, -4.0 / 9.0, 5e-16);
}

#[test]
fn axis_log_softmax_backward_scales_overflowing_gradient_sums() {
    let x = t(&[0.0, -3.0_f64.ln()], &[1, 2]);
    let upstream = t(&[f64::MAX, f64::MAX], &[1, 2]);
    let limits = TensorLimits {
        max_steps: 76,
        max_vector_bytes: 32,
    };
    let output = values(&log_softmax_axis_backward(&x, 1, &upstream, limits).unwrap());
    close(output[0] / f64::MAX, -0.5, 1e-15);
    close(output[1] / f64::MAX, 0.5, 1e-15);
    assert_eq!(
        log_softmax_axis_backward(
            &x,
            1,
            &upstream,
            TensorLimits {
                max_steps: 75,
                ..limits
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        log_softmax_axis_backward(
            &x,
            1,
            &upstream,
            TensorLimits {
                max_vector_bytes: 31,
                ..limits
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn axis_log_softmax_backward_does_not_amplify_uniform_roundoff() {
    let x = t(&[1e200; 3], &[3]);
    let g = t(&[f64::MAX; 3], &[3]);
    assert_eq!(
        log_softmax_axis_backward(&x, 0, &g, LIMITS).unwrap(),
        t(&[0.0; 3], &[3])
    );
    let cancelled = t(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX], &[2, 2]);
    let equal_logits = t(&[0.0; 4], &[2, 2]);
    // On axis zero, the exact sum cancels without needing a retry.
    assert_eq!(
        log_softmax_axis_backward(&equal_logits, 0, &cancelled, LIMITS).unwrap(),
        cancelled
    );
    let cancelled = t(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX], &[4]);
    // In contiguous order, the partial sum overflows before cancellation.
    assert_eq!(
        log_softmax_axis_backward(&t(&[0.0; 4], &[4]), 0, &cancelled, LIMITS).unwrap(),
        cancelled
    );
}

#[test]
fn log_softmax_exponentiates_to_normalized_probabilities() {
    let input = t(&[-3.0, 2.0, 5.0, 1.0, -4.0, 7.0], &[2, 3]);
    for axis in 0..2 {
        let logs = log_softmax_axis(&input, axis, LIMITS).unwrap();
        let probabilities = t(
            &values(&logs).into_iter().map(f64::exp).collect::<Vec<_>>(),
            input.shape(),
        );
        for sum in group_sums(&probabilities, axis) {
            close(sum, 1.0, 2e-12);
        }
    }
}

#[test]
fn log_softmax_backward_matches_finite_differences() {
    let point = [0.25, -0.75, 1.5, 2.25, -1.0, 0.5];
    let shape = [2, 3];
    let upstream = t(&[1.0, -2.0, 0.5, -0.25, 2.0, 1.5], &shape);
    for axis in 0..2 {
        let actual =
            log_softmax_axis_backward(&t(&point, &shape), axis, &upstream, LIMITS).unwrap();
        let expected = centered_gradient(
            &point,
            |candidate| {
                dot(
                    &log_softmax_axis(&t(candidate, &shape), axis, LIMITS).unwrap(),
                    &upstream,
                )
            },
            1e-6,
        );
        for (actual, expected) in actual.cells().iter().zip(expected) {
            close(actual.get(), expected, 4e-8);
        }
    }
}

#[test]
fn normalization_produces_unit_l2_groups() {
    let input = t(&[3.0, 4.0, 5.0, 12.0, 8.0, 15.0], &[2, 3]);
    for axis in 0..2 {
        let result = normalize_axis(&input, axis, LIMITS).unwrap();
        let squared = t(
            &values(&result)
                .into_iter()
                .map(|value| value * value)
                .collect::<Vec<_>>(),
            result.shape(),
        );
        for sum in group_sums(&squared, axis) {
            close(sum, 1.0, 2e-12);
        }
    }
}

#[test]
fn normalization_handles_extreme_finite_values() {
    let input = t(&[f64::MAX, f64::MAX], &[2]);
    let result = normalize_axis(&input, 0, LIMITS).unwrap();
    let expected = 1.0 / 2.0f64.sqrt();
    close(result.cells()[0].get(), expected, 2e-15);
    close(result.cells()[1].get(), expected, 2e-15);
}

#[test]
fn normalization_rejects_zero_norm_groups() {
    let input = t(&[0.0, 0.0, 1.0, 0.0], &[2, 2]);
    assert_eq!(
        normalize_axis(&input, 1, LIMITS).unwrap_err().kind,
        Kind::NumericDomain
    );
}

#[test]
fn normalize_backward_matches_finite_differences() {
    let point = [0.25, -0.75, 1.5, 2.25, -1.0, 0.5];
    let shape = [2, 3];
    let upstream = t(&[1.0, -2.0, 0.5, -0.25, 2.0, 1.5], &shape);
    for axis in 0..2 {
        let actual = normalize_axis_backward(&t(&point, &shape), axis, &upstream, LIMITS).unwrap();
        let expected = centered_gradient(
            &point,
            |candidate| {
                dot(
                    &normalize_axis(&t(candidate, &shape), axis, LIMITS).unwrap(),
                    &upstream,
                )
            },
            1e-6,
        );
        for (actual, expected) in actual.cells().iter().zip(expected) {
            close(actual.get(), expected, 5e-8);
        }
    }
}

#[test]
fn normalized_gradient_is_tangent_to_unit_sphere() {
    let input = t(&[3.0, 4.0, 5.0, 12.0], &[2, 2]);
    let upstream = t(&[2.0, -1.0, 4.0, 3.0], &[2, 2]);
    let normalized = normalize_axis(&input, 1, LIMITS).unwrap();
    let gradient = normalize_axis_backward(&input, 1, &upstream, LIMITS).unwrap();
    for row in 0..2 {
        let start = row * 2;
        let tangent = normalized.cells()[start].get() * gradient.cells()[start].get()
            + normalized.cells()[start + 1].get() * gradient.cells()[start + 1].get();
        close(tangent, 0.0, 2e-12);
    }
}

#[test]
fn shape_preserving_axis_ops_reject_empty_selected_axis_where_required() {
    let input = t(&[], &[2, 0, 3]);
    for result in [
        softmax_axis(&input, 1, LIMITS),
        log_softmax_axis(&input, 1, LIMITS),
        normalize_axis(&input, 1, LIMITS),
    ] {
        assert_eq!(result.unwrap_err().kind, Kind::NumericDomain);
    }
    assert_eq!(reverse_axis(&input, 1, LIMITS).unwrap(), input);
    assert_eq!(cumulative_sum_axis(&input, 1, LIMITS).unwrap(), input);
}

#[test]
fn reverse_axis_is_involution_on_every_axis() {
    let input = t(&(0..24).map(|i| i as f64).collect::<Vec<_>>(), &[2, 3, 4]);
    for axis in 0..3 {
        let reversed = reverse_axis(&input, axis, LIMITS).unwrap();
        assert_eq!(
            reverse_axis(&reversed, axis, LIMITS).unwrap(),
            input,
            "axis {axis}"
        );
    }
}

#[test]
fn reverse_axis_has_expected_row_major_layout() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    assert_eq!(
        reverse_axis(&input, 0, LIMITS).unwrap(),
        t(&[4.0, 5.0, 6.0, 1.0, 2.0, 3.0], &[2, 3])
    );
    assert_eq!(
        reverse_axis(&input, 1, LIMITS).unwrap(),
        t(&[3.0, 2.0, 1.0, 6.0, 5.0, 4.0], &[2, 3])
    );
}

#[test]
fn slice_axis_matches_reference_layout() {
    let input = t(&(0..24).map(|i| i as f64).collect::<Vec<_>>(), &[2, 3, 4]);
    assert_eq!(
        slice_axis(&input, 0, 1, 2, LIMITS).unwrap(),
        t(&(12..24).map(|i| i as f64).collect::<Vec<_>>(), &[1, 3, 4])
    );
    assert_eq!(
        slice_axis(&input, 1, 1, 3, LIMITS).unwrap(),
        t(
            &[
                4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0,
                23.0
            ],
            &[2, 2, 4],
        )
    );
    assert_eq!(
        slice_axis(&input, 2, 1, 3, LIMITS).unwrap(),
        t(
            &[1.0, 2.0, 5.0, 6.0, 9.0, 10.0, 13.0, 14.0, 17.0, 18.0, 21.0, 22.0],
            &[2, 3, 2]
        )
    );
}

#[test]
fn slice_axis_supports_empty_half_open_range() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert_eq!(
        slice_axis(&input, 1, 1, 1, LIMITS).unwrap(),
        t(&[], &[2, 0])
    );
}

#[test]
fn slice_axis_rejects_invalid_bounds() {
    let input = t(&[1.0; 6], &[2, 3]);
    for (axis, start, end) in [(2, 0, 1), (1, 3, 2), (1, 0, 4)] {
        assert_eq!(
            slice_axis(&input, axis, start, end, LIMITS)
                .unwrap_err()
                .kind,
            Kind::VectorLength
        );
    }
}

#[test]
fn slice_backward_scatter_has_zeros_outside_selected_range() {
    let upstream = t(&[10.0, 20.0, 30.0, 40.0], &[2, 2]);
    assert_eq!(
        slice_axis_backward(&[2, 4], 1, 1, 3, &upstream, LIMITS).unwrap(),
        t(&[0.0, 10.0, 20.0, 0.0, 0.0, 30.0, 40.0, 0.0], &[2, 4])
    );
}

#[test]
fn slice_forward_backward_satisfy_adjoint_identity() {
    let input = t(
        &(0..24).map(|i| i as f64 - 8.0).collect::<Vec<_>>(),
        &[2, 3, 4],
    );
    for axis in 0..3 {
        let extent = input.shape()[axis];
        for start in 0..=extent {
            for end in start..=extent {
                let forward = slice_axis(&input, axis, start, end, LIMITS).unwrap();
                let upstream = t(
                    &(0..forward.len())
                        .map(|i| (i % 7) as f64 - 3.0)
                        .collect::<Vec<_>>(),
                    forward.shape(),
                );
                let backward =
                    slice_axis_backward(input.shape(), axis, start, end, &upstream, LIMITS)
                        .unwrap();
                close(dot(&forward, &upstream), dot(&input, &backward), 1e-12);
            }
        }
    }
}

#[test]
fn permutations_have_expected_shapes_and_cells() {
    let input = t(&(0..24).map(|i| i as f64).collect::<Vec<_>>(), &[2, 3, 4]);
    let result = permute_axes(&input, &[1, 2, 0], LIMITS).unwrap();
    assert_eq!(result.shape(), &[3, 4, 2]);
    for flat in 0..result.len() {
        let out = coordinates(flat, result.shape());
        let source = [out[2], out[0], out[1]];
        assert_eq!(result.cells()[flat], input.get(&source).unwrap());
    }
}

#[test]
fn identity_permutation_shares_storage() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let result = permute_axes(
        &input,
        &[0, 1],
        TensorLimits {
            max_steps: 20,
            max_vector_bytes: 0,
        },
    )
    .unwrap();
    assert!(std::ptr::eq(
        input.cells().as_ptr(),
        result.cells().as_ptr()
    ));
}

#[test]
fn permutation_rejects_missing_duplicate_and_out_of_range_axes() {
    let input = t(&[1.0; 24], &[2, 3, 4]);
    for axes in [&[0, 1][..], &[0, 1, 1], &[0, 1, 3], &[0, 1, 2, 3]] {
        assert_eq!(
            permute_axes(&input, axes, LIMITS).unwrap_err().kind,
            Kind::VectorLength
        );
    }
}

#[test]
fn permutation_backward_is_inverse_and_satisfies_adjoint_identity() {
    let input = t(
        &(0..24).map(|i| i as f64 - 4.0).collect::<Vec<_>>(),
        &[2, 3, 4],
    );
    for axes in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let forward = permute_axes(&input, &axes, LIMITS).unwrap();
        let upstream = t(
            &(0..forward.len())
                .map(|i| (i % 9) as f64 - 4.0)
                .collect::<Vec<_>>(),
            forward.shape(),
        );
        let backward = permute_axes_backward(input.shape(), &axes, &upstream, LIMITS).unwrap();
        close(dot(&forward, &upstream), dot(&input, &backward), 1e-12);
    }
}

#[test]
fn cumulative_sum_matches_simple_reference_on_each_axis() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    assert_eq!(
        cumulative_sum_axis(&input, 0, LIMITS).unwrap(),
        t(&[1.0, 2.0, 3.0, 5.0, 7.0, 9.0], &[2, 3])
    );
    assert_eq!(
        cumulative_sum_axis(&input, 1, LIMITS).unwrap(),
        t(&[1.0, 3.0, 6.0, 4.0, 9.0, 15.0], &[2, 3])
    );
}

#[test]
fn cumulative_sum_preserves_small_cancellation_terms() {
    let input = t(&[1e16, 1.0, -1e16], &[3]);
    let result = cumulative_sum_axis(&input, 0, LIMITS).unwrap();
    assert_eq!(result.cells()[2].get(), 1.0);
}

#[test]
fn cumulative_sum_backward_is_suffix_sum() {
    let upstream = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    assert_eq!(
        cumulative_sum_axis_backward(&[2, 3], 1, &upstream, LIMITS).unwrap(),
        t(&[6.0, 5.0, 3.0, 15.0, 11.0, 6.0], &[2, 3])
    );
}

#[test]
fn cumulative_sum_forward_backward_satisfy_adjoint_identity() {
    for shape in [[2, 3, 4], [1, 4, 2], [3, 1, 2]] {
        let input = t(
            &(0..product(&shape))
                .map(|i| (i % 11) as f64 - 5.0)
                .collect::<Vec<_>>(),
            &shape,
        );
        let upstream = t(
            &(0..product(&shape))
                .map(|i| (i % 7) as f64 - 3.0)
                .collect::<Vec<_>>(),
            &shape,
        );
        for axis in 0..3 {
            let forward = cumulative_sum_axis(&input, axis, LIMITS).unwrap();
            let backward = cumulative_sum_axis_backward(&shape, axis, &upstream, LIMITS).unwrap();
            close(dot(&forward, &upstream), dot(&input, &backward), 1e-12);
        }
    }
}

#[test]
fn structural_backward_ops_validate_exact_upstream_shapes() {
    let wrong = t(&[1.0; 6], &[3, 2]);
    assert_eq!(
        slice_axis_backward(&[2, 3], 1, 0, 2, &wrong, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        permute_axes_backward(&[2, 3], &[1, 0], &t(&[1.0; 6], &[2, 3]), LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        cumulative_sum_axis_backward(&[2, 3], 1, &wrong, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn invalid_axis_is_rejected_before_work_for_every_kernel_family() {
    let input = t(&[1.0; 6], &[2, 3]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    for result in [
        mean_axis(&input, 2, false, zero),
        variance_axis(&input, 2, false, zero),
        rms_axis(&input, 2, false, zero),
        logsumexp_axis(&input, 2, false, zero),
        softmax_axis(&input, 2, zero),
        log_softmax_axis(&input, 2, zero),
        normalize_axis(&input, 2, zero),
        reverse_axis(&input, 2, zero),
        cumulative_sum_axis(&input, 2, zero),
    ] {
        assert_eq!(result.unwrap_err().kind, Kind::VectorLength);
    }
}

#[test]
fn payload_limits_apply_to_new_materializations() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let tiny = TensorLimits {
        max_steps: u64::MAX,
        max_vector_bytes: 1,
    };
    for result in [
        mean_axis(&input, 1, false, tiny),
        variance_axis(&input, 1, false, tiny),
        rms_axis(&input, 1, false, tiny),
        logsumexp_axis(&input, 1, false, tiny),
        softmax_axis(&input, 1, tiny),
        log_softmax_axis(&input, 1, tiny),
        normalize_axis(&input, 1, tiny),
        reverse_axis(&input, 1, tiny),
        slice_axis(&input, 1, 0, 1, tiny),
        permute_axes(&input, &[1, 0], tiny),
        cumulative_sum_axis(&input, 1, tiny),
    ] {
        assert_eq!(result.unwrap_err().kind, Kind::VectorBudget);
    }
}

#[test]
fn work_limits_apply_before_materialization() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: usize::MAX,
    };
    for result in [
        mean_axis(&input, 1, false, zero),
        variance_axis(&input, 1, false, zero),
        rms_axis(&input, 1, false, zero),
        logsumexp_axis(&input, 1, false, zero),
        softmax_axis(&input, 1, zero),
        log_softmax_axis(&input, 1, zero),
        normalize_axis(&input, 1, zero),
        reverse_axis(&input, 1, zero),
        slice_axis(&input, 1, 0, 1, zero),
        cumulative_sum_axis(&input, 1, zero),
    ] {
        assert_eq!(result.unwrap_err().kind, Kind::ExecutionLimit);
    }
}

#[test]
fn maximum_rank_structural_ops_remain_bounded() {
    let mut shape = [1; MAX_TENSOR_RANK];
    shape[3] = 2;
    let input = t(&[1.0, 2.0], &shape);
    let reversed = reverse_axis(&input, 3, LIMITS).unwrap();
    assert_eq!(values(&reversed), vec![2.0, 1.0]);
    let cumulative = cumulative_sum_axis(&input, 3, LIMITS).unwrap();
    assert_eq!(values(&cumulative), vec![1.0, 3.0]);
    let mut axes: Vec<usize> = (0..MAX_TENSOR_RANK).collect();
    axes.swap(0, 7);
    let permuted = permute_axes(&input, &axes, LIMITS).unwrap();
    assert_eq!(permuted.rank(), MAX_TENSOR_RANK);
    assert_eq!(permuted.len(), 2);
}

#[test]
fn maximum_cell_count_structural_ops_do_not_allocate_hidden_expansions() {
    let input = t(&vec![1.0; MAX_VECTOR_LENGTH], &[256, 256]);
    assert_eq!(
        reverse_axis(&input, 1, LIMITS).unwrap().len(),
        MAX_VECTOR_LENGTH
    );
    assert_eq!(
        slice_axis(&input, 1, 0, 128, LIMITS).unwrap().len(),
        256 * 128
    );
    assert_eq!(
        permute_axes(&input, &[1, 0], LIMITS).unwrap().len(),
        MAX_VECTOR_LENGTH
    );
}

#[test]
fn all_shape_preserving_vjps_reject_mismatched_upstream() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let wrong = t(&[1.0; 4], &[4]);
    for result in [
        softmax_axis_backward(&input, 1, &wrong, LIMITS),
        log_softmax_axis_backward(&input, 1, &wrong, LIMITS),
        normalize_axis_backward(&input, 1, &wrong, LIMITS),
    ] {
        assert_eq!(result.unwrap_err().kind, Kind::VectorLength);
    }
}

#[test]
fn generated_small_shapes_preserve_reduction_reference() {
    for x in 1..=4 {
        for y in 1..=4 {
            for z in 1..=4 {
                let shape = [x, y, z];
                let data: Vec<f64> = (0..x * y * z).map(|i| (i % 13) as f64 - 6.0).collect();
                let input = t(&data, &shape);
                for axis in 0..3 {
                    close_tensor(
                        &mean_axis(&input, axis, false, LIMITS).unwrap(),
                        &reference_reduce(&input, axis, false, reference_mean),
                        1e-12,
                    );
                    close_tensor(
                        &variance_axis(&input, axis, false, LIMITS).unwrap(),
                        &reference_reduce(&input, axis, false, reference_variance),
                        1e-11,
                    );
                    close_tensor(
                        &rms_axis(&input, axis, false, LIMITS).unwrap(),
                        &reference_reduce(&input, axis, false, reference_rms),
                        1e-12,
                    );
                    close_tensor(
                        &logsumexp_axis(&input, axis, false, LIMITS).unwrap(),
                        &reference_reduce(&input, axis, false, reference_lse),
                        1e-12,
                    );
                }
            }
        }
    }
}

#[test]
fn strided_partitions_keep_confident_tails_independently() {
    let input = t(&[-46.0, 0.0, 0.0, -50.0, -1000.0, -51.0], &[3, 2]);
    let a = (-46.0_f64).exp().ln_1p();
    let b = ((-50.0_f64).exp() + (-51.0_f64).exp()).ln_1p();
    let reduced = logsumexp_axis(&input, 0, false, LIMITS).unwrap();
    assert_eq!(reduced.shape(), &[2]);
    assert_eq!(values(&reduced), [a, b]);
    let log_probs = values(&log_softmax_axis(&input, 0, LIMITS).unwrap());
    assert_eq!(log_probs, [-46.0, -b, -a, -50.0, -1000.0, -51.0]);
}

#[test]
fn exact_mean_replays_overflow_and_does_not_round_each_subnormal_term_first() {
    let max = f64::MAX;
    let tiny = f64::from_bits(1);
    let input = t(
        &[
            max, max, -max, -max, tiny, tiny, tiny, tiny, tiny, -max, -max, max, max, -tiny, -tiny,
            -tiny, -tiny, -tiny,
        ],
        &[2, 9],
    );
    let output = mean_axis(&input, 1, false, LIMITS).unwrap();
    assert_eq!(output, t(&[tiny, -tiny], &[2]));
    assert_eq!(
        mean_axis(&t(&[max, max, max], &[3]), 0, false, LIMITS).unwrap(),
        t(&[max], &[]),
    );
}

#[test]
fn exact_mean_replay_charges_work_without_allocating_additional_vectors() {
    let max = f64::MAX;
    let input = t(&[max, max, -max, -max, 2.0], &[5]);
    let limits = |max_steps, max_vector_bytes| TensorLimits {
        max_steps,
        max_vector_bytes,
    };
    assert_eq!(
        mean_axis(&input, 0, false, limits(1774, 8)).unwrap(),
        t(&[0.4], &[]),
    );
    assert_eq!(
        mean_axis(&input, 0, false, limits(1773, 8))
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit,
    );
    assert_eq!(
        mean_axis(&input, 0, false, limits(1774, 7))
            .unwrap_err()
            .kind,
        Kind::VectorBudget,
    );
}

#[test]
fn rms_backward_uses_the_unrounded_norm_of_subnormal_groups() {
    let tiny = f64::from_bits(1);
    let a = t(&[tiny, 0.0, 0.0, 0.0], &[4]);
    let up = t(&[1.0], &[]);
    assert_eq!(rms_axis(&a, 0, false, LIMITS).unwrap(), t(&[0.0], &[]));
    assert_eq!(
        rms_axis_backward(&a, 0, false, &up, LIMITS).unwrap(),
        t(&[0.5, 0.0, 0.0, 0.0], &[4])
    );
    let strided = t(&[tiny, -tiny, 0.0, -tiny, 0.0, 0.0, 0.0, 0.0], &[4, 2]);
    let upstream = t(&[1.0, -2.0], &[1, 2]);
    let got = values(&rms_axis_backward(&strided, 0, true, &upstream, LIMITS).unwrap());
    let expected = [0.5, 0.5_f64.sqrt(), 0.0, 0.5_f64.sqrt(), 0.0, 0.0, 0.0, 0.0];
    for (got, expected) in got.into_iter().zip(expected) {
        assert!(
            got == expected || got.to_bits().abs_diff(expected.to_bits()) <= 2,
            "{got} != {expected}"
        );
    }
}

#[test]
fn rms_backward_keeps_weighted_cells_of_extremely_different_magnitudes() {
    let tiny = f64::from_bits(1);
    let x = t(&[f64::MAX, tiny], &[2]);
    let upstream = t(&[f64::MAX], &[]);
    let result = rms_axis_backward(&x, 0, false, &upstream, LIMITS).unwrap();
    assert_eq!(result.cells()[1].get().to_bits(), tiny.to_bits());
}

#[test]
fn rms_backward_meters_range_rescue_without_an_intermediate_tensor() {
    let limits = |max_steps, max_vector_bytes| TensorLimits {
        max_steps,
        max_vector_bytes,
    };
    let tiny = f64::from_bits(1);
    let input = t(&[tiny, 0.0, 0.0, 0.0], &[4]);
    let upstream = t(&[1.0], &[]);
    let ordinary = t(&[1.0, 0.0, 0.0, 0.0], &[4]);
    assert!(rms_axis_backward(&ordinary, 0, false, &upstream, limits(53, 32)).is_ok());
    assert_eq!(
        rms_axis_backward(&input, 0, false, &upstream, limits(77, 32))
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert!(rms_axis_backward(&input, 0, false, &upstream, limits(78, 32)).is_ok());
    assert_eq!(
        rms_axis_backward(&input, 0, false, &upstream, limits(78, 31))
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
}

#[test]
fn axis_softmax_adjoint_weights_underflowed_probabilities_before_rounding() {
    let input = t(&[0.0, 0.0, -800.0], &[3]);
    let upstream = t(&[0.0, 0.0, f64::MAX], &[3]);
    let values = values(&softmax_axis_backward(&input, 0, &upstream, LIMITS).unwrap());
    // Reference: MAX * exp(-800) / 2, evaluated before binary64 rounding.
    let tail = 3.2968564797560997e-40;
    assert!((values[2] / tail - 1.0).abs() < 1e-14);
    assert_eq!(values[0], -0.5 * values[2]);
    assert_eq!(values[1], values[0]);
}

#[test]
fn axis_softmax_tail_recovers_opposing_endpoint_cotangents() {
    let input = t(&[0.0, -800.0], &[2]);
    let upstream = t(&[f64::MAX, -f64::MAX], &[2]);
    let result = values(&softmax_axis_backward(&input, 0, &upstream, LIMITS).unwrap());
    assert!((result[0] / 1.3187425919024399e-39 - 1.0).abs() < 1e-14);
    assert_eq!(result[1], -result[0]);
    assert_eq!(
        softmax_axis_backward(
            &input,
            0,
            &upstream,
            TensorLimits {
                max_steps: 64,
                max_vector_bytes: 32,
            },
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit,
    );
}

#[test]
fn axis_log_softmax_tail_uses_unrounded_probability_with_scaled_gradient_total() {
    let x = t(&[0.0, 0.0, -800.0], &[3]);
    let g = t(&[f64::MAX, f64::MAX, 0.0], &[3]);
    let result = values(&log_softmax_axis_backward(&x, 0, &g, LIMITS).unwrap());
    assert_eq!(&result[..2], &[0.0, 0.0]);
    assert!((result[2] / -6.593712959512199e-40 - 1.0).abs() < 1e-14);
}

#[test]
fn axis_softmax_tail_combines_two_half_subnormals_before_rounding() {
    let input = t(&[0.0, -1455.0], &[2]);
    let tiny = f64::from_bits(1);
    for sign in [1.0, -1.0] {
        let upstream = t(&[-sign * f64::MAX, sign * f64::MAX], &[2]);
        assert_eq!(
            softmax_axis_backward(&input, 0, &upstream, LIMITS).unwrap(),
            t(&[-sign * tiny, sign * tiny], &[2]),
        );
    }
}

#[test]
fn log_softmax_adjoint_recovers_a_tiny_exact_sum_after_mixed_overflow() {
    let input = t(&[0.0; 6], &[6]);
    let large = f64::MAX;
    let tiny = f64::from_bits(1);
    for sign in [1.0, -1.0] {
        let g = t(
            &[
                sign * large,
                sign * large,
                -sign * large,
                -sign * large,
                sign * 6.0 * tiny,
                0.0,
            ],
            &[6],
        );
        let actual = values(&log_softmax_axis_backward(&input, 0, &g, LIMITS).unwrap());
        assert_eq!(
            actual,
            [
                sign * large,
                sign * large,
                -sign * large,
                -sign * large,
                sign * 5.0 * tiny,
                -sign * tiny
            ]
        );
    }
}

#[test]
fn log_softmax_adjoint_still_normalizes_a_truly_oversized_mixed_finite_total() {
    let input = t(&[0.0, 0.0, -40.0], &[3]);
    let large = f64::MAX;
    let g = t(&[large, large, -large * 0.25], &[3]);
    let actual = values(&log_softmax_axis_backward(&input, 0, &g, LIMITS).unwrap());
    close(actual[0] / large, 0.125, 8e-16);
    close(actual[1] / large, 0.125, 8e-16);
    close(actual[2] / large, -0.25, 8e-16);
}

#[test]
fn axis_geometry_accepts_empty_shapes_with_unrepresentable_prefix_and_suffix_products() {
    let high = MAX_VECTOR_LENGTH;
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let cases = [
        ([high, high, high, high, 0, 3], 5),
        ([1, high, high, high, high, 0], 0),
        ([high, high, high, 0, high, high], 1),
        ([0, high, high, high, high, 1], 5),
    ];
    for (shape, axis) in cases {
        let empty = t(&[], &shape);
        let mut reduced_shape = shape.to_vec();
        reduced_shape.remove(axis);
        let reduced = t(&[], &reduced_shape);
        assert_eq!(
            mean_axis_backward(&shape, axis, false, &reduced, zero).unwrap(),
            empty
        );
        for result in [
            mean_axis(&empty, axis, false, zero),
            variance_axis(&empty, axis, false, zero),
            rms_axis(&empty, axis, false, zero),
            logsumexp_axis(&empty, axis, false, zero),
        ] {
            assert_eq!(result.unwrap(), reduced);
        }
        for result in [
            variance_axis_backward(&empty, axis, false, &reduced, zero),
            rms_axis_backward(&empty, axis, false, &reduced, zero),
            logsumexp_axis_backward(&empty, axis, false, &reduced, zero),
            softmax_axis(&empty, axis, zero),
            log_softmax_axis(&empty, axis, zero),
            normalize_axis(&empty, axis, zero),
            reverse_axis(&empty, axis, zero),
            cumulative_sum_axis(&empty, axis, zero),
            softmax_axis_backward(&empty, axis, &empty, zero),
            log_softmax_axis_backward(&empty, axis, &empty, zero),
            normalize_axis_backward(&empty, axis, &empty, zero),
            cumulative_sum_axis_backward(&shape, axis, &empty, zero),
        ] {
            assert_eq!(result.unwrap(), empty, "shape={shape:?} axis={axis}");
        }
        let mut sliced_shape = shape;
        sliced_shape[axis] = 1;
        let slice = slice_axis(&empty, axis, 0, 1, zero).unwrap();
        assert_eq!(slice.shape(), sliced_shape);
        assert!(slice.is_empty());
        assert_eq!(
            slice_axis_backward(&shape, axis, 0, 1, &slice, zero).unwrap(),
            empty
        );
    }
}

#[test]
fn selected_empty_axis_does_no_scan_or_slice_work_and_preserves_reduction_errors() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let input = t(&[], &[4096, 4096, 0, 4096]);
    for result in [
        reverse_axis(&input, 2, zero),
        cumulative_sum_axis(&input, 2, zero),
        cumulative_sum_axis_backward(input.shape(), 2, &input, zero),
        slice_axis(&input, 2, 0, 0, zero),
        slice_axis_backward(input.shape(), 2, 0, 0, &input, zero),
    ] {
        assert_eq!(result.unwrap(), input);
    }
    // Operations whose selected axis needs at least one observation still
    // reject it, even though the geometry no longer computes any products.
    for result in [
        mean_axis(&input, 2, false, zero),
        variance_axis(&input, 2, false, zero),
        rms_axis(&input, 2, false, zero),
        logsumexp_axis(&input, 2, false, zero),
        softmax_axis(&input, 2, zero),
        log_softmax_axis(&input, 2, zero),
        normalize_axis(&input, 2, zero),
    ] {
        assert_eq!(result.unwrap_err().kind, Kind::NumericDomain);
    }
    assert_eq!(
        slice_axis(&input, 2, 0, 1, zero).unwrap_err().kind,
        Kind::VectorLength
    );
}

#[test]
fn strided_slice_slabs_match_an_independent_bitwise_coordinates_oracle() {
    use scarp::value::NumericVector;
    let shape = [4, 19, 32];
    let length = shape.iter().product::<usize>();
    let binary = [f64::MAX, -0.0, f64::from_bits(1), -17.0, 0.0, 49.0];
    let storage: Vec<_> = (0..length + 7).map(|i| binary[i % binary.len()]).collect();
    let input = NumericTensor::from_vector(
        NumericVector::new(&storage)
            .unwrap()
            .window(3, length)
            .unwrap(),
        &shape,
    )
    .unwrap();

    for axis in 0..shape.len() {
        for (start, end) in [
            (0, 0),
            (1, 1),
            (1, 2),
            (1, shape[axis] - 1),
            (0, shape[axis]),
        ] {
            let mut sliced_shape = shape;
            sliced_shape[axis] = end - start;
            let out_len = sliced_shape.iter().product::<usize>();
            let max_steps = (out_len * 6) as u64;
            let limits = TensorLimits {
                max_steps,
                max_vector_bytes: out_len * 8,
            };
            let output = slice_axis(&input, axis, start, end, limits).unwrap();
            assert_eq!(output.shape(), sliced_shape);
            let grad = slice_axis_backward(&shape, axis, start, end, &output, LIMITS).unwrap();
            if out_len > 0 {
                assert_eq!(
                    slice_axis(
                        &input,
                        axis,
                        start,
                        end,
                        TensorLimits {
                            max_steps: max_steps - 1,
                            ..limits
                        }
                    )
                    .unwrap_err()
                    .kind,
                    Kind::ExecutionLimit
                );
            }

            for a in 0..shape[0] {
                for b in 0..shape[1] {
                    for c in 0..shape[2] {
                        let position = [a, b, c];
                        let actual = grad.get(&position).unwrap().get().to_bits();
                        if (start..end).contains(&position[axis]) {
                            let expected = input.get(&position).unwrap().get().to_bits();
                            let mut target = position;
                            target[axis] -= start;
                            assert_eq!(output.get(&target).unwrap().get().to_bits(), expected);
                            assert_eq!(actual, expected);
                        } else {
                            assert_eq!(actual, 0);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn cumulative_scans_use_exact_replay_when_compensation_temporarily_overflows() {
    let max = f64::MAX;
    let quarter = f64::from_bits(((969 + 1023) as u64) << 52);
    let half = quarter * 2.0;
    let tiny = f64::from_bits(1);
    let sequence = [-quarter, max, half, -max, tiny, -quarter];
    let prefixes = [-quarter, max, max, quarter, quarter, tiny];
    // Set up independent lanes, using both signs in rows before the axis
    // and preserving the exact minimum-subnormal tail.
    let mut source = Vec::new();
    let mut desired = Vec::new();
    for sign in [1.0, -1.0] {
        for (&number, &prefix) in sequence.iter().zip(&prefixes) {
            source.extend([sign * number, -sign * number]);
            desired.extend([sign * prefix, -sign * prefix]);
        }
    }
    let shape = [2, sequence.len(), 2];
    let forward = cumulative_sum_axis(&t(&source, &shape), 1, LIMITS).unwrap();
    assert!(forward
        .cells()
        .iter()
        .zip(&desired)
        .all(|(a, b)| a.get().to_bits() == b.to_bits()));
    for (source, expected) in source
        .chunks_exact_mut(12)
        .zip(desired.chunks_exact_mut(12))
    {
        for i in 0..3 {
            for lane in 0..2 {
                source.swap(i * 2 + lane, (5 - i) * 2 + lane);
                expected.swap(i * 2 + lane, (5 - i) * 2 + lane);
            }
        }
    }
    let backward = cumulative_sum_axis_backward(&shape, 1, &t(&source, &shape), LIMITS).unwrap();
    assert!(backward
        .cells()
        .iter()
        .zip(&desired)
        .all(|(a, b)| a.get().to_bits() == b.to_bits()));
}

#[test]
fn cumulative_scan_fallback_distinguishes_true_range_errors_from_rare_case_work() {
    let max = f64::MAX;
    let quarter = f64::from_bits(((969 + 1023) as u64) << 52);
    let half = quarter * 2.0;
    let ordinary_meter = TensorLimits {
        max_steps: 18,
        max_vector_bytes: 24,
    };
    let ordinary = t(&[quarter, half, -half], &[3]);
    assert_eq!(
        cumulative_sum_axis(&ordinary, 0, ordinary_meter).unwrap(),
        t(&[quarter, 3.0 * quarter, quarter], &[3])
    );
    let rescued = t(&[-quarter, max, half], &[3]);
    assert_eq!(
        cumulative_sum_axis(&rescued, 0, ordinary_meter)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        cumulative_sum_axis(&rescued, 0, LIMITS).unwrap(),
        t(&[-quarter, max, max], &[3])
    );
    // f64::MAX plus exactly half an ulp rounds out of range. A later
    // cancellation cannot repair an earlier unrepresentable output prefix.
    let invalid = t(&[max, half, -max], &[3]);
    assert_eq!(
        cumulative_sum_axis(&invalid, 0, LIMITS).unwrap_err().kind,
        Kind::NonFiniteNumber
    );
    let invalid = t(&[-max, half, max], &[3]);
    assert_eq!(
        cumulative_sum_axis_backward(&[3], 0, &invalid, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
}

#[test]
fn singleton_only_permutations_share_visible_storage_under_exact_work_budget() {
    use scarp::value::NumericVector;
    let backing = NumericVector::new(&[8.0, -0.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0]).unwrap();
    let input = NumericTensor::from_vector(backing.window(1, 6).unwrap(), &[2, 1, 3, 1]).unwrap();
    let options = TensorLimits {
        max_steps: 54,
        max_vector_bytes: 0,
    };
    for axes in [[1, 0, 3, 2], [0, 2, 1, 3], [1, 3, 0, 2]] {
        let permuted = permute_axes(&input, &axes, options).unwrap();
        let direct = input.permute(&axes).unwrap();
        let expected_shape = axes.map(|axis| input.shape()[axis]);
        assert_eq!(permuted.shape(), expected_shape);
        assert_eq!(permuted.cells().as_ptr(), input.cells().as_ptr());
        assert_eq!(direct.cells().as_ptr(), input.cells().as_ptr());
        assert_eq!(permuted.cells()[0].get().to_bits(), (-0.0_f64).to_bits());
        let restored = permute_axes_backward(input.shape(), &axes, &permuted, options).unwrap();
        assert_eq!(restored, input);
        assert_eq!(restored.cells().as_ptr(), input.cells().as_ptr());
        assert_eq!(
            permute_axes(
                &input,
                &axes,
                TensorLimits {
                    max_steps: 53,
                    ..options
                }
            )
            .unwrap_err()
            .kind,
            Kind::ExecutionLimit,
        );
    }
    assert_eq!(
        permute_axes(&input, &[2, 3, 0, 1], options)
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
    assert_eq!(
        permute_axes(&input, &[0, 1, 1, 3], options)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn permutation_cursor_matches_independent_coordinates_for_every_rank_four_reorder() {
    use scarp::value::NumericVector;
    let samples = [
        f64::MAX,
        -f64::MAX,
        0.0,
        -0.0,
        f64::from_bits(1),
        -23.75,
        42.0,
    ];
    for input_shape in [[2, 1, 3, 4], [1, 3, 4, 1], [2, 3, 2, 4], [3, 2, 2, 1]] {
        let count = input_shape.iter().product();
        let storage: Vec<_> = (0..count + 5).map(|i| samples[i % samples.len()]).collect();
        let cells = NumericVector::new(&storage)
            .unwrap()
            .window(2, count)
            .unwrap();
        let input = NumericTensor::from_vector(cells, &input_shape).unwrap();
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    for d in 0..4 {
                        let axes = [a, b, c, d];
                        let mut seen = axes;
                        seen.sort_unstable();
                        if seen != [0, 1, 2, 3] {
                            continue;
                        }
                        let output = permute_axes(&input, &axes, LIMITS).unwrap();
                        let shape = axes.map(|axis| input_shape[axis]);
                        assert_eq!(output.shape(), shape);
                        for i in 0..shape[0] {
                            for j in 0..shape[1] {
                                for k in 0..shape[2] {
                                    for l in 0..shape[3] {
                                        let position = [i, j, k, l];
                                        let mut source = [0; 4];
                                        for (axis, &input_axis) in axes.iter().enumerate() {
                                            source[input_axis] = position[axis];
                                        }
                                        assert_eq!(
                    output.get(&position).unwrap().get().to_bits(),
                    input.get(&source).unwrap().get().to_bits(),
                    "shape={input_shape:?} permutation={axes:?} position={position:?}"
                );
                                    }
                                }
                            }
                        }
                        let recovered =
                            permute_axes_backward(&input_shape, &axes, &output, LIMITS).unwrap();
                        assert!(recovered
                            .cells()
                            .iter()
                            .zip(input.cells())
                            .all(|(a, b)| a.get().to_bits() == b.get().to_bits()));
                    }
                }
            }
        }
    }
}
