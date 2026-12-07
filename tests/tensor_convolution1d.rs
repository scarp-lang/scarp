use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{conv1d, conv1d_backward, conv_transpose1d, TensorLimits},
    value::{NumericTensor, NumericVector, MAX_VECTOR_LENGTH},
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 64_000_000,
    max_vector_bytes: 8_000_000,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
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
    for (a, b) in actual.cells().iter().zip(expected.cells()) {
        close(a.get(), b.get(), tolerance);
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

fn reference_conv(
    input: &[f64],
    input_shape: &[usize],
    kernel: &[f64],
    stride: usize,
    dilation: usize,
    left: usize,
    right: usize,
) -> (Vec<f64>, Vec<usize>) {
    let input_len = *input_shape.last().unwrap();
    let batches = if input_shape[..input_shape.len() - 1].contains(&0) {
        0
    } else {
        input_shape[..input_shape.len() - 1].iter().product()
    };
    let effective = (kernel.len() - 1) * dilation + 1;
    let padded = input_len + left + right;
    let output_len = if padded < effective {
        0
    } else {
        (padded - effective) / stride + 1
    };
    let mut output = Vec::with_capacity(batches * output_len);
    for batch in 0..batches {
        for out in 0..output_len {
            let mut sum = 0.0;
            for (k, &weight) in kernel.iter().enumerate() {
                let padded_position = out * stride + k * dilation;
                if padded_position < left {
                    continue;
                }
                let source = padded_position - left;
                if source < input_len {
                    sum += input[batch * input_len + source] * weight;
                }
            }
            output.push(sum);
        }
    }
    let mut shape = input_shape.to_vec();
    *shape.last_mut().unwrap() = output_len;
    (output, shape)
}

#[test]
fn simple_valid_convolution_matches_reference() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]);
    let kernel = t(&[2.0, -1.0, 0.5], &[3]);
    let actual = conv1d(&input, &kernel, 1, 1, 0, 0, LIMITS).unwrap();
    let (expected, shape) = reference_conv(
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        &[5],
        &[2.0, -1.0, 0.5],
        1,
        1,
        0,
        0,
    );
    assert_eq!(actual, t(&expected, &shape));
    assert_eq!(actual, t(&[1.5, 3.0, 4.5], &[3]));
}

#[test]
fn explicit_padding_is_zero_padding() {
    let input = t(&[1.0, 2.0, 3.0], &[3]);
    let kernel = t(&[1.0, 1.0, 1.0], &[3]);
    assert_eq!(
        conv1d(&input, &kernel, 1, 1, 1, 1, LIMITS).unwrap(),
        t(&[3.0, 6.0, 5.0], &[3])
    );
    assert_eq!(
        conv1d(&input, &kernel, 1, 1, 2, 0, LIMITS).unwrap(),
        t(&[1.0, 3.0, 6.0], &[3])
    );
    assert_eq!(
        conv1d(&input, &kernel, 1, 1, 0, 2, LIMITS).unwrap(),
        t(&[6.0, 5.0, 3.0], &[3])
    );
}

#[test]
fn clipped_forward_taps_and_kernel_gradients_match_scattered_integer_oracle() {
    for input_len in 0..=5 {
        for kernel_len in 1..=6 {
            for stride in 1..=3 {
                for dilation in 1..=4 {
                    for (left, right) in [(0, 0), (1, 9), (11, 0), (7, 12)] {
                        let input: Vec<_> = (0..2 * input_len)
                            .map(|i| (i as i32 % 7 - 3) as f64)
                            .collect();
                        let kernel: Vec<_> = (0..kernel_len)
                            .map(|i| (2 - (i as i32 % 6)) as f64)
                            .collect();
                        let shape = [2, input_len];
                        let x = t(&input, &shape);
                        let k = t(&kernel, &[kernel_len]);
                        let (expected, output_shape) =
                            reference_conv(&input, &shape, &kernel, stride, dilation, left, right);
                        let actual = conv1d(&x, &k, stride, dilation, left, right, LIMITS).unwrap();
                        assert_eq!(actual, t(&expected, &output_shape));

                        let output_len = output_shape[1];
                        let upstream: Vec<_> = (0..actual.len())
                            .map(|i| ((i as i32 * 13) % 11 - 4) as f64)
                            .collect();
                        let mut dx = vec![0.0; input.len()];
                        let mut dk = vec![0.0; kernel_len];
                        // Scatter the forward stencil, without clipping either sequence.
                        for batch in 0..2 {
                            for out in 0..output_len {
                                let g = upstream[batch * output_len + out];
                                for (tap, &weight) in kernel.iter().enumerate() {
                                    let pos = out * stride + tap * dilation;
                                    if let Some(i) =
                                        pos.checked_sub(left).filter(|&i| i < input_len)
                                    {
                                        let index = batch * input_len + i;
                                        dx[index] += g * weight;
                                        dk[tap] += g * input[index];
                                    }
                                }
                            }
                        }
                        let g = t(&upstream, &output_shape);
                        let actual =
                            conv1d_backward(&x, &k, stride, dilation, left, right, &g, LIMITS)
                                .unwrap();
                        assert_eq!(actual, (t(&dx, &shape), t(&dk, &[kernel_len])));
                    }
                }
            }
        }
    }
}

#[test]
fn clipping_handles_usize_boundary_and_unchanged_public_quotas() {
    let x = t(&[3.0], &[1]);
    let k = t(&[2.0, 5.0], &[2]);
    let left = usize::MAX - 1;
    let limit = TensorLimits {
        max_steps: 14,
        max_vector_bytes: 8,
    };
    assert_eq!(
        conv1d(&x, &k, usize::MAX, left, left, 0, limit).unwrap(),
        t(&[15.0], &[1])
    );
    assert_eq!(
        conv1d(
            &x,
            &k,
            usize::MAX,
            left,
            left,
            0,
            TensorLimits {
                max_steps: 13,
                ..limit
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        conv1d(
            &x,
            &k,
            usize::MAX,
            left,
            left,
            0,
            TensorLimits {
                max_vector_bytes: 7,
                ..limit
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
    let g = t(&[7.0], &[1]);
    assert_eq!(
        conv1d_backward(&x, &k, usize::MAX, left, left, 0, &g, LIMITS).unwrap(),
        (t(&[35.0], &[1]), t(&[0.0, 21.0], &[2]))
    );
}

#[test]
fn stride_and_dilation_follow_standard_geometry() {
    let input = t(&(1..=9).map(|x| x as f64).collect::<Vec<_>>(), &[9]);
    let kernel = t(&[1.0, 10.0, 100.0], &[3]);
    assert_eq!(
        conv1d(&input, &kernel, 2, 1, 0, 0, LIMITS).unwrap(),
        t(&[321.0, 543.0, 765.0, 987.0], &[4])
    );
    assert_eq!(
        conv1d(&input, &kernel, 1, 2, 0, 0, LIMITS).unwrap(),
        t(&[531.0, 642.0, 753.0, 864.0, 975.0], &[5])
    );
}

#[test]
fn leading_axes_are_independent_batches() {
    let input = t(
        &[
            1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, -1.0, -2.0, -3.0, -4.0, 2.0, 4.0, 6.0, 8.0,
        ],
        &[2, 2, 4],
    );
    let kernel = t(&[1.0, 1.0], &[2]);
    assert_eq!(
        conv1d(&input, &kernel, 1, 1, 0, 0, LIMITS).unwrap(),
        t(
            &[3.0, 5.0, 7.0, 30.0, 50.0, 70.0, -3.0, -5.0, -7.0, 6.0, 10.0, 14.0],
            &[2, 2, 3],
        )
    );
}

#[test]
fn oversized_effective_kernel_produces_empty_output() {
    let input = t(&[1.0, 2.0], &[2]);
    let kernel = t(&[1.0, 2.0, 3.0], &[3]);
    assert_eq!(
        conv1d(&input, &kernel, 1, 2, 0, 0, LIMITS).unwrap(),
        t(&[], &[0])
    );
}

#[test]
fn empty_batch_prefix_stays_empty_even_with_padding() {
    let input = t(&[], &[0, 3]);
    let kernel = t(&[1.0, 2.0], &[2]);
    assert_eq!(
        conv1d(&input, &kernel, 1, 1, 1, 1, LIMITS).unwrap(),
        t(&[], &[0, 4])
    );
}

#[test]
fn zero_length_signal_can_have_padding_only_outputs() {
    let input = t(&[], &[0]);
    let kernel = t(&[1.0, 2.0, 3.0], &[3]);
    assert_eq!(
        conv1d(&input, &kernel, 1, 1, 2, 2, LIMITS).unwrap(),
        t(&[0.0, 0.0], &[2])
    );
}

#[test]
fn convolution_uses_compensated_summation() {
    let input = t(&[1e16, 1.0, -1e16], &[3]);
    let kernel = t(&[1.0, 1.0, 1.0], &[3]);
    assert_eq!(
        conv1d(&input, &kernel, 1, 1, 0, 0, LIMITS).unwrap(),
        t(&[1.0], &[1])
    );
}

#[test]
fn shape_and_parameter_validation_precede_budget() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let vector = t(&[1.0, 2.0], &[2]);
    let scalar = t(&[1.0], &[]);
    let matrix = t(&[1.0; 4], &[2, 2]);
    assert_eq!(
        conv1d(&scalar, &vector, 1, 1, 0, 0, zero).unwrap_err().kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv1d(&vector, &matrix, 1, 1, 0, 0, zero).unwrap_err().kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv1d(&vector, &t(&[], &[0]), 1, 1, 0, 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv1d(&vector, &vector, 0, 1, 0, 0, zero).unwrap_err().kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv1d(&vector, &vector, 1, 0, 0, 0, zero).unwrap_err().kind,
        Kind::VectorLength
    );
}

#[test]
fn padding_overflow_is_a_shape_error() {
    let input = t(&[1.0], &[1]);
    let kernel = t(&[1.0], &[1]);
    assert_eq!(
        conv1d(&input, &kernel, 1, 1, usize::MAX, 1, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn output_shape_bound_is_enforced_after_padding() {
    let input = t(&[1.0], &[1]);
    let kernel = t(&[1.0], &[1]);
    assert_eq!(
        conv1d(
            &input,
            &kernel,
            1,
            1,
            MAX_VECTOR_LENGTH,
            MAX_VECTOR_LENGTH,
            LIMITS,
        )
        .unwrap_err()
        .kind,
        Kind::VectorLength
    );
}

fn centered_gradient(point: &[f64], objective: impl Fn(&[f64]) -> f64, h: f64) -> Vec<f64> {
    (0..point.len())
        .map(|index| {
            let mut plus = point.to_vec();
            let mut minus = point.to_vec();
            plus[index] += h;
            minus[index] -= h;
            (objective(&plus) - objective(&minus)) / (2.0 * h)
        })
        .collect()
}

#[test]
fn backward_input_and_kernel_match_finite_differences() {
    let input_values = [0.25, -0.75, 1.5, 2.25, -1.0, 0.5];
    let kernel_values = [0.5, -1.25, 0.75];
    let input = t(&input_values, &[2, 3]);
    let kernel = t(&kernel_values, &[3]);
    let forward = conv1d(&input, &kernel, 1, 1, 1, 1, LIMITS).unwrap();
    let upstream = t(
        &(0..forward.len())
            .map(|i| (i % 5) as f64 - 2.0)
            .collect::<Vec<_>>(),
        forward.shape(),
    );
    let (actual_input, actual_kernel) =
        conv1d_backward(&input, &kernel, 1, 1, 1, 1, &upstream, LIMITS).unwrap();

    let expected_input = centered_gradient(
        &input_values,
        |candidate| {
            let forward = conv1d(&t(candidate, &[2, 3]), &kernel, 1, 1, 1, 1, LIMITS).unwrap();
            dot(&forward, &upstream)
        },
        1e-6,
    );
    for (actual, expected) in actual_input.cells().iter().zip(expected_input) {
        close(actual.get(), expected, 2e-8);
    }

    let expected_kernel = centered_gradient(
        &kernel_values,
        |candidate| {
            let forward = conv1d(&input, &t(candidate, &[3]), 1, 1, 1, 1, LIMITS).unwrap();
            dot(&forward, &upstream)
        },
        1e-6,
    );
    for (actual, expected) in actual_kernel.cells().iter().zip(expected_kernel) {
        close(actual.get(), expected, 2e-8);
    }
}

#[test]
fn backward_matches_finite_differences_with_stride_and_dilation() {
    let input_values = [0.5, -1.0, 2.0, 0.25, 3.0, -2.0, 1.5];
    let kernel_values = [1.0, -0.5, 2.0];
    let input = t(&input_values, &[7]);
    let kernel = t(&kernel_values, &[3]);
    let forward = conv1d(&input, &kernel, 2, 2, 1, 2, LIMITS).unwrap();
    let upstream = t(
        &(0..forward.len())
            .map(|i| 1.0 + i as f64)
            .collect::<Vec<_>>(),
        forward.shape(),
    );
    let (actual_input, actual_kernel) =
        conv1d_backward(&input, &kernel, 2, 2, 1, 2, &upstream, LIMITS).unwrap();

    let expected_input = centered_gradient(
        &input_values,
        |candidate| {
            dot(
                &conv1d(&t(candidate, &[7]), &kernel, 2, 2, 1, 2, LIMITS).unwrap(),
                &upstream,
            )
        },
        1e-6,
    );
    for (actual, expected) in actual_input.cells().iter().zip(expected_input) {
        close(actual.get(), expected, 3e-8);
    }

    let expected_kernel = centered_gradient(
        &kernel_values,
        |candidate| {
            dot(
                &conv1d(&input, &t(candidate, &[3]), 2, 2, 1, 2, LIMITS).unwrap(),
                &upstream,
            )
        },
        1e-6,
    );
    for (actual, expected) in actual_kernel.cells().iter().zip(expected_kernel) {
        close(actual.get(), expected, 3e-8);
    }
}

#[test]
fn backward_validates_exact_upstream_shape() {
    let input = t(&[1.0; 5], &[5]);
    let kernel = t(&[1.0; 3], &[3]);
    let wrong = t(&[1.0; 3], &[1, 3]);
    assert_eq!(
        conv1d_backward(&input, &kernel, 1, 1, 0, 0, &wrong, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn transposed_convolution_is_input_adjoint() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4]);
    let kernel = t(&[0.5, -1.0, 2.0], &[3]);
    for (stride, dilation, left, right) in [(1, 1, 0, 0), (1, 1, 1, 1), (2, 1, 2, 1), (1, 2, 1, 2)]
    {
        let forward = conv1d(&input, &kernel, stride, dilation, left, right, LIMITS).unwrap();
        let upstream = t(
            &(0..forward.len())
                .map(|i| (i % 7) as f64 - 3.0)
                .collect::<Vec<_>>(),
            forward.shape(),
        );
        let transposed = conv_transpose1d(
            &upstream,
            &kernel,
            input.shape()[1],
            stride,
            dilation,
            left,
            right,
            LIMITS,
        )
        .unwrap();
        let (input_gradient, _) = conv1d_backward(
            &input, &kernel, stride, dilation, left, right, &upstream, LIMITS,
        )
        .unwrap();
        assert_eq!(transposed, input_gradient);
        close(dot(&forward, &upstream), dot(&input, &transposed), 1e-12);
    }
}

#[test]
fn transposed_convolution_rejects_inconsistent_output_length() {
    let upstream = t(&[1.0, 2.0, 3.0], &[3]);
    let kernel = t(&[1.0, 1.0], &[2]);
    assert_eq!(
        conv_transpose1d(&upstream, &kernel, 99, 1, 1, 0, 0, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn backward_of_empty_forward_has_zero_gradients() {
    let input = t(&[1.0, 2.0], &[2]);
    let kernel = t(&[3.0, 4.0, 5.0], &[3]);
    let forward = conv1d(&input, &kernel, 1, 2, 0, 0, LIMITS).unwrap();
    assert_eq!(forward.shape(), &[0]);
    let upstream = t(&[], &[0]);
    let (dx, dk) = conv1d_backward(&input, &kernel, 1, 2, 0, 0, &upstream, LIMITS).unwrap();
    assert_eq!(dx, t(&[0.0, 0.0], &[2]));
    assert_eq!(dk, t(&[0.0, 0.0, 0.0], &[3]));
}

#[test]
fn kernel_gradient_sums_across_batches() {
    let input = t(&[1.0, 2.0, 3.0, 10.0, 20.0, 30.0], &[2, 3]);
    let kernel = t(&[1.0, 1.0], &[2]);
    let forward = conv1d(&input, &kernel, 1, 1, 0, 0, LIMITS).unwrap();
    let upstream = t(&[1.0; 4], forward.shape());
    let (_, dk) = conv1d_backward(&input, &kernel, 1, 1, 0, 0, &upstream, LIMITS).unwrap();
    // k0 sees 1+2 + 10+20, k1 sees 2+3 + 20+30.
    assert_eq!(dk, t(&[33.0, 55.0], &[2]));
}

#[test]
fn backward_uses_compensated_accumulation() {
    let input = t(&[1.0, 1.0, 1.0], &[3]);
    let kernel = t(&[1e16, 1.0, -1e16], &[3]);
    let upstream = t(&[1.0, 1.0, 1.0], &[3]);
    let (dx, _) = conv1d_backward(&input, &kernel, 1, 1, 1, 1, &upstream, LIMITS).unwrap();
    // Center input receives all three kernel contributions.
    assert_eq!(dx.cells()[1].get(), 1.0);
}

#[test]
fn payload_budget_is_shared_by_both_backward_outputs() {
    let input = t(&[1.0; 5], &[5]);
    let kernel = t(&[1.0; 3], &[3]);
    let upstream = t(&[1.0; 3], &[3]);
    let enough = TensorLimits {
        max_steps: u64::MAX,
        max_vector_bytes: (5 + 3) * 8,
    };
    conv1d_backward(&input, &kernel, 1, 1, 0, 0, &upstream, enough).unwrap();
    assert_eq!(
        conv1d_backward(
            &input,
            &kernel,
            1,
            1,
            0,
            0,
            &upstream,
            TensorLimits {
                max_vector_bytes: (5 + 3) * 8 - 1,
                ..enough
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn forward_payload_budget_is_exact_for_output_buffer() {
    let input = t(&[1.0; 5], &[5]);
    let kernel = t(&[1.0; 3], &[3]);
    let enough = TensorLimits {
        max_steps: u64::MAX,
        max_vector_bytes: 3 * 8,
    };
    conv1d(&input, &kernel, 1, 1, 0, 0, enough).unwrap();
    assert_eq!(
        conv1d(
            &input,
            &kernel,
            1,
            1,
            0,
            0,
            TensorLimits {
                max_vector_bytes: 3 * 8 - 1,
                ..enough
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn zero_work_budget_fails_nonempty_forward_before_allocation() {
    let input = t(&[1.0; 5], &[5]);
    let kernel = t(&[1.0; 3], &[3]);
    assert_eq!(
        conv1d(
            &input,
            &kernel,
            1,
            1,
            0,
            0,
            TensorLimits {
                max_steps: 0,
                max_vector_bytes: usize::MAX,
            },
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn visible_window_backing_is_not_leaked_into_convolution() {
    let storage = NumericVector::new(&[999.0, 1.0, 2.0, 3.0, 4.0, 999.0]).unwrap();
    let input = NumericTensor::from_vector(storage.window(1, 4).unwrap(), &[4]).unwrap();
    let kernel = t(&[1.0, 1.0], &[2]);
    assert_eq!(
        conv1d(&input, &kernel, 1, 1, 0, 0, LIMITS).unwrap(),
        t(&[3.0, 5.0, 7.0], &[3])
    );
}

#[test]
fn maximum_signal_length_remains_bounded() {
    let input = t(&vec![1.0; MAX_VECTOR_LENGTH], &[MAX_VECTOR_LENGTH]);
    let kernel = t(&[1.0, 0.0, -1.0], &[3]);
    let result = conv1d(&input, &kernel, 1, 1, 0, 0, LIMITS).unwrap();
    assert_eq!(result.len(), MAX_VECTOR_LENGTH - 2);
    assert!(result.cells().iter().all(|cell| cell.get() == 0.0));
}

#[test]
fn maximum_batched_cell_count_remains_bounded() {
    let input = t(&vec![1.0; MAX_VECTOR_LENGTH], &[256, 256]);
    let kernel = t(&[1.0], &[1]);
    let result = conv1d(&input, &kernel, 1, 1, 0, 0, LIMITS).unwrap();
    assert_eq!(result, input);
}

#[test]
fn nonfinite_forward_product_is_rejected() {
    let input = t(&[f64::MAX], &[1]);
    let kernel = t(&[2.0], &[1]);
    assert_eq!(
        conv1d(&input, &kernel, 1, 1, 0, 0, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
}

#[test]
fn nonfinite_backward_product_is_rejected_without_partial_result() {
    let input = t(&[f64::MAX], &[1]);
    let kernel = t(&[1.0], &[1]);
    let upstream = t(&[f64::MAX], &[1]);
    assert_eq!(
        conv1d_backward(&input, &kernel, 1, 1, 0, 0, &upstream, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
}

#[test]
fn generated_small_cases_match_independent_reference() {
    for input_len in 0..8 {
        for kernel_len in 1..=4 {
            for stride in 1..=3 {
                for dilation in 1..=2 {
                    for left in 0..=2 {
                        for right in 0..=2 {
                            let input_values: Vec<f64> =
                                (0..input_len).map(|i| (i % 7) as f64 - 3.0).collect();
                            let kernel_values: Vec<f64> =
                                (0..kernel_len).map(|i| 2.0 - i as f64).collect();
                            let input = t(&input_values, &[input_len]);
                            let kernel = t(&kernel_values, &[kernel_len]);
                            let actual =
                                conv1d(&input, &kernel, stride, dilation, left, right, LIMITS)
                                    .unwrap();
                            let (expected, shape) = reference_conv(
                                &input_values,
                                &[input_len],
                                &kernel_values,
                                stride,
                                dilation,
                                left,
                                right,
                            );
                            close_tensor(&actual, &t(&expected, &shape), 1e-12);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn exact_conv1d_replays_only_exceptional_windows_within_a_fixed_budget() {
    let x = t(&[f64::MAX, 3.0, -f64::MAX], &[3]);
    let k = t(&[2.0, 1.0, 2.0], &[3]);
    let limits = |max_steps, max_vector_bytes| TensorLimits {
        max_steps,
        max_vector_bytes,
    };
    assert_eq!(
        conv1d(&x, &k, 1, 1, 0, 0, limits(1111, 8)).unwrap(),
        t(&[3.0], &[1]),
    );
    assert_eq!(
        conv1d(&x, &k, 1, 1, 0, 0, limits(1110, 8))
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit,
    );
    assert_eq!(
        conv1d(&x, &k, 1, 1, 0, 0, limits(1111, 7))
            .unwrap_err()
            .kind,
        Kind::VectorBudget,
    );
    let wrong_sign = t(&[2.0, 1.0, -2.0], &[3]);
    assert_eq!(
        conv1d(&x, &wrong_sign, 1, 1, 0, 0, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
}

#[test]
fn exact_conv1d_recovers_shared_kernel_gradients_across_batches() {
    let x = t(&[f64::MAX, f64::from_bits(1), -f64::MAX], &[3, 1]);
    let k = t(&[0.0], &[1]);
    let upstream = t(&[2.0, 1.0, 2.0], &[3, 1]);
    let (dx, dk) = conv1d_backward(&x, &k, 1, 1, 0, 0, &upstream, LIMITS).unwrap();
    assert_eq!(dx, t(&[0.0; 3], &[3, 1]));
    assert_eq!(dk, t(&[f64::from_bits(1)], &[1]));
}

#[test]
fn transposed_and_backward_conv1d_agree_when_an_interior_partial_sum_overflows() {
    let x = t(&[0.0; 5], &[5]);
    let k = t(&[0.75, 0.5, 0.25], &[3]);
    let upstream = t(&[-f64::MAX, f64::MAX, f64::MAX], &[3]);
    let (dx, dk) = conv1d_backward(&x, &k, 1, 1, 0, 0, &upstream, LIMITS).unwrap();
    let adjoint = conv_transpose1d(&upstream, &k, 5, 1, 1, 0, 0, LIMITS).unwrap();
    assert_eq!(dx, adjoint);
    assert_eq!(dx.cells()[2].get(), f64::MAX);
    close_tensor(
        &dx,
        &t(
            &[
                -0.75 * f64::MAX,
                0.25 * f64::MAX,
                f64::MAX,
                0.75 * f64::MAX,
                0.25 * f64::MAX,
            ],
            &[5],
        ),
        f64::EPSILON,
    );
    assert_eq!(dk, t(&[0.0; 3], &[3]));
}
