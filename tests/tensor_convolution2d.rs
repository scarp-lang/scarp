use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{conv2d, conv2d_backward, TensorLimits},
    value::{NumericTensor, NumericVector, MAX_VECTOR_LENGTH},
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 96_000_000,
    max_vector_bytes: 12_000_000,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn dot(a: &NumericTensor, b: &NumericTensor) -> f64 {
    assert_eq!(a.shape(), b.shape());
    a.cells()
        .iter()
        .zip(b.cells())
        .map(|(x, y)| x.get() * y.get())
        .sum()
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

#[allow(clippy::too_many_arguments)]
fn reference_conv2d(
    input: &[f64],
    shape: &[usize],
    kernel: &[f64],
    kernel_shape: &[usize],
    sy: usize,
    sx: usize,
    dy: usize,
    dx: usize,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
) -> (Vec<f64>, Vec<usize>) {
    let h = shape[shape.len() - 2];
    let w = shape[shape.len() - 1];
    let kh = kernel_shape[0];
    let kw = kernel_shape[1];
    let effective_h = (kh - 1) * dy + 1;
    let effective_w = (kw - 1) * dx + 1;
    let padded_h = h + top + bottom;
    let padded_w = w + left + right;
    let oh = if padded_h < effective_h {
        0
    } else {
        (padded_h - effective_h) / sy + 1
    };
    let ow = if padded_w < effective_w {
        0
    } else {
        (padded_w - effective_w) / sx + 1
    };
    let prefix = &shape[..shape.len() - 2];
    let batches = if prefix.contains(&0) {
        0
    } else {
        prefix.iter().product()
    };
    let mut output = Vec::with_capacity(batches * oh * ow);
    for batch in 0..batches {
        for oy in 0..oh {
            for ox in 0..ow {
                let mut sum = 0.0;
                for ky in 0..kh {
                    for kx in 0..kw {
                        let py = oy * sy + ky * dy;
                        let px = ox * sx + kx * dx;
                        if py < top || px < left {
                            continue;
                        }
                        let iy = py - top;
                        let ix = px - left;
                        if iy < h && ix < w {
                            sum += input[batch * h * w + iy * w + ix] * kernel[ky * kw + kx];
                        }
                    }
                }
                output.push(sum);
            }
        }
    }
    let mut out_shape = shape.to_vec();
    out_shape[shape.len() - 2] = oh;
    out_shape[shape.len() - 1] = ow;
    (output, out_shape)
}

#[test]
fn basic_2d_cross_correlation_matches_hand_calculation() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[3, 3]);
    let kernel = t(&[1.0, 0.0, 0.0, -1.0], &[2, 2]);
    assert_eq!(
        conv2d(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, LIMITS).unwrap(),
        t(&[-4.0, -4.0, -4.0, -4.0], &[2, 2])
    );
}

#[test]
fn conv2d_padding_uses_zeros() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let kernel = t(&[1.0; 9], &[3, 3]);
    assert_eq!(
        conv2d(&input, &kernel, 1, 1, 1, 1, 1, 1, 1, 1, LIMITS).unwrap(),
        t(&[10.0, 10.0, 10.0, 10.0], &[2, 2])
    );
}

#[test]
fn clipped_2d_rectangles_match_independent_dense_scatter() {
    for (h, w) in [(0, 3), (3, 0), (1, 1), (3, 4), (4, 3)] {
        for [kh, kw] in [[1, 1], [2, 4], [4, 2], [4, 4]] {
            for (sy, sx, dy, dx) in [(1, 1, 1, 1), (2, 1, 2, 3), (1, 3, 3, 2)] {
                for (top, bottom, left, right) in [(0, 0, 0, 0), (9, 1, 0, 7), (2, 8, 9, 1)] {
                    let shape = [2, h, w];
                    let kernel_shape = [kh, kw];
                    let input: Vec<_> = (0..2 * h * w).map(|i| (i as i32 % 7 - 3) as f64).collect();
                    let weights: Vec<_> = (0..kh * kw).map(|i| (i as i32 % 5 - 2) as f64).collect();
                    let x = t(&input, &shape);
                    let k = t(&weights, &kernel_shape);
                    let (values, out_shape) = reference_conv2d(
                        &input,
                        &shape,
                        &weights,
                        &kernel_shape,
                        sy,
                        sx,
                        dy,
                        dx,
                        top,
                        bottom,
                        left,
                        right,
                    );
                    let result =
                        conv2d(&x, &k, sy, sx, dy, dx, top, bottom, left, right, LIMITS).unwrap();
                    assert_eq!(result, t(&values, &out_shape));
                    let (oh, ow) = (out_shape[1], out_shape[2]);
                    let cotangent: Vec<_> = (0..2 * oh * ow)
                        .map(|i| ((i as i32 * 13) % 9 - 4) as f64)
                        .collect();
                    let mut input_grad = vec![0.0; input.len()];
                    let mut kernel_grad = vec![0.0; weights.len()];
                    for n in 0..2 {
                        for y in 0..oh {
                            for x in 0..ow {
                                let grad = cotangent[n * oh * ow + y * ow + x];
                                for (j, &weight) in weights.iter().enumerate() {
                                    let iy = (y * sy + (j / kw) * dy).checked_sub(top);
                                    let ix = (x * sx + (j % kw) * dx).checked_sub(left);
                                    if let (Some(iy), Some(ix)) = (iy, ix) {
                                        if iy < h && ix < w {
                                            let i = n * h * w + iy * w + ix;
                                            input_grad[i] += grad * weight;
                                            kernel_grad[j] += grad * input[i];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let g = t(&cotangent, &out_shape);
                    let actual = conv2d_backward(
                        &x, &k, sy, sx, dy, dx, top, bottom, left, right, &g, LIMITS,
                    )
                    .unwrap();
                    assert_eq!(
                        actual,
                        (t(&input_grad, &shape), t(&kernel_grad, &kernel_shape))
                    );
                }
            }
        }
    }
}

#[test]
fn clipping_2d_preserves_extreme_checked_geometry() {
    let x = t(&[3.0], &[1, 1]);
    let k = t(&[2.0, 5.0, 7.0, 11.0], &[2, 2]);
    let pad = usize::MAX - 1;
    let result = conv2d(
        &x,
        &k,
        usize::MAX,
        usize::MAX,
        pad,
        pad,
        pad,
        0,
        pad,
        0,
        LIMITS,
    )
    .unwrap();
    assert_eq!(result, t(&[33.0], &[1, 1]));
    let upstream = t(&[2.0], &[1, 1]);
    assert_eq!(
        conv2d_backward(
            &x,
            &k,
            usize::MAX,
            usize::MAX,
            pad,
            pad,
            pad,
            0,
            pad,
            0,
            &upstream,
            LIMITS
        )
        .unwrap(),
        (t(&[22.0], &[1, 1]), t(&[0.0, 0.0, 0.0, 6.0], &[2, 2]))
    );
}

#[test]
fn stride_and_dilation_geometry_matches_reference() {
    let data: Vec<f64> = (1..=30).map(|x| x as f64).collect();
    let input = t(&data, &[5, 6]);
    let kernel_values = [1.0, -1.0, 2.0, 0.5];
    let kernel = t(&kernel_values, &[2, 2]);
    for (sy, sx, dy, dx, top, bottom, left, right) in [
        (2, 2, 1, 1, 0, 0, 0, 0),
        (1, 2, 2, 1, 1, 0, 2, 1),
        (2, 1, 1, 2, 0, 2, 1, 0),
    ] {
        let actual = conv2d(
            &input, &kernel, sy, sx, dy, dx, top, bottom, left, right, LIMITS,
        )
        .unwrap();
        let (expected, shape) = reference_conv2d(
            &data,
            &[5, 6],
            &kernel_values,
            &[2, 2],
            sy,
            sx,
            dy,
            dx,
            top,
            bottom,
            left,
            right,
        );
        close_tensor(&actual, &t(&expected, &shape), 1e-12);
    }
}

#[test]
fn leading_dimensions_are_independent_image_batches() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0], &[2, 2, 2]);
    let kernel = t(&[1.0, 1.0, 1.0, 1.0], &[2, 2]);
    assert_eq!(
        conv2d(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, LIMITS).unwrap(),
        t(&[10.0, 100.0], &[2, 1, 1])
    );
}

#[test]
fn multiple_leading_batch_axes_are_preserved() {
    let data: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let input = t(&data, &[2, 3, 2, 2]);
    let kernel = t(&[1.0], &[1, 1]);
    assert_eq!(
        conv2d(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, LIMITS).unwrap(),
        input
    );
}

#[test]
fn oversized_spatial_kernel_can_produce_empty_output_axes() {
    let input = t(&[1.0; 4], &[2, 2]);
    let kernel = t(&[1.0; 9], &[3, 3]);
    assert_eq!(
        conv2d(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, LIMITS).unwrap(),
        t(&[], &[0, 0])
    );
}

#[test]
fn empty_batch_prefix_stays_empty() {
    let input = t(&[], &[0, 4, 4]);
    let kernel = t(&[1.0; 4], &[2, 2]);
    assert_eq!(
        conv2d(&input, &kernel, 1, 1, 1, 1, 1, 1, 1, 1, LIMITS).unwrap(),
        t(&[], &[0, 5, 5])
    );
}

#[test]
fn zero_sized_spatial_input_can_have_padding_only_outputs() {
    let input = t(&[], &[0, 0]);
    let kernel = t(&[1.0; 4], &[2, 2]);
    let result = conv2d(&input, &kernel, 1, 1, 1, 1, 2, 2, 2, 2, LIMITS).unwrap();
    assert_eq!(result.shape(), &[3, 3]);
    assert!(result.cells().iter().all(|cell| cell.get() == 0.0));
}

#[test]
fn compensated_sum_preserves_small_spatial_residual() {
    let input = t(&[1e16, 1.0, -1e16], &[1, 3]);
    let kernel = t(&[1.0, 1.0, 1.0], &[1, 3]);
    assert_eq!(
        conv2d(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, LIMITS).unwrap(),
        t(&[1.0], &[1, 1])
    );
}

#[test]
fn invalid_shapes_and_geometry_are_checked_before_work() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let vector = t(&[1.0, 2.0], &[2]);
    let matrix = t(&[1.0; 4], &[2, 2]);
    let cube = t(&[1.0; 8], &[2, 2, 2]);
    assert_eq!(
        conv2d(&vector, &matrix, 1, 1, 1, 1, 0, 0, 0, 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv2d(&matrix, &vector, 1, 1, 1, 1, 0, 0, 0, 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv2d(&matrix, &cube, 1, 1, 1, 1, 0, 0, 0, 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv2d(&matrix, &t(&[], &[0, 1]), 1, 1, 1, 1, 0, 0, 0, 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv2d(&matrix, &matrix, 0, 1, 1, 1, 0, 0, 0, 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv2d(&matrix, &matrix, 1, 0, 1, 1, 0, 0, 0, 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv2d(&matrix, &matrix, 1, 1, 0, 1, 0, 0, 0, 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv2d(&matrix, &matrix, 1, 1, 1, 0, 0, 0, 0, 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn padding_overflow_is_rejected() {
    let input = t(&[1.0], &[1, 1]);
    let kernel = t(&[1.0], &[1, 1]);
    assert_eq!(
        conv2d(&input, &kernel, 1, 1, 1, 1, usize::MAX, 1, 0, 0, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        conv2d(&input, &kernel, 1, 1, 1, 1, 0, 0, usize::MAX, 1, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

fn centered(point: &[f64], objective: impl Fn(&[f64]) -> f64, h: f64) -> Vec<f64> {
    (0..point.len())
        .map(|i| {
            let mut plus = point.to_vec();
            let mut minus = point.to_vec();
            plus[i] += h;
            minus[i] -= h;
            (objective(&plus) - objective(&minus)) / (2.0 * h)
        })
        .collect()
}

#[test]
fn backward_input_and_kernel_match_finite_differences() {
    let input_values = [0.25, -0.75, 1.5, 2.25, -1.0, 0.5, 0.75, -0.25, 1.25];
    let kernel_values = [0.5, -1.25, 0.75, 2.0];
    let input = t(&input_values, &[3, 3]);
    let kernel = t(&kernel_values, &[2, 2]);
    let forward = conv2d(&input, &kernel, 1, 1, 1, 1, 1, 0, 1, 0, LIMITS).unwrap();
    let upstream = t(
        &(0..forward.len())
            .map(|i| (i % 7) as f64 - 3.0)
            .collect::<Vec<_>>(),
        forward.shape(),
    );
    let (dx, dk) =
        conv2d_backward(&input, &kernel, 1, 1, 1, 1, 1, 0, 1, 0, &upstream, LIMITS).unwrap();
    let expected_x = centered(
        &input_values,
        |candidate| {
            dot(
                &conv2d(
                    &t(candidate, &[3, 3]),
                    &kernel,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    1,
                    0,
                    LIMITS,
                )
                .unwrap(),
                &upstream,
            )
        },
        1e-6,
    );
    for (a, b) in dx.cells().iter().zip(expected_x) {
        close(a.get(), b, 4e-8);
    }
    let expected_k = centered(
        &kernel_values,
        |candidate| {
            dot(
                &conv2d(
                    &input,
                    &t(candidate, &[2, 2]),
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    1,
                    0,
                    LIMITS,
                )
                .unwrap(),
                &upstream,
            )
        },
        1e-6,
    );
    for (a, b) in dk.cells().iter().zip(expected_k) {
        close(a.get(), b, 4e-8);
    }
}

#[test]
fn backward_matches_stride_and_dilation_finite_differences() {
    let input_values: Vec<f64> = (0..20).map(|i| (i % 9) as f64 - 4.0).collect();
    let kernel_values = [1.0, -0.5, 0.25, 2.0];
    let input = t(&input_values, &[4, 5]);
    let kernel = t(&kernel_values, &[2, 2]);
    let forward = conv2d(&input, &kernel, 2, 1, 2, 2, 1, 2, 2, 1, LIMITS).unwrap();
    let upstream = t(
        &(0..forward.len())
            .map(|i| 1.0 + (i % 5) as f64)
            .collect::<Vec<_>>(),
        forward.shape(),
    );
    let (dx, dk) =
        conv2d_backward(&input, &kernel, 2, 1, 2, 2, 1, 2, 2, 1, &upstream, LIMITS).unwrap();
    let expected_x = centered(
        &input_values,
        |candidate| {
            dot(
                &conv2d(
                    &t(candidate, &[4, 5]),
                    &kernel,
                    2,
                    1,
                    2,
                    2,
                    1,
                    2,
                    2,
                    1,
                    LIMITS,
                )
                .unwrap(),
                &upstream,
            )
        },
        1e-6,
    );
    for (a, b) in dx.cells().iter().zip(expected_x) {
        close(a.get(), b, 5e-8);
    }
    let expected_k = centered(
        &kernel_values,
        |candidate| {
            dot(
                &conv2d(
                    &input,
                    &t(candidate, &[2, 2]),
                    2,
                    1,
                    2,
                    2,
                    1,
                    2,
                    2,
                    1,
                    LIMITS,
                )
                .unwrap(),
                &upstream,
            )
        },
        1e-6,
    );
    for (a, b) in dk.cells().iter().zip(expected_k) {
        close(a.get(), b, 5e-8);
    }
}

#[test]
fn backward_requires_exact_forward_output_shape() {
    let input = t(&[1.0; 9], &[3, 3]);
    let kernel = t(&[1.0; 4], &[2, 2]);
    let wrong = t(&[1.0; 4], &[1, 4]);
    assert_eq!(
        conv2d_backward(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, &wrong, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn kernel_gradient_accumulates_all_batches() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0], &[2, 2, 2]);
    let kernel = t(&[1.0], &[1, 1]);
    let upstream = t(&[1.0; 8], &[2, 2, 2]);
    let (_, dk) =
        conv2d_backward(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, &upstream, LIMITS).unwrap();
    assert_eq!(dk, t(&[110.0], &[1, 1]));
}

#[test]
fn empty_forward_produces_zero_gradients() {
    let input = t(&[1.0; 4], &[2, 2]);
    let kernel = t(&[1.0; 9], &[3, 3]);
    let upstream = t(&[], &[0, 0]);
    let (dx, dk) =
        conv2d_backward(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, &upstream, LIMITS).unwrap();
    assert_eq!(dx, t(&[0.0; 4], &[2, 2]));
    assert_eq!(dk, t(&[0.0; 9], &[3, 3]));
}

#[test]
fn output_buffer_payload_is_exact() {
    let input = t(&[1.0; 9], &[3, 3]);
    let kernel = t(&[1.0; 4], &[2, 2]);
    let enough = TensorLimits {
        max_steps: u64::MAX,
        max_vector_bytes: 4 * 8,
    };
    conv2d(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, enough).unwrap();
    assert_eq!(
        conv2d(
            &input,
            &kernel,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            TensorLimits {
                max_vector_bytes: 31,
                ..enough
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn backward_payload_budget_covers_both_outputs() {
    let input = t(&[1.0; 9], &[3, 3]);
    let kernel = t(&[1.0; 4], &[2, 2]);
    let upstream = t(&[1.0; 4], &[2, 2]);
    let enough = TensorLimits {
        max_steps: u64::MAX,
        max_vector_bytes: (9 + 4) * 8,
    };
    conv2d_backward(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, &upstream, enough).unwrap();
    assert_eq!(
        conv2d_backward(
            &input,
            &kernel,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            &upstream,
            TensorLimits {
                max_vector_bytes: (9 + 4) * 8 - 1,
                ..enough
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn visible_windows_are_respected_for_spatial_input() {
    let storage = NumericVector::new(&[999.0, 1.0, 2.0, 3.0, 4.0, 999.0]).unwrap();
    let input = NumericTensor::from_vector(storage.window(1, 4).unwrap(), &[2, 2]).unwrap();
    let kernel = t(&[1.0], &[1, 1]);
    assert_eq!(
        conv2d(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, LIMITS).unwrap(),
        t(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
    );
}

#[test]
fn maximum_cell_count_identity_kernel_is_bounded() {
    let input = t(&vec![1.0; MAX_VECTOR_LENGTH], &[256, 256]);
    let kernel = t(&[1.0], &[1, 1]);
    let result = conv2d(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, LIMITS).unwrap();
    assert_eq!(result, input);
}

#[test]
fn nonfinite_forward_product_is_rejected() {
    let input = t(&[f64::MAX], &[1, 1]);
    let kernel = t(&[2.0], &[1, 1]);
    assert_eq!(
        conv2d(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
}

#[test]
fn generated_small_spatial_cases_match_reference() {
    for h in 0..=4 {
        for w in 0..=4 {
            for kh in 1..=3 {
                for kw in 1..=3 {
                    let data: Vec<f64> = (0..h * w).map(|i| (i % 7) as f64 - 3.0).collect();
                    let weights: Vec<f64> = (0..kh * kw).map(|i| 2.0 - (i % 5) as f64).collect();
                    let input = t(&data, &[h, w]);
                    let kernel = t(&weights, &[kh, kw]);
                    for (sy, sx, dy, dx, top, bottom, left, right) in [
                        (1, 1, 1, 1, 0, 0, 0, 0),
                        (2, 1, 1, 1, 1, 0, 0, 1),
                        (1, 2, 2, 1, 0, 1, 1, 0),
                    ] {
                        let actual = conv2d(
                            &input, &kernel, sy, sx, dy, dx, top, bottom, left, right, LIMITS,
                        )
                        .unwrap();
                        let (expected, shape) = reference_conv2d(
                            &data,
                            &[h, w],
                            &weights,
                            &[kh, kw],
                            sy,
                            sx,
                            dy,
                            dx,
                            top,
                            bottom,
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

#[test]
fn exact_conv2d_recovers_a_dilated_window_without_expanding_padding() {
    let x = t(
        &[f64::MAX, 0.0, 3.0, 0.0, 0.0, 0.0, -f64::MAX, 0.0, 2.0],
        &[3, 3],
    );
    let k = t(&[2.0, 1.0, 2.0, -0.5], &[2, 2]);
    // Taps at (0,0), (0,2), (2,0), (2,2) contribute 2*MAX,
    // 3, -2*MAX and -1. The exact contraction is 2.
    assert_eq!(
        conv2d(&x, &k, 1, 1, 2, 2, 0, 0, 0, 0, LIMITS).unwrap(),
        t(&[2.0], &[1, 1]),
    );
}

#[test]
fn exact_conv2d_handles_shared_kernel_and_input_gradient_replay() {
    let input = t(&[f64::MAX, -f64::MAX, 11.0], &[3, 1, 1]);
    let incoming = t(&[3.0, 3.0, 0.5], &[3, 1, 1]);
    let kernel = t(&[0.0], &[1, 1]);
    let (dx, dk) =
        conv2d_backward(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, &incoming, LIMITS).unwrap();
    assert_eq!(dx, t(&[0.0; 3], &[3, 1, 1]));
    assert_eq!(dk, t(&[5.5], &[1, 1]));

    let input = t(&[0.0; 5], &[5, 1]);
    let kernel = t(&[0.75, 0.5, 0.25], &[3, 1]);
    let incoming = t(&[-f64::MAX, f64::MAX, f64::MAX], &[3, 1]);
    let (dx, dk) =
        conv2d_backward(&input, &kernel, 1, 1, 1, 1, 0, 0, 0, 0, &incoming, LIMITS).unwrap();
    assert_eq!(dx.cells()[2].get(), f64::MAX);
    assert_eq!(dk, t(&[0.0; 3], &[3, 1]));
}
