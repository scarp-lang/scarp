use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        differences::{
            difference_axis, difference_axis_backward, moving_mean_axis, moving_mean_axis_backward,
        },
        norm_clip::{clip_norm, clip_norm_axis, norm, ClipNorm},
        TensorLimits,
    },
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 4_000_000,
    max_vector_bytes: 2_000_000,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn close(actual: f64, expected: f64) {
    let tolerance = 1e-12 * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} != {expected}"
    );
}

fn close_tensor(actual: &NumericTensor, expected: &[f64], shape: &[usize]) {
    assert_eq!(actual.shape(), shape);
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.cells().iter().zip(expected) {
        close(a.get(), *b);
    }
}

fn dot(a: &NumericTensor, b: &NumericTensor) -> f64 {
    assert_eq!(a.shape(), b.shape());
    a.cells()
        .iter()
        .zip(b.cells())
        .map(|(a, b)| a.get() * b.get())
        .sum()
}

#[test]
fn all_norms_reduce_every_tensor_cell() {
    let input = t(&[3.0, -4.0, 0.0, 12.0], &[2, 2]);
    close(norm(&input, ClipNorm::L1, LIMITS).unwrap(), 19.0);
    close(norm(&input, ClipNorm::L2, LIMITS).unwrap(), 13.0);
    close(norm(&input, ClipNorm::Infinity, LIMITS).unwrap(), 12.0);
}

#[test]
fn scalar_norm_uses_absolute_value() {
    let input = t(&[-9.0], &[]);
    for kind in [ClipNorm::L1, ClipNorm::L2, ClipNorm::Infinity] {
        assert_eq!(norm(&input, kind, LIMITS).unwrap(), 9.0);
    }
}

#[test]
fn empty_norm_is_zero_for_all_metrics() {
    let input = t(&[], &[3, 0, 7]);
    for kind in [ClipNorm::L1, ClipNorm::L2, ClipNorm::Infinity] {
        assert_eq!(norm(&input, kind, LIMITS).unwrap(), 0.0);
    }
}

#[test]
fn norm_l2_avoids_overflow_of_squares() {
    let input = t(&[3e150, -4e150], &[2]);
    close(norm(&input, ClipNorm::L2, LIMITS).unwrap(), 5e150);
}

#[test]
fn norm_l2_avoids_underflow_of_squares() {
    let input = t(&[3e-250, -4e-250], &[2]);
    assert!((norm(&input, ClipNorm::L2, LIMITS).unwrap() / 5e-250 - 1.0).abs() < 1e-12);
}

#[test]
fn norms_reject_unrepresentable_final_result() {
    let input = t(&[f64::MAX, f64::MAX], &[2]);
    assert!(norm(&input, ClipNorm::L1, LIMITS).is_err());
    assert!(norm(&input, ClipNorm::L2, LIMITS).is_err());
    assert_eq!(norm(&input, ClipNorm::Infinity, LIMITS).unwrap(), f64::MAX);
}

#[test]
fn global_norm_clipping_preserves_direction() {
    let input = t(&[3.0, -4.0], &[2]);
    close_tensor(
        &clip_norm(&input, ClipNorm::L2, 2.5, LIMITS).unwrap(),
        &[1.5, -2.0],
        &[2],
    );
    close_tensor(
        &clip_norm(&input, ClipNorm::L1, 3.5, LIMITS).unwrap(),
        &[1.5, -2.0],
        &[2],
    );
    close_tensor(
        &clip_norm(&input, ClipNorm::Infinity, 2.0, LIMITS).unwrap(),
        &[1.5, -2.0],
        &[2],
    );
}

#[test]
fn global_clipping_does_not_allocate_if_already_feasible() {
    let input = t(&[3.0, 4.0], &[2]);
    let zero = TensorLimits {
        max_vector_bytes: 0,
        ..LIMITS
    };
    let output = clip_norm(&input, ClipNorm::L2, 5.0, zero).unwrap();
    assert_eq!(output, input);
    assert!(std::ptr::eq(
        output.cells().as_ptr(),
        input.cells().as_ptr()
    ));
}

#[test]
fn zero_limit_preserves_sign_of_zeros() {
    let input = t(&[-3.0, 4.0, -0.0], &[3]);
    let output = clip_norm(&input, ClipNorm::L2, 0.0, LIMITS).unwrap();
    assert!(output.cells()[0].get().is_sign_negative());
    assert!(output.cells()[2].get().is_sign_negative());
    assert!(output.cells().iter().all(|x| x.get() == 0.0));
}

#[test]
fn scalar_clip_and_empty_clip_preserve_shape() {
    let input = t(&[-10.0], &[]);
    assert_eq!(
        clip_norm(&input, ClipNorm::L1, 5.0, LIMITS).unwrap(),
        t(&[-5.0], &[])
    );
    let empty = t(&[], &[0, 3]);
    assert_eq!(clip_norm(&empty, ClipNorm::L2, 0.0, LIMITS).unwrap(), empty);
}

#[test]
fn clipping_handles_overflowing_unscaled_norm() {
    let input = t(&[f64::MAX, -f64::MAX], &[2]);
    let a = clip_norm(&input, ClipNorm::L2, 1.0, LIMITS).unwrap();
    close_tensor(&a, &[0.5_f64.sqrt(), -0.5_f64.sqrt()], &[2]);
    let b = clip_norm(&input, ClipNorm::L1, 1.0, LIMITS).unwrap();
    close_tensor(&b, &[0.5, -0.5], &[2]);
}

#[test]
fn clipping_recovers_subnormal_factor_before_multiplication() {
    let input = t(&[f64::MAX, -f64::MAX], &[2]);
    let maximum = 2.0 * f64::MIN_POSITIVE;
    let a = clip_norm(&input, ClipNorm::L1, maximum, LIMITS).unwrap();
    assert_eq!(a.cells()[0].get(), f64::MIN_POSITIVE);
    assert_eq!(a.cells()[1].get(), -f64::MIN_POSITIVE);
}

#[test]
fn clipping_with_tiny_target_and_extreme_gradient_returns_nonzero() {
    let input = t(&[f64::MAX], &[1]);
    let tiny = f64::from_bits(1);
    let output = clip_norm(&input, ClipNorm::Infinity, tiny, LIMITS).unwrap();
    assert_eq!(output.cells()[0].get(), tiny);
}

#[test]
fn clipping_keeps_ordinary_small_component_when_scale_is_huge() {
    let input = t(&[f64::MAX, 1.0], &[2]);
    let output = clip_norm(&input, ClipNorm::Infinity, f64::MAX / 4.0, LIMITS).unwrap();
    assert_eq!(output.cells()[1].get(), 0.25);
}

#[test]
fn norm_clipping_rejects_invalid_limits_even_for_empty_input() {
    let empty = t(&[], &[0]);
    for maximum in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(clip_norm(&empty, ClipNorm::L2, maximum, LIMITS).is_err());
        assert!(clip_norm_axis(&empty, 0, ClipNorm::L2, maximum, LIMITS).is_err());
    }
}

#[test]
fn clipping_independent_rows_leaves_unclipped_rows_unchanged() {
    let input = t(&[3.0, 4.0, 0.6, -0.8], &[2, 2]);
    let clipped = clip_norm_axis(&input, 1, ClipNorm::L2, 2.5, LIMITS).unwrap();
    close_tensor(&clipped, &[1.5, 2.0, 0.6, -0.8], &[2, 2]);
}

#[test]
fn clipping_columns_walks_strided_slices() {
    let input = t(&[3.0, 1.0, 4.0, -2.0], &[2, 2]);
    let clipped = clip_norm_axis(&input, 0, ClipNorm::L1, 3.0, LIMITS).unwrap();
    close_tensor(&clipped, &[9.0 / 7.0, 1.0, 12.0 / 7.0, -2.0], &[2, 2]);
}

#[test]
fn axis_clipping_middle_axis_of_rank_three() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, -8.0, 2.0, 1.0, 1.0], &[2, 2, 2]);
    let clipped = clip_norm_axis(&input, 1, ClipNorm::Infinity, 2.0, LIMITS).unwrap();
    close_tensor(
        &clipped,
        &[2.0 / 3.0, 1.0, 2.0, 2.0, -2.0, 2.0, 0.25, 1.0],
        &[2, 2, 2],
    );
}

#[test]
fn empty_axes_and_large_zero_shapes_clip_without_index_products() {
    for shape in [&[3, 0, 7][..], &[0, 2][..], &[2, 0][..]] {
        let input = t(&[], shape);
        for axis in 0..shape.len() {
            assert_eq!(
                clip_norm_axis(&input, axis, ClipNorm::L2, 1.0, LIMITS).unwrap(),
                input
            );
        }
    }
}

#[test]
fn clip_axis_validates_axis_for_empty_or_scalar_input() {
    let empty = t(&[], &[0]);
    assert_eq!(
        clip_norm_axis(&empty, 1, ClipNorm::L2, 1.0, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    let scalar = t(&[1.0], &[]);
    assert_eq!(
        clip_norm_axis(&scalar, 0, ClipNorm::L2, 1.0, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn norm_and_clipping_charge_work_before_scan() {
    let input = t(&[1.0, 2.0], &[2]);
    let tiny = TensorLimits {
        max_steps: 0,
        ..LIMITS
    };
    assert_eq!(
        norm(&input, ClipNorm::L2, tiny).unwrap_err().kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        clip_norm_axis(&input, 0, ClipNorm::L2, 1.0, tiny)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        clip_norm(&input, ClipNorm::L2, 1.0, tiny).unwrap_err().kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn norm_clipping_charges_new_output_storage() {
    let input = t(&[3.0, 4.0], &[2]);
    let tiny = TensorLimits {
        max_vector_bytes: 0,
        ..LIMITS
    };
    assert!(clip_norm(&input, ClipNorm::L2, 1.0, tiny).is_err());
    assert!(clip_norm_axis(&input, 0, ClipNorm::L2, 1.0, tiny).is_err());
    assert_eq!(
        clip_norm_axis(&input, 0, ClipNorm::L2, 5.0, tiny).unwrap(),
        input
    );
}

#[test]
fn clipped_norms_never_increase_component_magnitudes() {
    for i in 0..80 {
        let values = (0..9)
            .map(|j| (((i * 17 + j * 11) % 29) as f64 - 14.0) / 3.0)
            .collect::<Vec<_>>();
        let input = t(&values, &[3, 3]);
        for kind in [ClipNorm::L1, ClipNorm::L2, ClipNorm::Infinity] {
            let limit = i as f64 / 20.0;
            let output = clip_norm(&input, kind, limit, LIMITS).unwrap();
            assert!(norm(&output, kind, LIMITS).unwrap() <= limit + 1e-12);
            for (a, b) in input.cells().iter().zip(output.cells()) {
                assert!(b.get().abs() <= a.get().abs());
                assert_eq!(a.get().is_sign_negative(), b.get().is_sign_negative());
            }
        }
    }
}

#[test]
fn first_differences_across_rows() {
    let input = t(&[1.0, 4.0, 3.0, 8.0, 6.0, 9.0], &[2, 3]);
    assert_eq!(
        difference_axis(&input, 1, LIMITS).unwrap(),
        t(&[3.0, -1.0, -2.0, 3.0], &[2, 2])
    );
}

#[test]
fn first_differences_across_columns() {
    let input = t(&[1.0, 4.0, 3.0, 8.0, 6.0, 9.0], &[3, 2]);
    assert_eq!(
        difference_axis(&input, 0, LIMITS).unwrap(),
        t(&[2.0, 4.0, 3.0, 1.0], &[2, 2])
    );
}

#[test]
fn first_difference_backward_is_discrete_negative_divergence() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let gradient = t(&[2.0, -3.0, 5.0], &[3]);
    assert_eq!(
        difference_axis_backward(&input, 0, &gradient, LIMITS).unwrap(),
        t(&[-2.0, 5.0, -8.0, 5.0], &[4])
    );
}

#[test]
fn first_difference_backward_handles_singleton_axis() {
    let input = t(&[2.0, 3.0], &[2, 1]);
    let expected = t(&[], &[2, 0]);
    assert_eq!(difference_axis(&input, 1, LIMITS).unwrap(), expected);
    assert_eq!(
        difference_axis_backward(&input, 1, &expected, LIMITS).unwrap(),
        t(&[0.0, 0.0], &[2, 1])
    );
}

#[test]
fn first_difference_with_empty_input_preserves_other_axes() {
    let input = t(&[], &[0, 4, 3]);
    let output = difference_axis(&input, 1, LIMITS).unwrap();
    assert_eq!(output.shape(), &[0, 3, 3]);
    assert_eq!(
        difference_axis_backward(&input, 1, &output, LIMITS).unwrap(),
        input
    );
}

#[test]
fn first_difference_rejects_wrong_upstream_shape() {
    let input = t(&[1.0, 2.0, 3.0], &[3]);
    let gradient = t(&[0.0, 0.0], &[1, 2]);
    assert_eq!(
        difference_axis_backward(&input, 0, &gradient, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn first_difference_diagnoses_overflow_forward_and_backward() {
    let input = t(&[-f64::MAX, f64::MAX], &[2]);
    assert!(difference_axis(&input, 0, LIMITS).is_err());
    let input = t(&[0.0, 0.0, 0.0], &[3]);
    let gradient = t(&[f64::MAX, -f64::MAX], &[2]);
    assert!(difference_axis_backward(&input, 0, &gradient, LIMITS).is_err());
}

#[test]
fn first_difference_backward_obeys_adjoint_identity() {
    let input = t(
        &(0..24).map(|i| (i as f64 - 10.0) / 4.0).collect::<Vec<_>>(),
        &[2, 3, 4],
    );
    for axis in 0..3 {
        let output = difference_axis(&input, axis, LIMITS).unwrap();
        let gradient = t(
            &(0..output.len())
                .map(|i| (3 - (i % 7) as i32) as f64)
                .collect::<Vec<_>>(),
            output.shape(),
        );
        let backward = difference_axis_backward(&input, axis, &gradient, LIMITS).unwrap();
        close(dot(&output, &gradient), dot(&input, &backward));
    }
}

#[test]
fn moving_mean_vector_complete_windows() {
    let input = t(&[2.0, 4.0, 6.0, 8.0, 10.0], &[5]);
    assert_eq!(
        moving_mean_axis(&input, 0, 3, LIMITS).unwrap(),
        t(&[4.0, 6.0, 8.0], &[3])
    );
}

#[test]
fn moving_mean_columns_preserve_interleaved_storage_order() {
    let input = t(&[2.0, 4.0, 6.0, 8.0, 10.0, 12.0], &[3, 2]);
    assert_eq!(
        moving_mean_axis(&input, 0, 2, LIMITS).unwrap(),
        t(&[4.0, 6.0, 8.0, 10.0], &[2, 2])
    );
}

#[test]
fn moving_mean_represents_maximum_finite_mean() {
    let input = t(&[f64::MAX, f64::MAX, f64::MAX], &[3]);
    let output = moving_mean_axis(&input, 0, 3, LIMITS).unwrap();
    assert!((output.cells()[0].get() / f64::MAX - 1.0).abs() < 1e-15);
}

#[test]
fn moving_mean_preserves_cancellation_residual() {
    let input = t(&[1e16, 1.0, -1e16], &[3]);
    assert_eq!(
        moving_mean_axis(&input, 0, 3, LIMITS).unwrap().cells()[0].get(),
        1.0 / 3.0
    );
}

#[test]
fn moving_mean_preserves_residual_after_overflowing_prefix_sum() {
    let input = t(&[f64::MAX, f64::MAX, 5.0, -f64::MAX, -f64::MAX], &[5]);
    assert_eq!(
        moving_mean_axis(&input, 0, 5, LIMITS).unwrap().cells()[0].get(),
        1.0
    );
}

#[test]
fn moving_mean_of_subnormals_preserves_representable_average() {
    let x = f64::from_bits(1);
    let input = t(&[x, x, x, x], &[4]);
    assert_eq!(
        moving_mean_axis(&input, 0, 4, LIMITS).unwrap().cells()[0].get(),
        x
    );
}

#[test]
fn moving_mean_backward_accumulates_overlapping_windows() {
    let input = t(&[0.0; 5], &[5]);
    let gradient = t(&[3.0, 6.0, 9.0], &[3]);
    assert_eq!(
        moving_mean_axis_backward(&input, 0, 3, &gradient, LIMITS).unwrap(),
        t(&[1.0, 3.0, 6.0, 5.0, 3.0], &[5])
    );
}

#[test]
fn moving_mean_backward_handles_overflowing_unscaled_sum() {
    let input = t(&[0.0; 4], &[4]);
    let gradient = t(&[f64::MAX, f64::MAX], &[2]);
    let out = moving_mean_axis_backward(&input, 0, 3, &gradient, LIMITS).unwrap();
    assert!((out.cells()[1].get() / f64::MAX - 2.0 / 3.0).abs() < 1e-15);
}

#[test]
fn moving_mean_oversized_window_has_zero_adjoint() {
    let input = t(&[1.0, 2.0, 3.0], &[3]);
    let gradient = moving_mean_axis(&input, 0, usize::MAX, LIMITS).unwrap();
    assert_eq!(gradient.shape(), &[0]);
    assert_eq!(
        moving_mean_axis_backward(&input, 0, usize::MAX, &gradient, LIMITS).unwrap(),
        t(&[0.0; 3], &[3])
    );
}

#[test]
fn moving_mean_window_one_is_identity() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    for axis in 0..2 {
        assert_eq!(moving_mean_axis(&input, axis, 1, LIMITS).unwrap(), input);
        assert_eq!(
            moving_mean_axis_backward(&input, axis, 1, &input, LIMITS).unwrap(),
            input
        );
    }
}

#[test]
fn moving_mean_rejects_zero_window_invalid_axis_and_wrong_gradient_shape() {
    let input = t(&[1.0, 2.0], &[2]);
    assert!(moving_mean_axis(&input, 0, 0, LIMITS).is_err());
    assert!(moving_mean_axis(&input, 1, 1, LIMITS).is_err());
    assert!(moving_mean_axis_backward(&input, 0, 2, &t(&[1.0, 2.0], &[2]), LIMITS).is_err());
}

#[test]
fn moving_mean_backward_obeys_adjoint_identity_for_all_axes_and_windows() {
    let input = t(
        &(0..24).map(|i| (i as f64 - 10.0) / 4.0).collect::<Vec<_>>(),
        &[2, 3, 4],
    );
    for axis in 0..3 {
        for window in 1..=input.shape()[axis] + 1 {
            let output = moving_mean_axis(&input, axis, window, LIMITS).unwrap();
            let gradient = t(
                &(0..output.len())
                    .map(|i| ((i % 7) as i32 - 3) as f64)
                    .collect::<Vec<_>>(),
                output.shape(),
            );
            let backward =
                moving_mean_axis_backward(&input, axis, window, &gradient, LIMITS).unwrap();
            close(dot(&output, &gradient), dot(&input, &backward));
        }
    }
}

#[test]
fn difference_and_moving_mean_obey_work_and_memory_limits() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let tiny = TensorLimits {
        max_steps: 0,
        ..LIMITS
    };
    assert!(difference_axis(&input, 0, tiny).is_err());
    assert!(moving_mean_axis(&input, 0, 2, tiny).is_err());
    let tiny = TensorLimits {
        max_vector_bytes: 0,
        ..LIMITS
    };
    assert!(difference_axis(&input, 0, tiny).is_err());
    assert!(moving_mean_axis(&input, 0, 2, tiny).is_err());
}

#[test]
fn gather_preserves_empty_shapes_with_large_unused_axis_products() {
    use scarp::numeric::tensor::layout::{take_axis, take_axis_backward};
    let max = scarp::value::MAX_VECTOR_LENGTH;
    let shape = [max, max, 0, 2];
    let input = t(&[], &shape);
    let output = take_axis(&input, 3, &[1, 0], LIMITS).unwrap();
    assert_eq!(output.shape(), &shape);
    assert_eq!(
        take_axis_backward(&shape, 3, &[1, 0], &output, LIMITS).unwrap(),
        input
    );
}

#[test]
fn diagonal_empty_offset_avoids_large_unused_batch_product() {
    use scarp::numeric::tensor::layout::{diagonal, diagonal_backward};
    let max = scarp::value::MAX_VECTOR_LENGTH;
    let shape = [max, max, 0, 2];
    let input = t(&[], &shape);
    let output = diagonal(&input, 0, LIMITS).unwrap();
    assert_eq!(output.shape(), &[max, max, 0]);
    assert_eq!(
        diagonal_backward(&shape, 0, &output, LIMITS).unwrap(),
        input
    );
}

#[test]
fn trace_empty_diagonal_is_zero_per_batch() {
    use scarp::numeric::tensor::layout::{trace, trace_backward};
    let input = t(&[], &[3, 0, 4]);
    let output = trace(&input, i64::MIN, LIMITS).unwrap();
    assert_eq!(output, t(&[0.0; 3], &[3]));
    assert_eq!(
        trace_backward(input.shape(), i64::MIN, &output, LIMITS).unwrap(),
        input
    );
}

#[test]
fn trace_handles_empty_batch_before_multiplying_large_matrix_shape() {
    use scarp::numeric::tensor::layout::{trace, trace_backward};
    let max = scarp::value::MAX_VECTOR_LENGTH;
    let input = t(&[], &[0, max, max]);
    let output = trace(&input, 0, LIMITS).unwrap();
    assert_eq!(output.shape(), &[0]);
    assert_eq!(
        trace_backward(input.shape(), 0, &output, LIMITS).unwrap(),
        input
    );
}
