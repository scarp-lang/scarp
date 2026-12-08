use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        pad_axis, pad_axis_backward, repeat_axis, repeat_axis_backward, roll_axis,
        roll_axis_backward, TensorLimits,
    },
    value::{NumericTensor, NumericVector, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 8_000_000,
    max_vector_bytes: 2_000_000,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn values(tensor: &NumericTensor) -> Vec<f64> {
    tensor.cells().iter().map(|cell| cell.get()).collect()
}

fn dot(a: &NumericTensor, b: &NumericTensor) -> f64 {
    assert_eq!(a.shape(), b.shape());
    a.cells()
        .iter()
        .zip(b.cells())
        .map(|(a, b)| a.get() * b.get())
        .sum()
}

fn reference_repeat(
    values: &[f64],
    shape: &[usize],
    axis: usize,
    repeats: usize,
) -> (Vec<f64>, Vec<usize>) {
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    let extent = shape[axis];
    let mut output_shape = shape.to_vec();
    output_shape[axis] *= repeats;
    let mut result = Vec::new();
    for group in 0..outer {
        let base = group * extent * inner;
        for index in 0..extent {
            let start = base + index * inner;
            for _ in 0..repeats {
                result.extend_from_slice(&values[start..start + inner]);
            }
        }
    }
    (result, output_shape)
}

fn reference_roll(values: &[f64], shape: &[usize], axis: usize, shift: i64) -> Vec<f64> {
    if values.is_empty() || shape[axis] <= 1 {
        return values.to_vec();
    }
    let extent = shape[axis];
    let normalized = shift.rem_euclid(extent as i64) as usize;
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    let mut result = Vec::with_capacity(values.len());
    for group in 0..outer {
        let base = group * extent * inner;
        for output_index in 0..extent {
            let input_index = (output_index + extent - normalized) % extent;
            let start = base + input_index * inner;
            result.extend_from_slice(&values[start..start + inner]);
        }
    }
    result
}

#[test]
fn pad_vector_before_after_and_both_sides() {
    let input = t(&[1.0, 2.0, 3.0], &[3]);
    assert_eq!(
        pad_axis(&input, 0, 2, 0, -1.0, LIMITS).unwrap(),
        t(&[-1.0, -1.0, 1.0, 2.0, 3.0], &[5])
    );
    assert_eq!(
        pad_axis(&input, 0, 0, 2, 9.0, LIMITS).unwrap(),
        t(&[1.0, 2.0, 3.0, 9.0, 9.0], &[5])
    );
    assert_eq!(
        pad_axis(&input, 0, 1, 2, 0.5, LIMITS).unwrap(),
        t(&[0.5, 1.0, 2.0, 3.0, 0.5, 0.5], &[6])
    );
    assert_eq!(input, t(&[1.0, 2.0, 3.0], &[3]));
}

#[test]
fn pad_matrix_rows_and_columns_preserves_row_major_layout() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    assert_eq!(
        pad_axis(&input, 0, 1, 1, 0.0, LIMITS).unwrap(),
        t(
            &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0,],
            &[4, 3],
        )
    );
    assert_eq!(
        pad_axis(&input, 1, 2, 1, -2.0, LIMITS).unwrap(),
        t(
            &[-2.0, -2.0, 1.0, 2.0, 3.0, -2.0, -2.0, -2.0, 4.0, 5.0, 6.0, -2.0,],
            &[2, 6],
        )
    );
}

#[test]
fn pad_middle_axis_of_rank_three_keeps_outer_groups_separate() {
    let input = t(&(1..=12).map(f64::from).collect::<Vec<_>>(), &[2, 2, 3]);
    let result = pad_axis(&input, 1, 1, 1, -1.0, LIMITS).unwrap();
    assert_eq!(result.shape(), &[2, 4, 3]);
    assert_eq!(
        values(&result),
        vec![
            -1.0, -1.0, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
            7.0, 8.0, 9.0, 10.0, 11.0, 12.0, -1.0, -1.0, -1.0,
        ]
    );
}

#[test]
fn padding_an_empty_target_axis_can_materialize_fill_cells() {
    let input = t(&[], &[2, 0, 3]);
    let result = pad_axis(&input, 1, 1, 2, 7.0, LIMITS).unwrap();
    assert_eq!(result.shape(), &[2, 3, 3]);
    assert_eq!(values(&result), vec![7.0; 18]);
}

#[test]
fn padding_cannot_materialize_when_an_unrelated_axis_is_zero() {
    let input = t(&[], &[0, 2, 3]);
    assert_eq!(
        pad_axis(&input, 1, 2, 3, 7.0, LIMITS).unwrap(),
        t(&[], &[0, 7, 3])
    );
    let input = t(&[], &[2, 3, 0]);
    assert_eq!(
        pad_axis(&input, 1, 2, 3, 7.0, LIMITS).unwrap(),
        t(&[], &[2, 8, 0])
    );
}

#[test]
fn zero_padding_shares_existing_storage() {
    let input = t(&[1.0, 2.0, 3.0], &[3]);
    let result = pad_axis(
        &input,
        0,
        0,
        0,
        f64::MAX,
        TensorLimits {
            max_steps: 1,
            max_vector_bytes: 0,
        },
    )
    .unwrap();
    assert_eq!(result, input);
    assert!(std::ptr::eq(
        result.as_vector().as_slice().as_ptr(),
        input.as_vector().as_slice().as_ptr(),
    ));
}

#[test]
fn nonfinite_padding_value_is_rejected_before_output_allocation() {
    let input = t(&[1.0], &[1]);
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = pad_axis(
            &input,
            0,
            1,
            1,
            value,
            TensorLimits {
                max_steps: 0,
                max_vector_bytes: 0,
            },
        )
        .unwrap_err();
        assert_eq!(error.kind, Kind::NonFiniteNumber);
    }
}

#[test]
fn pad_backward_selects_only_original_interval() {
    let upstream = t(
        &[100.0, 100.0, 1.0, 2.0, 3.0, 4.0, 200.0, 200.0, 200.0, 200.0],
        &[5, 2],
    );
    assert_eq!(
        pad_axis_backward(&[2, 2], 0, 1, 2, &upstream, LIMITS).unwrap(),
        t(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
    );
}

#[test]
fn pad_backward_rejects_mismatched_upstream_shape() {
    let upstream = t(&[1.0, 2.0], &[2]);
    assert_eq!(
        pad_axis_backward(&[2], 0, 1, 0, &upstream, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        pad_axis_backward(&[2], 1, 0, 0, &upstream, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn padding_satisfies_the_linear_adjoint_identity() {
    for rows in 1..5 {
        for cols in 1..5 {
            let source: Vec<f64> = (0..rows * cols).map(|i| (i as f64) - 3.0).collect();
            let x = t(&source, &[rows, cols]);
            for axis in 0..2 {
                for before in 0..3 {
                    for after in 0..3 {
                        let y = pad_axis(&x, axis, before, after, 0.0, LIMITS).unwrap();
                        let g = t(
                            &(0..y.len())
                                .map(|i| (i % 11) as f64 - 5.0)
                                .collect::<Vec<_>>(),
                            y.shape(),
                        );
                        let dx =
                            pad_axis_backward(x.shape(), axis, before, after, &g, LIMITS).unwrap();
                        assert_eq!(dot(&y, &g), dot(&x, &dx));
                    }
                }
            }
        }
    }
}

#[test]
fn pad_shape_limits_and_axis_errors_precede_budget() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let input = t(&[1.0], &[1]);
    assert_eq!(
        pad_axis(&input, 1, 0, 0, 0.0, zero).unwrap_err().kind,
        Kind::VectorLength
    );
    assert_eq!(
        pad_axis(&input, 0, MAX_VECTOR_LENGTH, 0, 0.0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    let input = t(&[], &[0, MAX_VECTOR_LENGTH]);
    assert_eq!(
        pad_axis(&input, 0, 2, 0, 0.0, zero).unwrap_err().kind,
        Kind::VectorLength
    );
}

#[test]
fn pad_exact_work_and_payload_boundaries() {
    let input = t(&[1.0, 2.0], &[2]);
    let exact = TensorLimits {
        max_steps: 8,
        max_vector_bytes: 32,
    };
    assert_eq!(
        pad_axis(&input, 0, 1, 1, 0.0, exact).unwrap(),
        t(&[0.0, 1.0, 2.0, 0.0], &[4])
    );
    assert_eq!(
        pad_axis(
            &input,
            0,
            1,
            1,
            0.0,
            TensorLimits {
                max_steps: 7,
                ..exact
            },
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        pad_axis(
            &input,
            0,
            1,
            1,
            0.0,
            TensorLimits {
                max_vector_bytes: 31,
                ..exact
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn repeat_vector_semantics_are_elementwise_not_whole_tensor_tiling() {
    let input = t(&[1.0, 2.0, 3.0], &[3]);
    assert_eq!(
        repeat_axis(&input, 0, 2, LIMITS).unwrap(),
        t(&[1.0, 1.0, 2.0, 2.0, 3.0, 3.0], &[6])
    );
}

#[test]
fn repeat_rows_and_columns_match_independent_reference() {
    let source = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let input = t(&source, &[2, 3]);
    for axis in 0..2 {
        for repeats in 0..4 {
            let (expected, shape) = reference_repeat(&source, &[2, 3], axis, repeats);
            assert_eq!(
                repeat_axis(&input, axis, repeats, LIMITS).unwrap(),
                t(&expected, &shape)
            );
        }
    }
}

#[test]
fn repeat_rank_three_middle_axis_is_group_local() {
    let source: Vec<f64> = (1..=12).map(f64::from).collect();
    let input = t(&source, &[2, 2, 3]);
    let (expected, shape) = reference_repeat(&source, &[2, 2, 3], 1, 3);
    assert_eq!(
        repeat_axis(&input, 1, 3, LIMITS).unwrap(),
        t(&expected, &shape)
    );
}

#[test]
fn repeat_zero_erases_the_selected_axis() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert_eq!(repeat_axis(&input, 0, 0, LIMITS).unwrap(), t(&[], &[0, 2]));
    assert_eq!(repeat_axis(&input, 1, 0, LIMITS).unwrap(), t(&[], &[2, 0]));
}

#[test]
fn repeat_one_shares_immutable_storage() {
    let input = t(&[1.0, 2.0, 3.0], &[3]);
    let result = repeat_axis(
        &input,
        0,
        1,
        TensorLimits {
            max_steps: 1,
            max_vector_bytes: 0,
        },
    )
    .unwrap();
    assert_eq!(result, input);
    assert!(std::ptr::eq(
        result.as_vector().as_slice().as_ptr(),
        input.as_vector().as_slice().as_ptr(),
    ));
}

#[test]
fn repeat_backward_sums_each_duplicate_group() {
    let upstream = t(&[1.0, 2.0, 3.0, 10.0, 20.0, 30.0], &[6]);
    assert_eq!(
        repeat_axis_backward(&[2], 0, 3, &upstream, LIMITS).unwrap(),
        t(&[6.0, 60.0], &[2])
    );
}

#[test]
fn repeat_backward_uses_compensated_summation() {
    let upstream = t(&[1e16, 1.0, -1e16, 1e16, 3.0, -1e16], &[6]);
    assert_eq!(
        repeat_axis_backward(&[2], 0, 3, &upstream, LIMITS).unwrap(),
        t(&[1.0, 3.0], &[2])
    );
}

#[test]
fn zero_repeat_has_zero_gradient_for_every_original_cell() {
    let upstream = t(&[], &[0, 3]);
    assert_eq!(
        repeat_axis_backward(&[2, 3], 0, 0, &upstream, LIMITS).unwrap(),
        t(&[0.0; 6], &[2, 3])
    );
}

#[test]
fn repeat_backward_rejects_wrong_shape_and_axis() {
    let upstream = t(&[1.0, 2.0, 3.0, 4.0], &[4]);
    assert_eq!(
        repeat_axis_backward(&[2], 0, 3, &upstream, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        repeat_axis_backward(&[2], 1, 2, &upstream, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn repeat_satisfies_adjoint_identity_for_small_rectangles() {
    for rows in 0..5 {
        for cols in 0..5 {
            let source: Vec<f64> = (0..rows * cols).map(|i| (i % 7) as f64 - 3.0).collect();
            let input = t(&source, &[rows, cols]);
            for axis in 0..2 {
                for repeats in 0..4 {
                    let repeated = repeat_axis(&input, axis, repeats, LIMITS).unwrap();
                    let g = t(
                        &(0..repeated.len())
                            .map(|i| (i % 5) as f64 - 2.0)
                            .collect::<Vec<_>>(),
                        repeated.shape(),
                    );
                    let backward =
                        repeat_axis_backward(input.shape(), axis, repeats, &g, LIMITS).unwrap();
                    assert_eq!(dot(&repeated, &g), dot(&input, &backward));
                }
            }
        }
    }
}

#[test]
fn repeat_shape_overflow_is_rejected_before_work() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let input = t(&[1.0; 256], &[256]);
    assert_eq!(
        repeat_axis(&input, 0, 257, zero).unwrap_err().kind,
        Kind::VectorLength
    );
    let input = t(&[], &[0, MAX_VECTOR_LENGTH]);
    assert_eq!(
        repeat_axis(&input, 0, MAX_VECTOR_LENGTH, zero).unwrap(),
        t(&[], &[0, MAX_VECTOR_LENGTH])
    );
}

#[test]
fn repeat_exact_budget_boundaries() {
    let input = t(&[1.0, 2.0], &[2]);
    let exact = TensorLimits {
        max_steps: 12,
        max_vector_bytes: 48,
    };
    repeat_axis(&input, 0, 3, exact).unwrap();
    assert_eq!(
        repeat_axis(
            &input,
            0,
            3,
            TensorLimits {
                max_steps: 11,
                ..exact
            },
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        repeat_axis(
            &input,
            0,
            3,
            TensorLimits {
                max_vector_bytes: 47,
                ..exact
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn roll_positive_negative_and_large_shifts_match_reference() {
    let source = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let input = t(&source, &[2, 3]);
    for axis in 0..2 {
        for shift in [-100, -7, -3, -1, 0, 1, 2, 3, 7, 100] {
            let expected = reference_roll(&source, &[2, 3], axis, shift);
            assert_eq!(
                values(&roll_axis(&input, axis, shift, LIMITS).unwrap()),
                expected
            );
        }
    }
}

#[test]
fn roll_rank_three_axis_slices_remain_contiguous() {
    let source: Vec<f64> = (1..=24).map(f64::from).collect();
    let input = t(&source, &[2, 3, 4]);
    for axis in 0..3 {
        for shift in [-4, -1, 1, 5] {
            assert_eq!(
                values(&roll_axis(&input, axis, shift, LIMITS).unwrap()),
                reference_roll(&source, &[2, 3, 4], axis, shift),
            );
        }
    }
}

#[test]
fn roll_zero_and_full_period_share_existing_storage() {
    let input = t(&[1.0, 2.0, 3.0], &[3]);
    for shift in [0, 3, -3, 3000, -3000] {
        let result = roll_axis(
            &input,
            0,
            shift,
            TensorLimits {
                max_steps: 1,
                max_vector_bytes: 0,
            },
        )
        .unwrap();
        assert_eq!(result, input);
        assert!(std::ptr::eq(
            result.as_vector().as_slice().as_ptr(),
            input.as_vector().as_slice().as_ptr(),
        ));
    }
}

#[test]
fn roll_handles_i64_extremes_without_overflow() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]);
    for shift in [i64::MIN, i64::MAX] {
        let result = roll_axis(&input, 0, shift, LIMITS).unwrap();
        assert_eq!(
            values(&result),
            reference_roll(&values(&input), &[5], 0, shift)
        );
        assert_eq!(
            roll_axis_backward(input.shape(), 0, shift, &result, LIMITS).unwrap(),
            input
        );
    }
}

#[test]
fn roll_backward_is_the_inverse_permutation() {
    let input = t(&(1..=12).map(f64::from).collect::<Vec<_>>(), &[2, 3, 2]);
    for axis in 0..3 {
        for shift in -8..=8 {
            let rolled = roll_axis(&input, axis, shift, LIMITS).unwrap();
            let restored = roll_axis_backward(input.shape(), axis, shift, &rolled, LIMITS).unwrap();
            assert_eq!(restored, input);
        }
    }
}

#[test]
fn roll_satisfies_adjoint_identity_for_all_small_shapes() {
    for x in 0..4 {
        for y in 0..4 {
            for z in 0..4 {
                let shape = [x, y, z];
                let source: Vec<f64> = (0..x * y * z).map(|i| (i % 13) as f64 - 6.0).collect();
                let a = t(&source, &shape);
                let g = t(
                    &(0..a.len())
                        .map(|i| (i % 7) as f64 - 3.0)
                        .collect::<Vec<_>>(),
                    &shape,
                );
                for axis in 0..3 {
                    for shift in [-5, -1, 0, 1, 6] {
                        let forward = roll_axis(&a, axis, shift, LIMITS).unwrap();
                        let backward = roll_axis_backward(&shape, axis, shift, &g, LIMITS).unwrap();
                        assert_eq!(dot(&forward, &g), dot(&a, &backward));
                    }
                }
            }
        }
    }
}

#[test]
fn roll_empty_and_singleton_axes_are_allocation_free() {
    let zero = TensorLimits {
        max_steps: 1,
        max_vector_bytes: 0,
    };
    for input in [t(&[], &[0, 4]), t(&[], &[3, 0]), t(&[1.0, 2.0], &[1, 2])] {
        for axis in 0..input.rank() {
            if input.shape()[axis] <= 1 || input.is_empty() {
                assert_eq!(roll_axis(&input, axis, 123, zero).unwrap(), input);
            }
        }
    }
}

#[test]
fn roll_wrong_axis_and_backward_shape_fail_before_budget() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let input = t(&[1.0, 2.0], &[2]);
    assert_eq!(
        roll_axis(&input, 1, 1, zero).unwrap_err().kind,
        Kind::VectorLength
    );
    assert_eq!(
        roll_axis_backward(&[3], 0, 1, &input, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn roll_exact_budget_for_nonidentity_permutation() {
    let input = t(&[1.0, 2.0, 3.0], &[3]);
    let exact = TensorLimits {
        max_steps: 6,
        max_vector_bytes: 24,
    };
    assert_eq!(
        roll_axis(&input, 0, 1, exact).unwrap(),
        t(&[3.0, 1.0, 2.0], &[3])
    );
    assert_eq!(
        roll_axis(
            &input,
            0,
            1,
            TensorLimits {
                max_steps: 5,
                ..exact
            },
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        roll_axis(
            &input,
            0,
            1,
            TensorLimits {
                max_vector_bytes: 23,
                ..exact
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn shape_transforms_support_window_backed_tensors() {
    let backing = NumericVector::new(&[99.0, 1.0, 2.0, 3.0, 4.0, 99.0]).unwrap();
    let visible = backing.window(1, 4).unwrap();
    let input = NumericTensor::from_vector(visible, &[2, 2]).unwrap();
    assert_eq!(
        pad_axis(&input, 1, 1, 0, 0.0, LIMITS).unwrap(),
        t(&[0.0, 1.0, 2.0, 0.0, 3.0, 4.0], &[2, 3])
    );
    assert_eq!(
        repeat_axis(&input, 0, 2, LIMITS).unwrap(),
        t(&[1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0], &[4, 2])
    );
    assert_eq!(
        roll_axis(&input, 1, 1, LIMITS).unwrap(),
        t(&[2.0, 1.0, 4.0, 3.0], &[2, 2])
    );
    assert_eq!(
        backing,
        NumericVector::new(&[99.0, 1.0, 2.0, 3.0, 4.0, 99.0]).unwrap()
    );
}

#[test]
fn shape_transforms_preserve_maximum_rank() {
    let mut shape = [1; MAX_TENSOR_RANK];
    shape[MAX_TENSOR_RANK - 1] = 2;
    let input = t(&[1.0, 2.0], &shape);
    let padded = pad_axis(&input, 0, 1, 1, 0.0, LIMITS).unwrap();
    assert_eq!(padded.rank(), MAX_TENSOR_RANK);
    assert_eq!(padded.shape()[0], 3);
    let repeated = repeat_axis(&input, MAX_TENSOR_RANK - 1, 2, LIMITS).unwrap();
    assert_eq!(repeated.rank(), MAX_TENSOR_RANK);
    assert_eq!(repeated.shape()[MAX_TENSOR_RANK - 1], 4);
    let rolled = roll_axis(&repeated, MAX_TENSOR_RANK - 1, 1, LIMITS).unwrap();
    assert_eq!(rolled.rank(), MAX_TENSOR_RANK);
}

#[test]
fn maximum_cell_count_is_supported_without_hidden_intermediate() {
    let input = t(&vec![1.0; 256], &[256, 1]);
    let repeated = repeat_axis(&input, 1, 256, LIMITS).unwrap();
    assert_eq!(repeated.len(), MAX_VECTOR_LENGTH);
    assert_eq!(repeated.shape(), &[256, 256]);
    assert!(repeated.cells().iter().all(|cell| cell.get() == 1.0));
}

#[test]
fn combined_pad_repeat_roll_pipeline_has_manual_reverse_pass() {
    let x = t(&[1.0, -2.0, 3.0], &[3]);
    let padded = pad_axis(&x, 0, 1, 2, 0.0, LIMITS).unwrap();
    let repeated = repeat_axis(&padded, 0, 2, LIMITS).unwrap();
    let rolled = roll_axis(&repeated, 0, 3, LIMITS).unwrap();
    let g = t(
        &(0..rolled.len())
            .map(|i| (i % 5) as f64 - 2.0)
            .collect::<Vec<_>>(),
        rolled.shape(),
    );

    let d_repeated = roll_axis_backward(repeated.shape(), 0, 3, &g, LIMITS).unwrap();
    let d_padded = repeat_axis_backward(padded.shape(), 0, 2, &d_repeated, LIMITS).unwrap();
    let d_x = pad_axis_backward(x.shape(), 0, 1, 2, &d_padded, LIMITS).unwrap();
    assert_eq!(dot(&rolled, &g), dot(&x, &d_x));
}

#[test]
fn repeated_transform_calls_leave_all_input_snapshots_unchanged() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let snapshot = input.clone();
    for _ in 0..20 {
        let a = pad_axis(&input, 0, 1, 1, -1.0, LIMITS).unwrap();
        let b = repeat_axis(&input, 1, 2, LIMITS).unwrap();
        let c = roll_axis(&input, 0, 1, LIMITS).unwrap();
        assert_ne!(a.shape(), input.shape());
        assert_ne!(b.shape(), input.shape());
        assert_eq!(c.shape(), input.shape());
    }
    assert_eq!(input, snapshot);
}

#[test]
fn pad_backward_contiguous_crops_share_only_visible_storage() {
    let zero_payload = TensorLimits {
        max_steps: 1,
        max_vector_bytes: 0,
    };
    let storage = scarp::value::NumericVector::new(&[
        100.0, 101.0, 90.0, 91.0, -0.0, 40.0, 50.0, 60.0, 92.0, 93.0, 102.0,
    ])
    .unwrap();
    let upstream = NumericTensor::from_vector(storage.window(2, 8).unwrap(), &[1, 4, 2]).unwrap();
    let gradient = pad_axis_backward(&[1, 2, 2], 1, 1, 1, &upstream, zero_payload).unwrap();
    assert_eq!(gradient.shape(), &[1, 2, 2]);
    assert_eq!(gradient.cells().as_ptr(), upstream.cells()[2..].as_ptr());
    let bits: Vec<_> = gradient
        .cells()
        .iter()
        .map(|cell| cell.get().to_bits())
        .collect();
    assert_eq!(bits, [-0.0_f64, 40.0, 50.0, 60.0].map(f64::to_bits));
    assert_eq!(
        pad_axis_backward(
            &[1, 2, 2],
            1,
            1,
            1,
            &upstream,
            TensorLimits {
                max_steps: 0,
                ..zero_payload
            },
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit,
    );
}

#[test]
fn pad_backward_strided_crop_keeps_copy_budget_and_group_order() {
    let upstream = t(&[70.0, 1.0, 2.0, 80.0, 3.0, 4.0], &[2, 3]);
    let limits = TensorLimits {
        max_steps: 8,
        max_vector_bytes: 32,
    };
    let output = pad_axis_backward(&[2, 2], 1, 1, 0, &upstream, limits).unwrap();
    assert_eq!(output, t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));
    assert_ne!(output.cells().as_ptr(), upstream.cells()[1..].as_ptr());
    assert_eq!(
        pad_axis_backward(
            &[2, 2],
            1,
            1,
            0,
            &upstream,
            TensorLimits {
                max_vector_bytes: 31,
                ..limits
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget,
    );
}

#[test]
fn wide_roll_uses_full_slices_for_nonleading_axes_and_extreme_signed_shifts() {
    // Take a visible subwindow so accidentally using the backing origin
    // cannot look like a correct rolling result.
    let width = 256;
    let shape = [4, 32, width];
    let count = shape.iter().product();
    let values: Vec<_> = (0..count + 11).map(|i| i as f64).collect();
    let backing = NumericVector::new(&values).unwrap();
    let source = NumericTensor::from_vector(backing.window(3, count).unwrap(), &shape).unwrap();
    let exact = TensorLimits {
        max_steps: (count * 2) as u64,
        max_vector_bytes: count * 8,
    };

    for axis in 0..shape.len() {
        for shift in [i64::MIN, i64::MIN + 1, -97, -1, 0, 1, 47, i64::MAX] {
            let result = roll_axis(&source, axis, shift, exact).unwrap();
            assert_eq!(result.shape(), shape);
            let modulus = shape[axis] as i128;
            for first in 0..shape[0] {
                for middle in 0..shape[1] {
                    for last in 0..shape[2] {
                        let dst = [first, middle, last];
                        let mut src = dst;
                        src[axis] =
                            (dst[axis] as i128 - i128::from(shift)).rem_euclid(modulus) as usize;
                        let expected = source.get(&src).unwrap();
                        assert_eq!(result.get(&dst), Some(expected));
                    }
                }
            }
            assert_eq!(
                roll_axis_backward(&shape, axis, shift, &result, exact).unwrap(),
                source
            );
        }
    }
    assert_eq!(
        roll_axis(
            &source,
            1,
            -1,
            TensorLimits {
                max_steps: exact.max_steps - 1,
                ..exact
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        roll_axis(
            &source,
            1,
            -1,
            TensorLimits {
                max_vector_bytes: exact.max_vector_bytes - 1,
                ..exact
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn repeat_axis_fill_preserves_binary_cells_and_slice_boundaries() {
    let payload = [
        f64::MAX,
        f64::MIN,
        f64::from_bits(1),
        -f64::from_bits(1),
        0.0,
        -0.0,
        2.75,
        -4.25,
        17.0,
        -37.0,
    ];
    for shape in [[1, 2, 1], [2, 2, 4], [3, 1, 6], [2, 3, 1]] {
        let count = shape.iter().product();
        let storage: Vec<_> = (0..count + 7).map(|i| payload[i % payload.len()]).collect();
        let vector = NumericVector::new(&storage)
            .unwrap()
            .window(4, count)
            .unwrap();
        let input = NumericTensor::from_vector(vector, &shape).unwrap();
        for axis in 0..shape.len() {
            for repeats in [2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65] {
                let result = repeat_axis(&input, axis, repeats, LIMITS).unwrap();
                let mut expected_shape = shape;
                expected_shape[axis] *= repeats;
                assert_eq!(result.shape(), expected_shape);
                for first in 0..expected_shape[0] {
                    for middle in 0..expected_shape[1] {
                        for last in 0..expected_shape[2] {
                            let dst = [first, middle, last];
                            let mut src = dst;
                            src[axis] /= repeats;
                            assert_eq!(
                                result.get(&dst).unwrap().get().to_bits(),
                                input.get(&src).unwrap().get().to_bits(),
                                "{shape:?}, axis={axis}, repeats={repeats}, dst={dst:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn repeat_exact_limit_uses_only_the_reserved_output_payload_and_budget() {
    let count = MAX_VECTOR_LENGTH;
    let budget = TensorLimits {
        max_steps: (count * 2) as u64,
        max_vector_bytes: count * 8,
    };
    let scalar_rows = t(&[f64::MAX, -0.0], &[2, 1]);
    let wide_rows = t(&[-0.0, 1.0, 2.0, 3.0], &[1, 4]);
    let filled = repeat_axis(&scalar_rows, 0, count / 2, budget).unwrap();
    assert_eq!(filled.shape(), &[count, 1]);
    assert!(filled.cells()[..count / 2]
        .iter()
        .all(|value| value.get() == f64::MAX));
    assert!(filled.cells()[count / 2..]
        .iter()
        .all(|value| value.get().to_bits() == (-0.0_f64).to_bits()));
    let tiled = repeat_axis(&wide_rows, 0, count / 4, budget).unwrap();
    assert_eq!(tiled.shape(), &[count / 4, 4]);
    assert!(tiled.cells().chunks_exact(4).all(|row| row
        .iter()
        .zip(wide_rows.cells())
        .all(|(a, b)| a.get().to_bits() == b.get().to_bits())));
    assert_eq!(
        repeat_axis(
            &wide_rows,
            0,
            count / 4,
            TensorLimits {
                max_vector_bytes: count * 8 - 1,
                ..budget
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget,
    );
    assert_eq!(
        repeat_axis(
            &wide_rows,
            0,
            count / 4,
            TensorLimits {
                max_steps: budget.max_steps - 1,
                ..budget
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit,
    );
}
