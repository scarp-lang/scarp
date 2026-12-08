use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        layout::{
            diagonal, diagonal_backward, pad_axis, pad_axis_backward, repeat_axis,
            repeat_axis_backward, take_axis, take_axis_backward, trace, trace_backward,
        },
        TensorLimits,
    },
    value::{NumericTensor, NumericVector},
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 4_000_000,
    max_vector_bytes: 2_000_000,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn dot(a: &NumericTensor, b: &NumericTensor) -> f64 {
    a.cells()
        .iter()
        .zip(b.cells())
        .map(|(x, y)| x.get() * y.get())
        .sum()
}

#[test]
fn take_axis_supports_reordering_repetition_and_empty_selection() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    assert_eq!(
        take_axis(&input, 1, &[2, 0, 2], LIMITS).unwrap(),
        t(&[3.0, 1.0, 3.0, 6.0, 4.0, 6.0], &[2, 3])
    );
    assert_eq!(
        take_axis(&input, 0, &[1, 0], LIMITS).unwrap(),
        t(&[4.0, 5.0, 6.0, 1.0, 2.0, 3.0], &[2, 3])
    );
    assert_eq!(take_axis(&input, 1, &[], LIMITS).unwrap(), t(&[], &[2, 0]));
}

#[test]
fn take_backward_scatter_adds_repeated_indices() {
    let upstream = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    assert_eq!(
        take_axis_backward(&[2, 3], 1, &[2, 0, 2], &upstream, LIMITS).unwrap(),
        t(&[2.0, 0.0, 4.0, 5.0, 0.0, 10.0], &[2, 3])
    );
}

#[test]
fn take_forward_and_backward_are_adjoint() {
    let x = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let y = t(&[0.5, -1.0, 2.0, 3.0, -2.0, 0.25], &[2, 3]);
    let indices = [2, 0, 2];
    let forward = take_axis(&x, 1, &indices, LIMITS).unwrap();
    let backward = take_axis_backward(x.shape(), 1, &indices, &y, LIMITS).unwrap();
    assert_eq!(dot(&forward, &y), dot(&x, &backward));
}

#[test]
fn take_rejects_invalid_indices_before_work() {
    let x = t(&[1.0, 2.0], &[2]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        take_axis(&x, 0, &[2], zero).unwrap_err().kind,
        Kind::VectorIndex
    );
    assert_eq!(
        take_axis(&x, 1, &[0], zero).unwrap_err().kind,
        Kind::VectorLength
    );
}

#[test]
fn padding_inserts_only_the_requested_axis_cells() {
    let x = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert_eq!(
        pad_axis(&x, 1, 1, 2, -1.0, LIMITS).unwrap(),
        t(
            &[-1.0, 1.0, 2.0, -1.0, -1.0, -1.0, 3.0, 4.0, -1.0, -1.0],
            &[2, 5]
        )
    );
    assert_eq!(
        pad_axis(&x, 0, 1, 1, 0.0, LIMITS).unwrap(),
        t(&[0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0], &[4, 2])
    );
}

#[test]
fn pad_backward_is_exact_crop_and_satisfies_adjoint_identity() {
    let x = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let upstream = t(
        &[0.5, 1.0, -2.0, 3.0, 0.25, -1.0, 2.0, 4.0, 0.75, 5.0],
        &[2, 5],
    );
    let backward = pad_axis_backward(x.shape(), 1, 1, 2, &upstream, LIMITS).unwrap();
    assert_eq!(backward, t(&[1.0, -2.0, 2.0, 4.0], &[2, 2]));
    let zero_padded = pad_axis(&x, 1, 1, 2, 0.0, LIMITS).unwrap();
    assert_eq!(dot(&zero_padded, &upstream), dot(&x, &backward));
}

#[test]
fn zero_padding_preserves_empty_shapes() {
    let x = t(&[], &[2, 0, 3]);
    assert_eq!(
        pad_axis(&x, 1, 1, 2, 7.0, LIMITS).unwrap(),
        t(&[7.0; 18], &[2, 3, 3])
    );
    assert_eq!(
        pad_axis(&x, 0, 2, 1, 7.0, LIMITS).unwrap(),
        t(&[], &[5, 0, 3])
    );
}

#[test]
fn repeat_axis_interleaves_each_selected_slice() {
    let x = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert_eq!(
        repeat_axis(&x, 1, 3, LIMITS).unwrap(),
        t(
            &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0],
            &[2, 6]
        )
    );
    assert_eq!(
        repeat_axis(&x, 0, 2, LIMITS).unwrap(),
        t(&[1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0], &[4, 2])
    );
    assert_eq!(repeat_axis(&x, 1, 0, LIMITS).unwrap(), t(&[], &[2, 0]));
}

#[test]
fn repeat_backward_sums_copies_and_is_adjoint() {
    let x = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let upstream = t(
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, -2.0, -3.0, 1.0, 1.0, 1.0,
        ],
        &[2, 6],
    );
    let backward = repeat_axis_backward(x.shape(), 1, 3, &upstream, LIMITS).unwrap();
    assert_eq!(backward, t(&[6.0, 15.0, -6.0, 3.0], &[2, 2]));
    assert_eq!(
        dot(&repeat_axis(&x, 1, 3, LIMITS).unwrap(), &upstream),
        dot(&x, &backward)
    );
}

#[test]
fn repeat_zero_has_zero_gradient() {
    let x = t(&[1.0, 2.0], &[2]);
    let upstream = t(&[], &[0]);
    assert_eq!(
        repeat_axis_backward(x.shape(), 0, 0, &upstream, LIMITS).unwrap(),
        t(&[0.0, 0.0], &[2])
    );
}

#[test]
fn diagonal_extracts_main_upper_and_lower_offsets() {
    let matrix = t(
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
        &[3, 4],
    );
    assert_eq!(
        diagonal(&matrix, 0, LIMITS).unwrap(),
        t(&[1.0, 6.0, 11.0], &[3])
    );
    assert_eq!(
        diagonal(&matrix, 1, LIMITS).unwrap(),
        t(&[2.0, 7.0, 12.0], &[3])
    );
    assert_eq!(diagonal(&matrix, 2, LIMITS).unwrap(), t(&[3.0, 8.0], &[2]));
    assert_eq!(
        diagonal(&matrix, -1, LIMITS).unwrap(),
        t(&[5.0, 10.0], &[2])
    );
    assert_eq!(diagonal(&matrix, 99, LIMITS).unwrap(), t(&[], &[0]));
}

#[test]
fn batched_diagonal_preserves_leading_dimensions() {
    let values: Vec<f64> = (1..=24).map(f64::from).collect();
    let x = t(&values, &[2, 3, 4]);
    assert_eq!(
        diagonal(&x, 0, LIMITS).unwrap(),
        t(&[1.0, 6.0, 11.0, 13.0, 18.0, 23.0], &[2, 3])
    );
}

#[test]
fn diagonal_backward_scatter_and_adjoint_identity() {
    let shape = [2, 3, 4];
    let upstream = t(&[1.0, -2.0, 3.0, 4.0, 5.0, -6.0], &[2, 3]);
    let gradient = diagonal_backward(&shape, 0, &upstream, LIMITS).unwrap();
    let expected = [
        1.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 5.0,
        0.0, 0.0, 0.0, 0.0, -6.0, 0.0,
    ];
    assert_eq!(gradient, t(&expected, &shape));
    let x = t(&(1..=24).map(f64::from).collect::<Vec<_>>(), &shape);
    assert_eq!(
        dot(&diagonal(&x, 0, LIMITS).unwrap(), &upstream),
        dot(&x, &gradient)
    );
}

#[test]
fn trace_is_compensated_and_preserves_batch_shape() {
    let x = t(&[1e16, 9.0, 2.0, 1.0, 3.0, -1e16], &[2, 3]);
    assert_eq!(trace(&x, 0, LIMITS).unwrap(), t(&[1e16 + 3.0], &[]));

    let batched = t(&[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0], &[2, 2, 2]);
    assert_eq!(trace(&batched, 0, LIMITS).unwrap(), t(&[5.0, 50.0], &[2]));
}

#[test]
fn trace_backward_fills_only_selected_diagonal() {
    assert_eq!(
        trace_backward(&[2, 3], 0, &t(&[2.0], &[]), LIMITS).unwrap(),
        t(&[2.0, 0.0, 0.0, 0.0, 2.0, 0.0], &[2, 3])
    );
    assert_eq!(
        trace_backward(&[2, 3], 1, &t(&[-1.0], &[]), LIMITS).unwrap(),
        t(&[0.0, -1.0, 0.0, 0.0, 0.0, -1.0], &[2, 3])
    );
}

#[test]
fn trace_and_backward_are_adjoint_for_offsets_and_batches() {
    let shape = [2, 3, 4];
    let x = t(&(0..24).map(|i| i as f64 - 8.0).collect::<Vec<_>>(), &shape);
    for offset in -4..=5 {
        let y = trace(&x, offset, LIMITS).unwrap();
        let upstream = t(&[0.5, -2.0], &[2]);
        let backward = trace_backward(&shape, offset, &upstream, LIMITS).unwrap();
        assert_eq!(dot(&y, &upstream), dot(&x, &backward));
    }
}

#[test]
fn diagonal_and_trace_reject_rank_one() {
    let x = t(&[1.0, 2.0], &[2]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(diagonal(&x, 0, zero).unwrap_err().kind, Kind::VectorLength);
    assert_eq!(trace(&x, 0, zero).unwrap_err().kind, Kind::VectorLength);
}

#[test]
fn backward_shape_mismatches_are_rejected_before_budget() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        take_axis_backward(&[2, 2], 1, &[0], &t(&[1.0], &[1]), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        pad_axis_backward(&[2], 0, 1, 1, &t(&[1.0], &[1]), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        repeat_axis_backward(&[2], 0, 2, &t(&[1.0], &[1]), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        diagonal_backward(&[2, 2], 0, &t(&[1.0], &[1]), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn visible_vector_window_is_respected_by_layout_kernels() {
    let storage = NumericVector::new(&[99.0, 1.0, 2.0, 3.0, 4.0, 99.0]).unwrap();
    let x = NumericTensor::from_vector(storage.window(1, 4).unwrap(), &[2, 2]).unwrap();
    assert_eq!(
        take_axis(&x, 0, &[1], LIMITS).unwrap(),
        t(&[3.0, 4.0], &[1, 2])
    );
    assert_eq!(diagonal(&x, 0, LIMITS).unwrap(), t(&[1.0, 4.0], &[2]));
    assert_eq!(trace(&x, 0, LIMITS).unwrap(), t(&[5.0], &[]));
}

#[test]
fn generated_take_and_repeat_adjoint_identities() {
    for rows in 1..5 {
        for columns in 1..5 {
            let values: Vec<f64> = (0..rows * columns).map(|i| i as f64 / 3.0 - 2.0).collect();
            let x = t(&values, &[rows, columns]);
            let indices: Vec<usize> = (0..columns).rev().chain(0..columns).collect();
            let taken = take_axis(&x, 1, &indices, LIMITS).unwrap();
            let gy = t(
                &(0..taken.len())
                    .map(|i| (i % 7) as f64 - 3.0)
                    .collect::<Vec<_>>(),
                taken.shape(),
            );
            let gx = take_axis_backward(x.shape(), 1, &indices, &gy, LIMITS).unwrap();
            let primal = dot(&taken, &gy);
            let adjoint = dot(&x, &gx);
            assert!((primal - adjoint).abs() <= 1e-12 * primal.abs().max(adjoint.abs()).max(1.0));

            let repeated = repeat_axis(&x, 1, 2, LIMITS).unwrap();
            let gy = t(
                &(0..repeated.len())
                    .map(|i| (i % 5) as f64 - 2.0)
                    .collect::<Vec<_>>(),
                repeated.shape(),
            );
            let gx = repeat_axis_backward(x.shape(), 1, 2, &gy, LIMITS).unwrap();
            let primal = dot(&repeated, &gy);
            let adjoint = dot(&x, &gx);
            assert!((primal - adjoint).abs() <= 1e-12 * primal.abs().max(adjoint.abs()).max(1.0));
        }
    }
}

#[test]
fn empty_layouts_do_not_require_bounded_products_of_unused_axes() {
    let high = scarp::value::MAX_VECTOR_LENGTH;
    let tiny_budget = TensorLimits {
        max_steps: 10,
        max_vector_bytes: 0,
    };
    let shape = [high, high, 0, high, high];
    let input = t(&[], &shape);
    for axis in [0, 1, 3, 4] {
        let mut selected_shape = shape;
        selected_shape[axis] = 2;
        let selected = take_axis(&input, axis, &[high - 1, 0], tiny_budget).unwrap();
        assert_eq!(selected.shape(), selected_shape);
        assert!(selected.is_empty());
        assert_eq!(
            take_axis_backward(&shape, axis, &[high - 1, 0], &selected, tiny_budget).unwrap(),
            input
        );
        assert_eq!(
            take_axis(&input, axis, &[high], tiny_budget)
                .unwrap_err()
                .kind,
            Kind::VectorIndex
        );
        assert_eq!(repeat_axis(&input, axis, 1, tiny_budget).unwrap(), input);
        assert_eq!(
            repeat_axis_backward(&shape, axis, 1, &input, tiny_budget).unwrap(),
            input
        );
        assert_eq!(
            pad_axis(&input, axis, 0, 0, 1.0, tiny_budget).unwrap(),
            input
        );
        assert_eq!(
            pad_axis_backward(&shape, axis, 0, 0, &input, tiny_budget).unwrap(),
            input
        );
    }
    let empty = diagonal(&t(&[], &[high, high, 0, 2]), 0, tiny_budget).unwrap();
    assert_eq!(empty.shape(), &[high, high, 0]);
    assert_eq!(
        diagonal_backward(&[high, high, 0, 2], 0, &empty, tiny_budget)
            .unwrap()
            .shape(),
        &[high, high, 0, 2]
    );
    let empty = trace(&t(&[], &[high, high, 0, high, high]), 0, tiny_budget).unwrap();
    assert_eq!(empty.shape(), &[high, high, 0]);
    assert_eq!(
        trace_backward(&shape, 0, &empty, tiny_budget).unwrap(),
        input
    );
}

#[test]
fn layout_backward_rejects_out_of_bounds_rank_without_panicking() {
    let overrank = [0; scarp::value::MAX_TENSOR_RANK + 1];
    let empty = t(&[], &[0]);
    for error in [
        take_axis_backward(&overrank, 0, &[], &empty, LIMITS).unwrap_err(),
        pad_axis_backward(&overrank, 0, 0, 0, &empty, LIMITS).unwrap_err(),
        repeat_axis_backward(&overrank, 0, 1, &empty, LIMITS).unwrap_err(),
        diagonal_backward(&overrank, 0, &empty, LIMITS).unwrap_err(),
        trace_backward(&overrank, 0, &empty, LIMITS).unwrap_err(),
    ] {
        assert_eq!(error.kind, Kind::VectorLength);
    }
}

#[test]
fn zero_cell_work_stays_bounded_but_shape_changes_still_validate() {
    let limits = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let empty = t(&[], &[256, 256, 0]);
    // There are no cells, even though a nested copy loop could run 16M times.
    let expanded = repeat_axis(&empty, 1, 256, limits).unwrap();
    assert_eq!(expanded.shape(), &[256, 65536, 0]);
    assert!(expanded.is_empty());
    assert_eq!(
        repeat_axis_backward(empty.shape(), 1, 256, &expanded, limits).unwrap(),
        empty
    );
    assert_eq!(
        repeat_axis(&empty, 1, 257, limits).unwrap_err().kind,
        Kind::VectorLength
    );
    assert_eq!(
        pad_axis(&empty, 1, 1, 0, f64::INFINITY, limits)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );

    // Padding the only empty axis makes it nonempty, so the output must
    // still be metered and the original cells have an empty gradient.
    let empty = t(&[], &[3, 0, 2]);
    let filled = pad_axis(&empty, 1, 1, 2, -4.0, LIMITS).unwrap();
    assert_eq!(filled, t(&[-4.0; 18], &[3, 3, 2]));
    assert_eq!(
        pad_axis_backward(empty.shape(), 1, 1, 2, &filled, limits).unwrap(),
        empty
    );
}

#[test]
fn gather_vjp_retains_finite_cancellation_after_intermediate_overflow() {
    let max = f64::MAX;
    let tiny = f64::from_bits(1);
    let indices = [2, 0, 2, 2, 0, 2];
    let window = NumericVector::new(&[
        -1.0, -1.0, max, -max, 7.0, 8.0, max, -max, tiny, -tiny, 2.0, 3.0, -max, max, -max, max,
        -5.0, 1.0, -max, max, -tiny, tiny, 11.0, -2.0, max, -max, 1.0, 1.0,
    ])
    .unwrap()
    .window(2, 24)
    .unwrap();
    let g = NumericTensor::from_vector(window, &[2, 6, 2]).unwrap();
    let result = take_axis_backward(&[2, 3, 2], 1, &indices, &g, LIMITS).unwrap();
    assert_eq!(
        result,
        t(
            &[9.0, 11.0, 0.0, 0.0, max, -max, 6.0, -1.0, 0.0, 0.0, -max, max],
            &[2, 3, 2]
        )
    );

    // After large opposite terms cancel, preserve a binary64 subnormal,
    // both when the fast compensated pass succeeds and when it overflows.
    for terms in [
        [max, tiny, -max, 0.0, -0.0],
        [max, max, tiny, -max, -max],
        [max, max, -max, -max, tiny],
        [-max, tiny, -max, max, max],
    ] {
        let result = take_axis_backward(&[1], 0, &[0; 5], &t(&terms, &[5]), LIMITS).unwrap();
        assert_eq!(result.cells()[0].get().to_bits(), 1, "{terms:?}");
    }
}

#[test]
fn gather_vjp_distinguishes_overflow_from_budget_exhaustion() {
    let max = f64::MAX;
    let g = t(&[max, max, -max], &[3]);
    let fallback_disabled = TensorLimits {
        max_steps: 13,
        ..LIMITS
    };
    assert_eq!(
        take_axis_backward(&[1], 0, &[0; 3], &g, fallback_disabled)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    let genuine_overflow = t(&[max, max], &[2]);
    assert_eq!(
        take_axis_backward(&[1], 0, &[0; 2], &genuine_overflow, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
    let distinct = t(&[max, -max, 1.0], &[3]);
    let exact_budget = TensorLimits {
        max_steps: 16,
        max_vector_bytes: 32,
    };
    assert_eq!(
        take_axis_backward(&[4], 0, &[2, 0, 3], &distinct, exact_budget).unwrap(),
        t(&[-max, 0.0, max, 1.0], &[4])
    );
}

#[test]
fn gather_vjp_matches_independent_integer_scatter_oracle() {
    for extent in [1, 2, 7, 21] {
        for outer in [1, 2, 3] {
            for inner in [1, 2, 5] {
                for family in 0_usize..21 {
                    let selected: Vec<_> = (0..18)
                        .map(|slot| (slot * (family + 1) + slot / 2 + family) % extent)
                        .collect();
                    let values: Vec<_> = (0..outer * selected.len() * inner)
                        .map(|cell| (cell * 23 + family * 13) as i32 % 77 - 38)
                        .collect();
                    let mut reference = Vec::new();
                    for plane in 0..outer {
                        for target in 0..extent {
                            for lane in 0..inner {
                                let value: i32 = selected
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, id)| **id == target)
                                    .map(|(slot, _)| {
                                        values[(plane * selected.len() + slot) * inner + lane]
                                    })
                                    .sum();
                                reference.push(f64::from(value));
                            }
                        }
                    }
                    let upstream = t(
                        &values.into_iter().map(f64::from).collect::<Vec<_>>(),
                        &[outer, selected.len(), inner],
                    );
                    let original = [outer, extent, inner];
                    let actual =
                        take_axis_backward(&original, 1, &selected, &upstream, LIMITS).unwrap();
                    assert_eq!(
                        actual,
                        t(&reference, &original),
                        "extent={extent}; outer={outer}; inner={inner}; family={family}"
                    );
                }
            }
        }
    }
}

#[test]
fn gather_vjp_keeps_zero_initialization_for_singletons_and_unselected_slots() {
    for (ids, values) in [
        (vec![1], vec![-0.0]),
        (vec![1, 2], vec![-0.0, -0.0]),
        (vec![0, 0, 1], vec![2.0, -2.0, -0.0]),
    ] {
        let g = t(&values, &[values.len()]);
        let result = take_axis_backward(&[3], 0, &ids, &g, LIMITS).unwrap();
        assert_eq!(
            result
                .cells()
                .iter()
                .map(|cell| cell.get().to_bits())
                .collect::<Vec<_>>(),
            [0; 3]
        );
    }
}

#[test]
fn gather_forward_reuses_contiguous_visible_windows() {
    let backing = NumericVector::new(&(0..28).map(f64::from).collect::<Vec<_>>()).unwrap();
    let input = NumericTensor::from_vector(backing.window(2, 24).unwrap(), &[1, 6, 4]).unwrap();
    let limits = TensorLimits {
        max_steps: 3,
        max_vector_bytes: 0,
    };
    let gathered = take_axis(&input, 1, &[2, 3, 4], limits).unwrap();
    assert_eq!(gathered.shape(), &[1, 3, 4]);
    assert_eq!(gathered.cells(), &input.cells()[8..20]);
    assert_eq!(gathered.cells().as_ptr(), input.cells()[8..20].as_ptr());
    assert_eq!(
        take_axis(
            &input,
            1,
            &[2, 3, 4],
            TensorLimits {
                max_steps: 2,
                ..limits
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    let budget_free = TensorLimits {
        max_steps: 0,
        ..limits
    };
    assert!(take_axis(&input, 1, &[], budget_free).unwrap().is_empty());
    assert_eq!(
        take_axis(&input, 1, &[2, 3, 6], budget_free)
            .unwrap_err()
            .kind,
        Kind::VectorIndex
    );
}

#[test]
fn gather_forward_shares_nonleading_identity_but_copies_disjoint_slabs() {
    let input = t(&(0..24).map(f64::from).collect::<Vec<_>>(), &[2, 6, 2]);
    let no_copy = TensorLimits {
        max_steps: 100,
        max_vector_bytes: 0,
    };
    let identity = take_axis(&input, 1, &[0, 1, 2, 3, 4, 5], no_copy).unwrap();
    assert_eq!(identity, input);
    assert_eq!(identity.cells().as_ptr(), input.cells().as_ptr());

    for ids in [&[1, 2, 3][..], &[2, 2, 3], &[3, 2, 1], &[1, 3, 5]] {
        assert_eq!(
            take_axis(&input, 1, ids, no_copy).unwrap_err().kind,
            Kind::VectorBudget
        );
        let gathered = take_axis(&input, 1, ids, LIMITS).unwrap();
        let expected: Vec<_> = (0..2)
            .flat_map(|plane| {
                ids.iter()
                    .flat_map(move |id| [plane * 12 + id * 2, plane * 12 + id * 2 + 1])
            })
            .map(|index| index as f64)
            .collect();
        assert_eq!(gathered, t(&expected, &[2, 3, 2]));
    }
    // The same subset of the leading axis is one contiguous slab.
    let leading = take_axis(&input, 0, &[1], no_copy).unwrap();
    assert_eq!(leading.shape(), &[1, 6, 2]);
    assert_eq!(leading.cells().as_ptr(), input.cells()[12..].as_ptr());
}

#[test]
fn every_contiguous_gather_window_matches_independent_coordinates() {
    for shape in [[1, 1, 4], [1, 4, 5], [2, 2, 4], [3, 1, 5]] {
        let n = shape.iter().product::<usize>();
        let input = t(&(0..n).map(|cell| cell as f64).collect::<Vec<_>>(), &shape);
        for axis in 0..3 {
            for start in 0..shape[axis] {
                for end in start + 1..=shape[axis] {
                    let selected: Vec<_> = (start..end).collect();
                    let actual = take_axis(&input, axis, &selected, LIMITS).unwrap();
                    let mut expected = Vec::new();
                    for first in 0..shape[0] {
                        for second in 0..shape[1] {
                            for third in 0..shape[2] {
                                if (start..end).contains(&[first, second, third][axis]) {
                                    expected.push(
                                        ((first * shape[1] + second) * shape[2] + third) as f64,
                                    );
                                }
                            }
                        }
                    }
                    let mut output_shape = shape;
                    output_shape[axis] = selected.len();
                    assert_eq!(actual, t(&expected, &output_shape));
                }
            }
        }
    }
}
