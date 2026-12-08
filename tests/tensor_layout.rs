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
fn empty_inner_axis_does_not_walk_cartesian_selection_and_work_counts_validation() {
    let x = t(&[], &[65_536, 1, 0]);
    let indices = vec![0; 65_536];
    let y = take_axis(&x, 1, &indices, LIMITS).unwrap();
    assert_eq!(y.shape(), &[65_536, 65_536, 0]);
    assert!(y.is_empty());
    let back = take_axis_backward(x.shape(), 1, &indices, &y, LIMITS).unwrap();
    assert_eq!(back, x);
    let one_short = TensorLimits {
        max_steps: 65_535,
        ..LIMITS
    };
    let err = take_axis_backward(x.shape(), 1, &indices, &y, one_short).unwrap_err();
    assert_eq!(err.kind, Kind::ExecutionLimit);
}
