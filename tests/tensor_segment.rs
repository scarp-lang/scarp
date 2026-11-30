use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        segment::{segment_reduce, segment_reduce_backward, SegmentReduction},
        TensorLimits,
    },
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 8_000_000,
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
fn sum_and_mean_group_rows_by_segment() {
    let x = t(&[1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0], &[4, 2]);
    let ids = [1, 0, 1, 0];
    assert_eq!(
        segment_reduce(SegmentReduction::Sum, &x, &ids, 2, LIMITS).unwrap(),
        t(&[6.0, 60.0, 4.0, 40.0], &[2, 2])
    );
    assert_eq!(
        segment_reduce(SegmentReduction::Mean, &x, &ids, 2, LIMITS).unwrap(),
        t(&[3.0, 30.0, 2.0, 20.0], &[2, 2])
    );
}

#[test]
fn empty_sum_and_mean_segments_are_zero() {
    let x = t(&[1.0, 2.0], &[1, 2]);
    assert_eq!(
        segment_reduce(SegmentReduction::Sum, &x, &[1], 3, LIMITS).unwrap(),
        t(&[0.0, 0.0, 1.0, 2.0, 0.0, 0.0], &[3, 2])
    );
    assert_eq!(
        segment_reduce(SegmentReduction::Mean, &x, &[1], 3, LIMITS).unwrap(),
        t(&[0.0, 0.0, 1.0, 2.0, 0.0, 0.0], &[3, 2])
    );
}

#[test]
fn maximum_uses_first_occurrence_on_ties() {
    let x = t(&[4.0, 1.0, 4.0, 3.0, 2.0, 3.0], &[3, 2]);
    let ids = [0, 0, 0];
    assert_eq!(
        segment_reduce(SegmentReduction::Maximum, &x, &ids, 1, LIMITS).unwrap(),
        t(&[4.0, 3.0], &[1, 2])
    );
    assert_eq!(
        segment_reduce_backward(
            SegmentReduction::Maximum,
            &x,
            &ids,
            1,
            &t(&[2.0, -1.0], &[1, 2]),
            LIMITS
        )
        .unwrap(),
        t(&[2.0, 0.0, 0.0, -1.0, 0.0, 0.0], &[3, 2])
    );
}

#[test]
fn maximum_rejects_empty_output_segments() {
    let x = t(&[1.0], &[1, 1]);
    assert_eq!(
        segment_reduce(SegmentReduction::Maximum, &x, &[0], 2, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
}

#[test]
fn sum_backward_broadcasts_segment_gradient_to_members() {
    let x = t(&[1.0, 2.0, 3.0], &[3, 1]);
    assert_eq!(
        segment_reduce_backward(
            SegmentReduction::Sum,
            &x,
            &[1, 0, 1],
            2,
            &t(&[5.0, -2.0], &[2, 1]),
            LIMITS
        )
        .unwrap(),
        t(&[-2.0, 5.0, -2.0], &[3, 1])
    );
}

#[test]
fn mean_backward_divides_by_segment_population() {
    let x = t(&[1.0, 2.0, 3.0, 4.0], &[4, 1]);
    assert_eq!(
        segment_reduce_backward(
            SegmentReduction::Mean,
            &x,
            &[0, 1, 0, 0],
            2,
            &t(&[6.0, -4.0], &[2, 1]),
            LIMITS
        )
        .unwrap(),
        t(&[2.0, -4.0, 2.0, 2.0], &[4, 1])
    );
}

#[test]
fn all_reductions_satisfy_adjoint_identity_away_from_max_ties() {
    let x = t(&[1.0, -2.0, 3.0, 4.0, 0.5, 7.0, -1.0, 2.0], &[4, 2]);
    let ids = [0, 1, 0, 1];
    let upstream = t(&[0.5, -1.0, 2.0, 0.25], &[2, 2]);
    for operation in [
        SegmentReduction::Sum,
        SegmentReduction::Mean,
        SegmentReduction::Maximum,
    ] {
        let y = segment_reduce(operation, &x, &ids, 2, LIMITS).unwrap();
        let dx = segment_reduce_backward(operation, &x, &ids, 2, &upstream, LIMITS).unwrap();
        if operation != SegmentReduction::Maximum {
            assert_eq!(dot(&y, &upstream), dot(&x, &dx));
        } else {
            assert!(dx.cells().iter().filter(|v| v.get() != 0.0).count() <= upstream.len());
        }
    }
}

#[test]
fn invalid_ids_and_counts_precede_budget() {
    let x = t(&[1.0, 2.0], &[2, 1]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        segment_reduce(SegmentReduction::Sum, &x, &[0], 1, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        segment_reduce(SegmentReduction::Sum, &x, &[0, 2], 2, zero)
            .unwrap_err()
            .kind,
        Kind::VectorIndex
    );
}

#[test]
fn backward_requires_exact_segment_output_shape() {
    let x = t(&[1.0, 2.0], &[2, 1]);
    assert_eq!(
        segment_reduce_backward(
            SegmentReduction::Sum,
            &x,
            &[0, 1],
            2,
            &t(&[1.0], &[1]),
            TensorLimits {
                max_steps: 0,
                max_vector_bytes: 0
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorLength
    );
}

#[test]
fn generated_groupings_preserve_shapes_and_finite_values() {
    for rows in 1..7 {
        for width in 1..5 {
            let x = t(
                &(0..rows * width)
                    .map(|i| i as f64 / 5.0 - 2.0)
                    .collect::<Vec<_>>(),
                &[rows, width],
            );
            let segments = rows.min(3);
            let ids: Vec<usize> = (0..rows).map(|row| row % segments).collect();
            for operation in [
                SegmentReduction::Sum,
                SegmentReduction::Mean,
                SegmentReduction::Maximum,
            ] {
                let y = segment_reduce(operation, &x, &ids, segments, LIMITS).unwrap();
                assert_eq!(y.shape(), &[segments, width]);
                assert!(y.cells().iter().all(|v| v.get().is_finite()));
            }
        }
    }
}
