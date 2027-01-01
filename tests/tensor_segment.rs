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

#[test]
fn grouped_rows_match_reference_for_arbitrary_interleaved_ids() {
    let x = t(&[1.0, -1.0, 4.0, 3.0, 4.0, 2.0, -5.0, 3.0], &[4, 2]);
    let dy = t(&[1.0, -1.0, 2.0, -2.0, 3.0, -3.0], &[3, 2]);
    // Exhaust every row-to-segment assignment for this fixture, including
    // holes, position-order reversals, duplicate maxima and negative values.
    for encoded in 0..81 {
        let ids = std::array::from_fn::<_, 4, _>(|i| encoded / 3_usize.pow(i as u32) % 3);
        let mut sum = [0.0; 6];
        let mut mean = [0.0; 6];
        let mut maximum = [0.0; 6];
        let mut max_gradient = [0.0; 8];
        let mut all_nonempty = true;
        for sid in 0..3 {
            let members: Vec<_> = (0..4).filter(|&idx| ids[idx] == sid).collect();
            if members.is_empty() {
                all_nonempty = false;
                continue;
            }
            for column in 0..2 {
                let idx = sid * 2 + column;
                let mut best = members[0];
                for &row in &members {
                    let v = x.cells()[row * 2 + column].get();
                    sum[idx] += v;
                    if v > x.cells()[best * 2 + column].get() {
                        best = row;
                    }
                }
                mean[idx] = sum[idx] / members.len() as f64;
                maximum[idx] = x.cells()[best * 2 + column].get();
                max_gradient[best * 2 + column] = dy.cells()[idx].get();
            }
        }
        for (op, expected) in [(SegmentReduction::Sum, sum), (SegmentReduction::Mean, mean)] {
            assert_eq!(
                segment_reduce(op, &x, &ids, 3, LIMITS).unwrap(),
                t(&expected, &[3, 2])
            );
        }
        if all_nonempty {
            assert_eq!(
                segment_reduce(SegmentReduction::Maximum, &x, &ids, 3, LIMITS).unwrap(),
                t(&maximum, &[3, 2])
            );
            assert_eq!(
                segment_reduce_backward(SegmentReduction::Maximum, &x, &ids, 3, &dy, LIMITS)
                    .unwrap(),
                t(&max_gradient, &[4, 2])
            );
        } else {
            assert_eq!(
                segment_reduce(SegmentReduction::Maximum, &x, &ids, 3, LIMITS)
                    .unwrap_err()
                    .kind,
                Kind::NumericDomain
            );
        }
    }
}

#[test]
fn many_small_groups_keep_original_member_order_and_budget() {
    let groups = 4_096;
    let rows = groups * 3;
    let ids: Vec<_> = (0..rows).map(|i| groups - 1 - i % groups).collect();
    let values: Vec<_> = (0..rows)
        .map(|i| [1.0e16, 1.0, -1.0e16][i / groups])
        .collect();
    let x = t(&values, &[rows]);
    let exact = TensorLimits {
        max_steps: (5 * rows + 2 * groups) as u64,
        max_vector_bytes: 8 * groups,
    };
    assert_eq!(
        segment_reduce(SegmentReduction::Sum, &x, &ids, groups, exact).unwrap(),
        t(&vec![1.0; groups], &[groups])
    );
    assert_eq!(
        segment_reduce(
            SegmentReduction::Sum,
            &x,
            &ids,
            groups,
            TensorLimits {
                max_steps: exact.max_steps - 1,
                ..exact
            },
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn zero_width_segments_still_check_empty_maximum_groups() {
    let input = t(&[], &[2, 0]);
    let upstream = t(&[], &[2, 0]);
    assert_eq!(
        segment_reduce(SegmentReduction::Maximum, &input, &[1, 0], 2, LIMITS).unwrap(),
        upstream
    );
    assert_eq!(
        segment_reduce(SegmentReduction::Maximum, &input, &[0, 0], 2, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
    assert_eq!(
        segment_reduce_backward(
            SegmentReduction::Maximum,
            &input,
            &[1, 0],
            2,
            &upstream,
            LIMITS
        )
        .unwrap(),
        input
    );
}

#[test]
fn exceptional_grouped_sums_and_means_preserve_strided_cancellation() {
    let tiny = f64::from_bits(1);
    let max = f64::MAX;
    let values = [max, max, -max, -max, tiny, tiny, tiny, tiny, tiny];
    let mut cells = Vec::new();
    let mut groups = Vec::new();
    for (row, &value) in values.iter().enumerate() {
        cells.extend([value, -value, row as f64, 1.0]);
        groups.extend([2, 0]);
    }
    let input = t(&cells, &[18, 2]);
    assert_eq!(
        segment_reduce(SegmentReduction::Sum, &input, &groups, 3, LIMITS).unwrap(),
        t(&[36.0, 9.0, 0.0, 0.0, 5.0 * tiny, -5.0 * tiny], &[3, 2]),
    );
    assert_eq!(
        segment_reduce(SegmentReduction::Mean, &input, &groups, 3, LIMITS).unwrap(),
        t(&[4.0, 1.0, 0.0, 0.0, tiny, -tiny], &[3, 2]),
    );
    let impossible = t(&[max, max], &[2, 1]);
    assert_eq!(
        segment_reduce(SegmentReduction::Sum, &impossible, &[0, 0], 1, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
    assert_eq!(
        segment_reduce(SegmentReduction::Mean, &impossible, &[0, 0], 1, LIMITS).unwrap(),
        t(&[max], &[1, 1]),
    );
}
