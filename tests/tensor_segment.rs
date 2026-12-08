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

#[test]
fn mean_backward_rounds_the_quotient_once() {
    // Independently rounded Fraction.from_float(value) / population fixtures.
    let cases: &[(usize, u64, u64)] = &[
        (3, 0x4024_0000_0000_0000, 0x400a_aaaa_aaaa_aaab),
        (3, 0x7fef_ffff_ffff_ffff, 0x7fd5_5555_5555_5555),
        (7, 0x0100_0000_0000_0002, 0x00d2_4924_9249_2495),
        (21, 0x3ff3_4567_890a_bcde, 0x3fad_5d91_93df_99b4),
        (127, 0x7fef_ffff_ffff_ffff, 0x7f80_2040_8102_0408),
        (2, 0x0000_0000_0000_0001, 0x0000_0000_0000_0000),
        (2, 0x0000_0000_0000_0003, 0x0000_0000_0000_0002),
    ];
    for &(population, input, quotient) in cases {
        // Interleave a singleton, and leave segment 1 empty.
        let rows = population + 1;
        let x = t(&vec![0.0; rows * 2], &[rows, 2]);
        let mut ids = vec![2; rows];
        ids[1] = 0;
        let value = f64::from_bits(input);
        let upstream = t(&[-0.0, value, 1.0, -1.0, value, -value], &[3, 2]);
        let output =
            segment_reduce_backward(SegmentReduction::Mean, &x, &ids, 3, &upstream, LIMITS)
                .unwrap();
        assert_eq!(output.shape(), &[rows, 2]);
        for (row, cells) in output.cells().chunks_exact(2).enumerate() {
            let expected = if row == 1 {
                [(-0.0_f64).to_bits(), input]
            } else {
                [quotient, quotient | (1 << 63)]
            };
            assert_eq!(
                [cells[0].get().to_bits(), cells[1].get().to_bits()],
                expected,
                "population={population}, source={input:#018x}, row={row}",
            );
        }
    }
}

#[test]
fn sum_backward_preserves_signed_zero_without_extra_buffer_space() {
    let x = t(&[0.0; 6], &[3, 2]);
    let upstream = t(&[3.0, -0.0, -4.0, 0.0], &[2, 2]);
    let ids = [1, 0, 1];
    let expected = [-4.0_f64, 0.0, 3.0, -0.0, -4.0, 0.0];
    let exact_budget = TensorLimits {
        max_steps: 44,
        max_vector_bytes: 48,
    };
    let result =
        segment_reduce_backward(SegmentReduction::Sum, &x, &ids, 2, &upstream, exact_budget)
            .unwrap();
    for (actual, expected) in result.cells().iter().zip(expected) {
        assert_eq!(actual.get().to_bits(), expected.to_bits());
    }
    let short_buffer = TensorLimits {
        max_vector_bytes: 47,
        ..exact_budget
    };
    assert_eq!(
        segment_reduce_backward(SegmentReduction::Sum, &x, &ids, 2, &upstream, short_buffer)
            .unwrap_err()
            .kind,
        Kind::VectorBudget,
    );
}

#[test]
fn zero_segments_preserve_empty_shapes_with_oversized_unused_row_geometry() {
    let high = scarp::value::MAX_VECTOR_LENGTH;
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    for shape in [
        vec![0, high, high],
        vec![0, high, high, high, high, high, 1],
        vec![0, high, high, high, high, 1, 0, high],
    ] {
        let empty = t(&[], &shape);
        for operation in [
            SegmentReduction::Sum,
            SegmentReduction::Mean,
            SegmentReduction::Maximum,
        ] {
            assert_eq!(
                segment_reduce(operation, &empty, &[], 0, zero).unwrap(),
                empty
            );
            assert_eq!(
                segment_reduce_backward(operation, &empty, &[], 0, &empty, zero).unwrap(),
                empty
            );
        }
    }
    let no_rows = t(&[], &[0, high, high]);
    assert_eq!(
        segment_reduce(SegmentReduction::Sum, &no_rows, &[], 1, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        segment_reduce(SegmentReduction::Sum, &no_rows, &[0], 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn empty_payload_does_not_bypass_segment_id_coverage_or_upstream_shape_validation() {
    let high = scarp::value::MAX_VECTOR_LENGTH;
    let empty = t(&[], &[6, high, high, high, 0]);
    let covered = [0, 2, 0, 1, 2, 2];
    let missing = [0, 0, 0, 2, 2, 2];
    let forward_budget = TensorLimits {
        max_steps: 6,
        max_vector_bytes: 0,
    };
    let backward_budget = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let upstream = t(&[], &[3, high, high, high, 0]);
    for operation in [
        SegmentReduction::Sum,
        SegmentReduction::Mean,
        SegmentReduction::Maximum,
    ] {
        assert_eq!(
            segment_reduce(operation, &empty, &covered, 3, forward_budget).unwrap(),
            upstream
        );
        assert_eq!(
            segment_reduce_backward(operation, &empty, &covered, 3, &upstream, backward_budget)
                .unwrap(),
            empty
        );
        assert_eq!(
            segment_reduce(operation, &empty, &covered, 3, backward_budget)
                .unwrap_err()
                .kind,
            Kind::ExecutionLimit,
        );
        assert_eq!(
            segment_reduce_backward(operation, &empty, &covered, 3, &empty, backward_budget)
                .unwrap_err()
                .kind,
            Kind::VectorLength,
        );
        let invalid = [0, 1, 2, 3, 1, 0];
        assert_eq!(
            segment_reduce(operation, &empty, &invalid, 3, forward_budget)
                .unwrap_err()
                .kind,
            Kind::VectorIndex
        );
    }
    for (ids, segments) in [(&missing[..], 3), (&covered[..], 7)] {
        assert_eq!(
            segment_reduce(
                SegmentReduction::Maximum,
                &empty,
                ids,
                segments,
                backward_budget
            )
            .unwrap_err()
            .kind,
            Kind::NumericDomain
        );
    }
    assert_eq!(
        segment_reduce_backward(
            SegmentReduction::Maximum,
            &empty,
            &missing,
            3,
            &upstream,
            backward_budget
        )
        .unwrap_err()
        .kind,
        Kind::NumericDomain
    );
    assert_eq!(
        segment_reduce(SegmentReduction::Mean, &empty, &missing, 3, forward_budget).unwrap(),
        upstream
    );
}

#[test]
fn no_row_reductions_materialize_the_exact_zero_shape_and_budget_from_output() {
    let input = t(&[], &[0, 2, 3]);
    for segments in [1, 2, 17, 256] {
        let count = segments * 6;
        let forward = TensorLimits {
            max_steps: (2 * count) as u64,
            max_vector_bytes: count * 8,
        };
        let backward = TensorLimits {
            max_steps: forward.max_steps,
            max_vector_bytes: 0,
        };
        let gradient = t(
            &(0..count).map(|i| i as f64 - 77.0).collect::<Vec<_>>(),
            &[segments, 2, 3],
        );
        for operation in [SegmentReduction::Sum, SegmentReduction::Mean] {
            let output = segment_reduce(operation, &input, &[], segments, forward).unwrap();
            assert_eq!(output.shape(), [segments, 2, 3]);
            assert!(output.cells().iter().all(|cell| cell.get().to_bits() == 0));
            assert_eq!(
                segment_reduce_backward(operation, &input, &[], segments, &gradient, backward)
                    .unwrap(),
                input
            );
            assert_eq!(
                segment_reduce(
                    operation,
                    &input,
                    &[],
                    segments,
                    TensorLimits {
                        max_vector_bytes: count * 8 - 1,
                        ..forward
                    }
                )
                .unwrap_err()
                .kind,
                Kind::VectorBudget
            );
        }
        assert_eq!(
            segment_reduce(SegmentReduction::Maximum, &input, &[], segments, forward)
                .unwrap_err()
                .kind,
            Kind::NumericDomain
        );
    }
}
