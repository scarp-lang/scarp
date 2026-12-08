use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        embedding::{
            embedding_bag, embedding_bag_backward, embedding_lookup, embedding_lookup_backward,
            EmbeddingBagMode,
        },
        TensorLimits,
    },
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 8_000_000,
    max_vector_bytes: 4_000_000,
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
fn lookup_preserves_index_order_and_repetitions() {
    let table = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
    assert_eq!(
        embedding_lookup(&table, &[2, 0, 2], LIMITS).unwrap(),
        t(&[5.0, 6.0, 1.0, 2.0, 5.0, 6.0], &[3, 2])
    );
    assert_eq!(
        embedding_lookup(&table, &[], LIMITS).unwrap(),
        t(&[], &[0, 2])
    );
}

#[test]
fn lookup_supports_multidimensional_embedding_rows() {
    let values: Vec<f64> = (1..=24).map(f64::from).collect();
    let table = t(&values, &[3, 2, 4]);
    let selected = embedding_lookup(&table, &[2, 0], LIMITS).unwrap();
    assert_eq!(selected.shape(), &[2, 2, 4]);
    assert_eq!(selected.cells()[0].get(), 17.0);
    assert_eq!(selected.cells()[8].get(), 1.0);
}

#[test]
fn lookup_backward_scatter_adds_duplicate_indices() {
    let upstream = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
    assert_eq!(
        embedding_lookup_backward(&[3, 2], &[2, 0, 2], &upstream, LIMITS).unwrap(),
        t(&[3.0, 4.0, 0.0, 0.0, 6.0, 8.0], &[3, 2])
    );
}

#[test]
fn lookup_forward_backward_are_adjoint() {
    let table = t(&[1.0, -2.0, 3.0, 4.0, 5.0, -6.0], &[3, 2]);
    let indices = [2, 0, 2, 1];
    let selected = embedding_lookup(&table, &indices, LIMITS).unwrap();
    let upstream = t(
        &(0..selected.len())
            .map(|i| (i % 5) as f64 - 2.0)
            .collect::<Vec<_>>(),
        selected.shape(),
    );
    let gradient = embedding_lookup_backward(table.shape(), &indices, &upstream, LIMITS).unwrap();
    let primal = dot(&selected, &upstream);
    let adjoint = dot(&table, &gradient);
    assert!((primal - adjoint).abs() <= 1e-12 * primal.abs().max(adjoint.abs()).max(1.0));
}

#[test]
fn invalid_lookup_index_precedes_budget() {
    let table = t(&[1.0, 2.0], &[2, 1]);
    assert_eq!(
        embedding_lookup(
            &table,
            &[2],
            TensorLimits {
                max_steps: 0,
                max_vector_bytes: 0
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorIndex
    );
}

#[test]
fn embedding_bag_sum_reduces_each_offset_range() {
    let table = t(&[1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0], &[4, 2]);
    let indices = [0, 2, 1, 1, 3];
    let offsets = [0, 2, 5];
    assert_eq!(
        embedding_bag(&table, &indices, &offsets, EmbeddingBagMode::Sum, LIMITS).unwrap(),
        t(&[4.0, 40.0, 8.0, 80.0], &[2, 2])
    );
}

#[test]
fn embedding_bag_mean_divides_by_members_and_empty_bag_is_zero() {
    let table = t(&[2.0, 4.0, 6.0], &[3, 1]);
    let indices = [0, 2, 1];
    let offsets = [0, 2, 2, 3];
    assert_eq!(
        embedding_bag(&table, &indices, &offsets, EmbeddingBagMode::Mean, LIMITS).unwrap(),
        t(&[4.0, 0.0, 4.0], &[3, 1])
    );
}

#[test]
fn embedding_bag_mean_keeps_finite_extreme_results_and_small_residuals() {
    let smallest = f64::from_bits(1);
    let table = t(
        &[f64::MAX, smallest, -f64::MAX, smallest, 20.0, smallest],
        &[3, 2],
    );
    let indices = [0, 0, 1, 1, 2, 0, 0, 0];
    let offsets = [0, 5, 5, 8];
    let actual = embedding_bag(&table, &indices, &offsets, EmbeddingBagMode::Mean, LIMITS).unwrap();
    assert_eq!(
        actual,
        t(&[4.0, smallest, 0.0, 0.0, f64::MAX, smallest], &[3, 2])
    );
    // Sum intentionally still rejects a nonrepresentable sum; the new
    // range fallback is not a change to the sum-reduction operation.
    assert_eq!(
        embedding_bag(&table, &indices, &offsets, EmbeddingBagMode::Sum, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
}

#[test]
fn embedding_bag_range_retry_charges_work_without_extra_vector_storage() {
    let table = t(&[f64::MAX], &[1, 1]);
    let indices = [0, 0];
    let offsets = [0, 2];
    let exact = TensorLimits {
        max_steps: 17,
        max_vector_bytes: 8,
    };
    assert_eq!(
        embedding_bag(&table, &indices, &offsets, EmbeddingBagMode::Mean, exact).unwrap(),
        table
    );
    assert_eq!(
        embedding_bag(
            &table,
            &indices,
            &offsets,
            EmbeddingBagMode::Mean,
            TensorLimits {
                max_steps: 16,
                ..exact
            },
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        embedding_bag(
            &table,
            &indices,
            &offsets,
            EmbeddingBagMode::Mean,
            TensorLimits {
                max_vector_bytes: 7,
                ..exact
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
    // Unexceptional mean keeps the original work threshold (2*4+1).
    let cheap = t(&[2.0], &[1, 1]);
    assert_eq!(
        embedding_bag(
            &cheap,
            &indices,
            &offsets,
            EmbeddingBagMode::Mean,
            TensorLimits {
                max_steps: 9,
                ..exact
            },
        )
        .unwrap(),
        cheap
    );
}

#[test]
fn embedding_bag_backward_sum_and_mean_match_closed_form() {
    let indices = [0, 2, 1, 1, 2];
    let offsets = [0, 2, 5];
    let upstream = t(&[2.0, -3.0], &[2, 1]);
    assert_eq!(
        embedding_bag_backward(
            &[3, 1],
            &indices,
            &offsets,
            EmbeddingBagMode::Sum,
            &upstream,
            LIMITS
        )
        .unwrap(),
        t(&[2.0, -6.0, -1.0], &[3, 1])
    );
    let mean = embedding_bag_backward(
        &[3, 1],
        &indices,
        &offsets,
        EmbeddingBagMode::Mean,
        &upstream,
        LIMITS,
    )
    .unwrap();
    assert_eq!(mean, t(&[1.0, -2.0, 0.0], &[3, 1]));
}

#[test]
fn embedding_bag_forward_backward_are_adjoint() {
    let table = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
    let indices = [2, 0, 2, 1, 0];
    let offsets = [0, 3, 5];
    for mode in [EmbeddingBagMode::Sum, EmbeddingBagMode::Mean] {
        let bags = embedding_bag(&table, &indices, &offsets, mode, LIMITS).unwrap();
        let upstream = t(&[0.5, -1.0, 2.0, 0.25], &[2, 2]);
        let gradient =
            embedding_bag_backward(table.shape(), &indices, &offsets, mode, &upstream, LIMITS)
                .unwrap();
        assert_eq!(dot(&bags, &upstream), dot(&table, &gradient));
    }
}

#[test]
fn invalid_offsets_are_rejected_before_work() {
    let table = t(&[1.0, 2.0], &[2, 1]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    for offsets in [&[1, 1][..], &[0, 0][..], &[0, 2, 1][..]] {
        assert_eq!(
            embedding_bag(&table, &[0], offsets, EmbeddingBagMode::Sum, zero)
                .unwrap_err()
                .kind,
            Kind::VectorLength
        );
    }
}

#[test]
fn bag_backward_requires_exact_output_shape() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        embedding_bag_backward(
            &[3, 2],
            &[0, 1],
            &[0, 1, 2],
            EmbeddingBagMode::Sum,
            &t(&[1.0, 2.0], &[2]),
            zero
        )
        .unwrap_err()
        .kind,
        Kind::VectorLength
    );
}

#[test]
fn generated_lookup_adjoint_cases_cover_repeated_indices() {
    for vocabulary in 1..6 {
        for width in 1..5 {
            let table = t(
                &(0..vocabulary * width)
                    .map(|i| i as f64 / 7.0 - 1.0)
                    .collect::<Vec<_>>(),
                &[vocabulary, width],
            );
            let indices: Vec<usize> = (0..vocabulary).rev().chain(0..vocabulary).collect();
            let selected = embedding_lookup(&table, &indices, LIMITS).unwrap();
            let upstream = t(
                &(0..selected.len())
                    .map(|i| (i % 9) as f64 / 3.0 - 1.0)
                    .collect::<Vec<_>>(),
                selected.shape(),
            );
            let gradient =
                embedding_lookup_backward(table.shape(), &indices, &upstream, LIMITS).unwrap();
            let primal = dot(&selected, &upstream);
            let adjoint = dot(&table, &gradient);
            assert!((primal - adjoint).abs() <= 1e-12 * primal.abs().max(adjoint.abs()).max(1.0));
        }
    }
}

#[test]
fn exact_bag_reduction_counts_repeated_rows_without_rounding_tiny_members_first() {
    let tiny = f64::from_bits(1);
    let m = f64::MAX;
    let table = t(&[m, -m, -m, m, tiny, -tiny, 0.5, -1.5], &[4, 2]);
    let selections = [0, 0, 1, 1, 2, 2, 2, 2, 2, 3, 3];
    let offsets = [0, 9, 9, 11];
    assert_eq!(
        embedding_bag(&table, &selections, &offsets, EmbeddingBagMode::Sum, LIMITS).unwrap(),
        t(&[5.0 * tiny, -5.0 * tiny, 0.0, 0.0, 1.0, -3.0], &[3, 2]),
    );
    assert_eq!(
        embedding_bag(
            &table,
            &selections,
            &offsets,
            EmbeddingBagMode::Mean,
            LIMITS
        )
        .unwrap(),
        t(&[tiny, -tiny, 0.0, 0.0, 0.5, -1.5], &[3, 2]),
    );
    assert_eq!(
        embedding_bag(&table, &[0, 0], &[0, 2], EmbeddingBagMode::Sum, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
}

#[test]
fn lookup_adjoint_replays_repeated_rows_without_exposing_partial_results() {
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    let indices = [1, 0, 1, 0, 1, 1, 1];
    let g = t(
        &[
            m, 3.0, 2.0, 4.0, m, 6.0, 8.0, 16.0, -m, -5.0, -m, -1.0, tiny, 0.5,
        ],
        &[7, 2],
    );
    let run = |max_steps, max_vector_bytes| {
        embedding_lookup_backward(
            &[3, 2],
            &indices,
            &g,
            TensorLimits {
                max_steps,
                max_vector_bytes,
            },
        )
    };
    assert_eq!(
        run(1687, 48).unwrap(),
        t(&[10.0, 20.0, tiny, 3.5, 0.0, 0.0], &[3, 2]),
    );
    assert_eq!(run(1686, 48).unwrap_err().kind, Kind::ExecutionLimit);
    assert_eq!(run(1687, 47).unwrap_err().kind, Kind::VectorBudget);
    assert_eq!(
        embedding_lookup_backward(&[1, 1], &[0, 0], &t(&[m, m], &[2, 1]), LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
}

#[test]
fn bag_adjoint_replays_duplicate_rows_and_skips_empty_bags() {
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    let indices = [1; 9];
    let offsets = [0, 2, 2, 4, 6, 8, 9];
    let g = t(&[m, 123.0, m, -m, -m, tiny], &[6, 1]);
    for mode in [EmbeddingBagMode::Sum, EmbeddingBagMode::Mean] {
        assert_eq!(
            embedding_bag_backward(&[2, 1], &indices, &offsets, mode, &g, LIMITS).unwrap(),
            t(&[0.0, tiny], &[2, 1]),
        );
    }
    assert_eq!(
        embedding_bag_backward(
            &[2, 1],
            &[1, 1],
            &[0, 2],
            EmbeddingBagMode::Sum,
            &t(&[m], &[1, 1]),
            LIMITS,
        )
        .unwrap_err()
        .kind,
        Kind::NonFiniteNumber,
    );
}

#[test]
fn nonuniform_same_sign_overflowing_embedding_means_round_only_once() {
    // The exact mean rounds up one ULP from the predivided compensated sum.
    let coordinates = [
        1.2578392262895026e308,
        1.3977561212680818e308,
        1.5734239636908197e308,
    ];
    let expected = f64::from_bits(0x7fe9_17cf_c6f2_a361);
    for sign in [1.0, -1.0] {
        let table = t(&coordinates.map(|cell| sign * cell), &[3, 1]);
        for indices in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let result =
                embedding_bag(&table, &indices, &[0, 3], EmbeddingBagMode::Mean, LIMITS).unwrap();
            assert_eq!(
                result.cells()[0].get().to_bits(),
                (sign * expected).to_bits()
            );
        }
    }
}

#[test]
fn exact_same_sign_bag_retry_charges_before_replay_without_extra_tensor_storage() {
    let max = f64::MAX;
    let table = t(&[max, max / 2.0, max / 2.0], &[3, 1]);
    let limits = |max_steps| TensorLimits {
        max_steps,
        max_vector_bytes: 8,
    };
    let evaluate = |steps| {
        embedding_bag(
            &table,
            &[0, 1, 2],
            &[0, 3],
            EmbeddingBagMode::Mean,
            limits(steps),
        )
    };
    // Three terms: 13 base + 12 equality scan + 6 * (3*66+20) exact bins.
    assert_eq!(evaluate(1_332).unwrap_err().kind, Kind::ExecutionLimit);
    assert_eq!(evaluate(1_333).unwrap(), t(&[2.0 * (max / 3.0)], &[1, 1]));
}

#[test]
fn mean_bag_adjoint_is_identity_for_one_repeated_destination() {
    let tiny = f64::from_bits(1);
    for occurrences in [1, 3, 7, 31] {
        let upstream = t(&[f64::MAX, tiny, -tiny, -10.0], &[1, 4]);
        let indices = vec![1; occurrences];
        let result = embedding_bag_backward(
            &[2, 4],
            &indices,
            &[0, occurrences],
            EmbeddingBagMode::Mean,
            &upstream,
            LIMITS,
        )
        .unwrap();
        assert_eq!(
            result,
            t(&[0.0, 0.0, 0.0, 0.0, f64::MAX, tiny, -tiny, -10.0], &[2, 4]),
        );
    }
}

#[test]
fn mean_bag_adjoint_replay_respects_single_destination_and_empty_bags() {
    let max = f64::MAX;
    let tiny = f64::from_bits(1);
    let upstream = t(&[max, max, 77.0, -max, -max, tiny, 10.0], &[7, 1]);
    let mut indices = vec![1; 15];
    indices.extend([0, 1]);
    let offsets = [0, 3, 6, 6, 9, 12, 15, 17];
    let result = embedding_bag_backward(
        &[2, 1],
        &indices,
        &offsets,
        EmbeddingBagMode::Mean,
        &upstream,
        LIMITS,
    )
    .unwrap();
    assert_eq!(result, t(&[5.0, 5.0 + tiny], &[2, 1]));

    let tail_only = t(&[max, max, 77.0, -max, -max, tiny], &[6, 1]);
    let result = embedding_bag_backward(
        &[2, 1],
        &indices[..15],
        &offsets[..7],
        EmbeddingBagMode::Mean,
        &tail_only,
        LIMITS,
    )
    .unwrap();
    assert_eq!(result, t(&[0.0, tiny], &[2, 1]));
}
