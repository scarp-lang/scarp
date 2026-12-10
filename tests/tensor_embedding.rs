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
fn contiguous_lookup_can_view_immutable_rows_without_copy_or_new_buffer_charge() {
    let values: Vec<_> = (0..32).map(|n| n as f64).collect();
    let table = NumericTensor::new(&values, &[8, 4]).unwrap();
    let limits = TensorLimits {
        max_steps: 18,
        max_vector_bytes: 0,
    };
    let rows = embedding_lookup(&table, &[3, 4], limits).unwrap();
    assert_eq!(rows.shape(), &[2, 4]);
    assert!(std::ptr::eq(
        rows.cells().as_ptr(),
        table.cells()[12..].as_ptr()
    ));
    assert_eq!(rows, NumericTensor::new(&values[12..20], &[2, 4]).unwrap());
    assert_eq!(
        embedding_lookup(
            &table,
            &[3, 4],
            TensorLimits {
                max_steps: 17,
                ..limits
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    for indexes in [[3, 3], [4, 3], [3, 5]] {
        assert_eq!(
            embedding_lookup(&table, &indexes, limits).unwrap_err().kind,
            Kind::VectorBudget
        );
    }
}

#[test]
fn a_small_embedding_view_does_not_pin_a_large_backing_table() {
    let values: Vec<_> = (0..64).map(|n| n as f64).collect();
    let table = NumericTensor::new(&values, &[16, 4]).unwrap();
    let window = table.as_vector().window(16, 16).unwrap();
    let already_windowed = NumericTensor::from_vector(window, &[4, 4]).unwrap();
    let limits = TensorLimits {
        max_steps: 18,
        max_vector_bytes: 0,
    };
    assert_eq!(
        embedding_lookup(&already_windowed, &[1, 2], limits)
            .unwrap_err()
            .kind,
        Kind::VectorBudget,
        "do not judge retention using only the previous view length"
    );
    let copy = embedding_lookup(
        &already_windowed,
        &[1, 2],
        TensorLimits {
            max_vector_bytes: 64,
            ..limits
        },
    )
    .unwrap();
    assert_eq!(copy, NumericTensor::new(&values[20..28], &[2, 4]).unwrap());
    assert!(!std::ptr::eq(
        copy.cells().as_ptr(),
        table.cells()[20..].as_ptr()
    ));
}
