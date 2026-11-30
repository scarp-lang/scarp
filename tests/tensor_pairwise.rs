use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        pairwise::{pairwise, pairwise_backward, PairwiseMetric},
        TensorLimits,
    },
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 10_000_000,
    max_vector_bytes: 4_000_000,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 3e-7 * b.abs().max(1.0), "{a} != {b}");
}

fn dot(a: &NumericTensor, b: &NumericTensor) -> f64 {
    a.cells()
        .iter()
        .zip(b.cells())
        .map(|(x, y)| x.get() * y.get())
        .sum()
}

#[test]
fn squared_and_euclidean_distances_match_reference() {
    let a = t(&[0.0, 0.0, 3.0, 4.0], &[2, 2]);
    let b = t(&[0.0, 0.0, 6.0, 8.0, 3.0, 0.0], &[3, 2]);
    assert_eq!(
        pairwise(PairwiseMetric::SquaredEuclidean, &a, &b, LIMITS).unwrap(),
        t(&[0.0, 100.0, 9.0, 25.0, 25.0, 16.0], &[2, 3])
    );
    assert_eq!(
        pairwise(PairwiseMetric::Euclidean, &a, &b, LIMITS).unwrap(),
        t(&[0.0, 10.0, 3.0, 5.0, 5.0, 4.0], &[2, 3])
    );
}

#[test]
fn cosine_similarity_matches_orthogonal_parallel_and_opposite_rows() {
    let a = t(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    let b = t(&[2.0, 0.0, -1.0, 0.0, 0.0, 3.0], &[3, 2]);
    assert_eq!(
        pairwise(PairwiseMetric::CosineSimilarity, &a, &b, LIMITS).unwrap(),
        t(&[1.0, -1.0, 0.0, 0.0, 0.0, 1.0], &[2, 3])
    );
}

#[test]
fn cosine_rejects_zero_rows() {
    let a = t(&[0.0, 0.0], &[1, 2]);
    let b = t(&[1.0, 0.0], &[1, 2]);
    assert_eq!(
        pairwise(PairwiseMetric::CosineSimilarity, &a, &b, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
}

#[test]
fn euclidean_handles_extreme_equal_values_without_square_overflow() {
    let a = t(&[f64::MAX, f64::MAX], &[1, 2]);
    let b = t(&[f64::MAX, f64::MAX], &[1, 2]);
    assert_eq!(
        pairwise(PairwiseMetric::Euclidean, &a, &b, LIMITS).unwrap(),
        t(&[0.0], &[1, 1])
    );
}

#[test]
fn backward_shapes_match_inputs() {
    let a = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b = t(&[2.0, 1.0, 5.0, 7.0, -1.0, 3.0], &[3, 2]);
    let g = t(&[1.0; 6], &[2, 3]);
    for metric in [
        PairwiseMetric::SquaredEuclidean,
        PairwiseMetric::Euclidean,
        PairwiseMetric::CosineSimilarity,
    ] {
        let (ga, gb) = pairwise_backward(metric, &a, &b, &g, LIMITS).unwrap();
        assert_eq!(ga.shape(), a.shape());
        assert_eq!(gb.shape(), b.shape());
    }
}

#[test]
fn squared_distance_backward_matches_closed_form() {
    let a = t(&[1.0, 2.0], &[1, 2]);
    let b = t(&[4.0, -1.0], &[1, 2]);
    let g = t(&[2.0], &[1, 1]);
    let (ga, gb) = pairwise_backward(PairwiseMetric::SquaredEuclidean, &a, &b, &g, LIMITS).unwrap();
    assert_eq!(ga, t(&[-12.0, 12.0], &[1, 2]));
    assert_eq!(gb, t(&[12.0, -12.0], &[1, 2]));
}

#[test]
fn coincident_euclidean_rows_use_zero_subgradient() {
    let a = t(&[1.0, 2.0], &[1, 2]);
    let g = t(&[3.0], &[1, 1]);
    let (ga, gb) = pairwise_backward(PairwiseMetric::Euclidean, &a, &a, &g, LIMITS).unwrap();
    assert_eq!(ga, t(&[0.0, 0.0], &[1, 2]));
    assert_eq!(gb, t(&[0.0, 0.0], &[1, 2]));
}

#[test]
fn all_smooth_metrics_match_centered_finite_differences() {
    let a_values = [1.0, -2.0, 0.5, 3.0];
    let b_values = [2.0, 1.0, -1.0, 4.0, 3.0, -0.5];
    let upstream = t(&[0.5, -1.0, 2.0, 0.25, 1.5, -0.75], &[2, 3]);
    let h = 1e-6;
    for metric in [
        PairwiseMetric::SquaredEuclidean,
        PairwiseMetric::Euclidean,
        PairwiseMetric::CosineSimilarity,
    ] {
        let a = t(&a_values, &[2, 2]);
        let b = t(&b_values, &[3, 2]);
        let (ga, gb) = pairwise_backward(metric, &a, &b, &upstream, LIMITS).unwrap();
        let objective = |av: &[f64], bv: &[f64]| {
            dot(
                &pairwise(metric, &t(av, &[2, 2]), &t(bv, &[3, 2]), LIMITS).unwrap(),
                &upstream,
            )
        };
        for index in 0..a_values.len() {
            let mut plus = a_values;
            let mut minus = a_values;
            plus[index] += h;
            minus[index] -= h;
            close(
                ga.cells()[index].get(),
                (objective(&plus, &b_values) - objective(&minus, &b_values)) / (2.0 * h),
            );
        }
        for index in 0..b_values.len() {
            let mut plus = b_values;
            let mut minus = b_values;
            plus[index] += h;
            minus[index] -= h;
            close(
                gb.cells()[index].get(),
                (objective(&a_values, &plus) - objective(&a_values, &minus)) / (2.0 * h),
            );
        }
    }
}

#[test]
fn upstream_shape_mismatch_precedes_budget() {
    let a = t(&[1.0, 2.0], &[1, 2]);
    let b = t(&[3.0, 4.0], &[1, 2]);
    let wrong = t(&[1.0], &[1]);
    assert_eq!(
        pairwise_backward(
            PairwiseMetric::Euclidean,
            &a,
            &b,
            &wrong,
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
fn empty_row_sets_produce_bounded_empty_outputs() {
    let a = t(&[], &[0, 3]);
    let b = t(&[1.0, 2.0, 3.0], &[1, 3]);
    for metric in [
        PairwiseMetric::SquaredEuclidean,
        PairwiseMetric::Euclidean,
        PairwiseMetric::CosineSimilarity,
    ] {
        assert_eq!(
            pairwise(
                metric,
                &a,
                &b,
                TensorLimits {
                    max_steps: 0,
                    max_vector_bytes: 0
                }
            )
            .unwrap(),
            t(&[], &[0, 1])
        );
    }
}

#[test]
fn generated_metric_outputs_are_finite() {
    for left_rows in 1..5 {
        for right_rows in 1..5 {
            let a = t(
                &(0..left_rows * 3)
                    .map(|i| i as f64 / 7.0 + 0.25)
                    .collect::<Vec<_>>(),
                &[left_rows, 3],
            );
            let b = t(
                &(0..right_rows * 3)
                    .map(|i| i as f64 / 5.0 + 0.5)
                    .collect::<Vec<_>>(),
                &[right_rows, 3],
            );
            for metric in [
                PairwiseMetric::SquaredEuclidean,
                PairwiseMetric::Euclidean,
                PairwiseMetric::CosineSimilarity,
            ] {
                let result = pairwise(metric, &a, &b, LIMITS).unwrap();
                assert_eq!(result.shape(), &[left_rows, right_rows]);
                assert!(result.cells().iter().all(|v| v.get().is_finite()));
            }
        }
    }
}
