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

#[test]
fn squared_vjp_preserves_small_differences_with_enormous_upstream() {
    let tiny = f64::from_bits(1);
    let a = t(&[tiny, 0.0, -0.25, f64::MAX], &[1, 4]);
    let b = t(&[0.0, 0.0, 0.0, f64::MAX], &[1, 4]);
    let g = t(&[f64::MAX], &[1, 1]);
    let (left, right) =
        pairwise_backward(PairwiseMetric::SquaredEuclidean, &a, &b, &g, LIMITS).unwrap();
    let positive = 2.0 * (f64::MAX * tiny);
    assert_eq!(left, t(&[positive, 0.0, -f64::MAX / 2.0, 0.0], &[1, 4]));
    assert_eq!(right, t(&[-positive, 0.0, f64::MAX / 2.0, 0.0], &[1, 4]));
    assert!(positive > 0.0);
}

#[test]
fn squared_vjp_weights_differences_beyond_the_finite_range_before_doubling() {
    let a = t(&[f64::MAX, -f64::MAX, 3.0], &[1, 3]);
    let b = t(&[-f64::MAX, f64::MAX, 1.0], &[1, 3]);
    let metric = PairwiseMetric::SquaredEuclidean;
    // The unweighted squared distance is still a genuine out-of-range result.
    assert_eq!(
        pairwise(metric, &a, &b, LIMITS).unwrap_err().kind,
        Kind::NonFiniteNumber
    );
    for weight in [0.25, -0.25, f64::from_bits(1)] {
        let g = t(&[weight], &[1, 1]);
        let (left, right) = pairwise_backward(metric, &a, &b, &g, LIMITS).unwrap();
        let big = (4.0 * weight) * f64::MAX;
        let small = 4.0 * weight;
        assert_eq!(left, t(&[big, -big, small], &[1, 3]));
        assert_eq!(right, t(&[-big, big, -small], &[1, 3]));
    }
}

#[test]
fn squared_vjp_retains_real_overflow_zero_weight_and_vector_budget() {
    let a = t(&[f64::MAX], &[1, 1]);
    let b = t(&[-f64::MAX], &[1, 1]);
    let metric = PairwiseMetric::SquaredEuclidean;
    for weight in [0.5, -0.5, f64::MAX] {
        assert_eq!(
            pairwise_backward(metric, &a, &b, &t(&[weight], &[1, 1]), LIMITS)
                .unwrap_err()
                .kind,
            Kind::NonFiniteNumber
        );
    }
    let zero = t(&[0.0], &[1, 1]);
    let (left, right) = pairwise_backward(metric, &a, &b, &zero, LIMITS).unwrap();
    assert_eq!((left, right), (zero.clone(), zero));
    assert_eq!(
        pairwise_backward(
            metric,
            &a,
            &b,
            &t(&[0.25], &[1, 1]),
            TensorLimits {
                max_steps: 28,
                max_vector_bytes: 15
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn cosine_vjp_compensates_extreme_scales_at_both_ends() {
    let metric = PairwiseMetric::CosineSimilarity;
    let tiny = f64::from_bits(1);
    let min_normal = f64::MIN_POSITIVE;
    for (left_scale, right_scale, weight, left_gradient, right_gradient) in [
        (tiny, tiny, tiny, 1.0, 1.0),
        (
            tiny,
            min_normal,
            f64::from_bits(3),
            3.0,
            3.0 * 2.0_f64.powi(-52),
        ),
        (f64::MAX, f64::MAX, f64::MAX, 1.0, 1.0),
        (min_normal, tiny, -tiny, -2.0_f64.powi(-52), -1.0),
        (f64::MAX, 1.0, f64::MAX, 1.0, f64::MAX),
    ] {
        let a = t(&[left_scale, 0.0], &[1, 2]);
        let b = t(&[0.0, right_scale], &[1, 2]);
        let g = t(&[weight], &[1, 1]);
        let (left, right) = pairwise_backward(metric, &a, &b, &g, LIMITS).unwrap();
        assert_eq!(left, t(&[0.0, left_gradient], &[1, 2]));
        assert_eq!(right, t(&[right_gradient, 0.0], &[1, 2]));
        let (swapped_right, swapped_left) = pairwise_backward(metric, &b, &a, &g, LIMITS).unwrap();
        assert_eq!((swapped_left, swapped_right), (left, right));
    }
}

#[test]
fn cosine_vjp_at_tiny_parallel_rows_does_not_construct_an_infinite_derivative() {
    let minimum = f64::from_bits(1);
    let x = t(&[minimum, 0.0], &[1, 2]);
    let positive = t(&[minimum, 0.0], &[1, 2]);
    let negative = t(&[-minimum, 0.0], &[1, 2]);
    let metric = PairwiseMetric::CosineSimilarity;
    for y in [positive, negative] {
        let weight = t(&[f64::MAX], &[1, 1]);
        let (left, right) = pairwise_backward(metric, &x, &y, &weight, LIMITS).unwrap();
        assert_eq!(left, t(&[0.0, 0.0], &[1, 2]));
        assert_eq!(right, left);
    }
    let other = t(&[0.0, minimum], &[1, 2]);
    let weight = t(&[1.0], &[1, 1]);
    assert_eq!(
        pairwise_backward(metric, &x, &other, &weight, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
}

fn exact_binary_power(exponent: i32) -> f64 {
    match exponent {
        ..=-1075 => 0.0,
        -1074..=-1023 => f64::from_bits(1_u64 << (exponent + 1074)),
        -1022..=1023 => f64::from_bits(((exponent + 1023) as u64) << 52),
        _ => f64::INFINITY,
    }
}

#[test]
fn cosine_vjp_matches_exact_weight_over_scale_across_binary64_exponents() {
    // The orthogonal basis rows have unit normalized norms, so each
    // nonzero derivative is exactly ±2^(weight_exp - row_exp).
    let exponents = [-1074, -1073, -1040, -1022, -511, -51, 0, 51, 512, 1023];
    let metric = PairwiseMetric::CosineSimilarity;
    for left_exp in exponents {
        let a = t(&[exact_binary_power(left_exp), 0.0], &[1, 2]);
        for right_exp in exponents {
            let b = t(&[0.0, exact_binary_power(right_exp)], &[1, 2]);
            for weight_exp in exponents {
                for sign in [-1.0, 1.0] {
                    let g = t(&[sign * exact_binary_power(weight_exp)], &[1, 1]);
                    let left = exact_binary_power(weight_exp - left_exp);
                    let right = exact_binary_power(weight_exp - right_exp);
                    let result = pairwise_backward(metric, &a, &b, &g, LIMITS);
                    if !left.is_finite() || !right.is_finite() {
                        assert_eq!(result.unwrap_err().kind, Kind::NonFiniteNumber);
                    } else {
                        let (left_actual, right_actual) = result.unwrap();
                        assert_eq!(left_actual, t(&[0.0, sign * left], &[1, 2]));
                        assert_eq!(right_actual, t(&[sign * right, 0.0], &[1, 2]));
                    }
                }
            }
        }
    }
}

#[test]
fn euclidean_vjp_can_weight_unrepresentable_forward_distance() {
    let metric = PairwiseMetric::Euclidean;
    let smallest = f64::from_bits(1);
    let a = t(&[f64::MAX, 3.0 * smallest, 0.0], &[1, 3]);
    let b = t(&[-f64::MAX, 0.0, 3.0 * smallest], &[1, 3]);
    let g = t(&[f64::MAX], &[1, 1]);
    assert_eq!(
        pairwise(metric, &a, &b, LIMITS).unwrap_err().kind,
        Kind::NonFiniteNumber,
    );
    let (left, right) = pairwise_backward(metric, &a, &b, &g, LIMITS).unwrap();
    let expected = f64::from_bits(2); // 1.5 least units rounds to even.
    assert_eq!(left, t(&[f64::MAX, expected, -expected], &[1, 3]));
    assert_eq!(right, t(&[-f64::MAX, -expected, expected], &[1, 3]));
    let (swapped_right, swapped_left) = pairwise_backward(metric, &b, &a, &g, LIMITS).unwrap();
    assert_eq!((swapped_left, swapped_right), (left, right));
}

#[test]
fn euclidean_vjp_preserves_weighted_tiny_direction_components() {
    let metric = PairwiseMetric::Euclidean;
    for (major_exp, minor_exp) in [(1023, -1074), (1000, -900), (600, -600), (900, -300)] {
        let major = exact_binary_power(major_exp);
        let minor = exact_binary_power(minor_exp);
        assert_eq!(minor / major, 0.0, "exercise intermediate underflow");
        let a = t(&[major, minor, 0.0], &[1, 3]);
        let b = t(&[0.0, 0.0, minor], &[1, 3]);
        let g = t(&[-major], &[1, 1]);
        let (left, right) = pairwise_backward(metric, &a, &b, &g, LIMITS).unwrap();
        assert_eq!(left, t(&[-major, -minor, minor], &[1, 3]));
        assert_eq!(right, t(&[major, minor, -minor], &[1, 3]));
    }
}

#[test]
fn weighted_euclidean_overflow_path_preserves_limits_and_two_component_direction() {
    let metric = PairwiseMetric::Euclidean;
    let a = t(&[f64::MAX, -f64::MAX], &[1, 2]);
    let b = t(&[-f64::MAX, f64::MAX], &[1, 2]);
    let weight = t(&[2.0], &[1, 1]);
    let limits = TensorLimits {
        max_steps: 44,
        max_vector_bytes: 32,
    };
    let (left, right) = pairwise_backward(metric, &a, &b, &weight, limits).unwrap();
    let expected = 2.0_f64.sqrt();
    for (tensor, signs) in [(left, [1.0, -1.0]), (right, [-1.0, 1.0])] {
        for (cell, sign) in tensor.cells().iter().zip(signs) {
            assert!((cell.get() - sign * expected).abs() < 4.0 * f64::EPSILON);
        }
    }
    for (max_steps, max_vector_bytes, error) in
        [(43, 32, Kind::ExecutionLimit), (44, 31, Kind::VectorBudget)]
    {
        assert_eq!(
            pairwise_backward(
                metric,
                &a,
                &b,
                &weight,
                TensorLimits {
                    max_steps,
                    max_vector_bytes,
                },
            )
            .unwrap_err()
            .kind,
            error,
        );
    }

    let a = t(&[f64::MAX], &[1, 1]);
    let b = t(&[-f64::MAX, -f64::MAX], &[2, 1]);
    let weights = t(&[f64::MAX, f64::MAX], &[1, 2]);
    assert_eq!(
        pairwise_backward(metric, &a, &b, &weights, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
}

#[test]
fn cosine_vjp_validates_only_pairs_with_nonzero_upstream() {
    let metric = PairwiseMetric::CosineSimilarity;
    let a = t(&[0.0, 0.0, 1.0, 0.0], &[2, 2]);
    let b = t(&[0.0, 1.0, 0.0, 0.0], &[2, 2]);
    let selected = t(&[0.0, 0.0, 2.0, 0.0], &[2, 2]);
    let (left, right) = pairwise_backward(metric, &a, &b, &selected, LIMITS).unwrap();
    assert_eq!(left, t(&[0.0, 0.0, 0.0, 2.0], &[2, 2]));
    assert_eq!(right, t(&[2.0, 0.0, 0.0, 0.0], &[2, 2]));
    for touched in [
        t(&[1.0, 0.0, 2.0, 0.0], &[2, 2]),
        t(&[0.0, 0.0, 2.0, 1.0], &[2, 2]),
    ] {
        assert_eq!(
            pairwise_backward(metric, &a, &b, &touched, LIMITS)
                .unwrap_err()
                .kind,
            Kind::NumericDomain,
        );
    }
}

#[test]
fn squared_pairwise_adjoint_recovers_both_sides_after_wide_cancellation() {
    let tiny = f64::from_bits(1);
    for magnitude in [f64::MAX / 2.0, f64::MAX] {
        let left = t(&[1.0; 5], &[5, 1]);
        let right = t(&[0.0; 5], &[5, 1]);
        let signs = [1.0, 1.0, -1.0, -1.0];
        let mut gradients = [0.0; 25];
        for (row, &a) in signs.iter().enumerate() {
            for (column, &b) in signs.iter().enumerate() {
                gradients[row * 5 + column] = magnitude * a * b;
            }
        }
        gradients[24] = tiny;
        let upstream = t(&gradients, &[5, 5]);
        let (dl, dr) = pairwise_backward(
            PairwiseMetric::SquaredEuclidean,
            &left,
            &right,
            &upstream,
            LIMITS,
        )
        .unwrap();
        assert_eq!(dl, t(&[0.0, 0.0, 0.0, 0.0, 2.0 * tiny], &[5, 1]));
        assert_eq!(dr, t(&[0.0, 0.0, 0.0, 0.0, -2.0 * tiny], &[5, 1]));
    }
}

#[test]
fn squared_pairwise_adjoint_replays_exact_products_when_differences_overflow() {
    let left = t(&[f64::MAX; 2], &[2, 1]);
    let right = t(&[-f64::MAX; 2], &[2, 1]);
    let upstream = t(&[1.0, -1.0, -1.0, 1.0], &[2, 2]);
    let zero = t(&[0.0; 2], &[2, 1]);
    let metric = PairwiseMetric::SquaredEuclidean;
    assert_eq!(
        pairwise_backward(metric, &left, &right, &upstream, LIMITS).unwrap(),
        (zero.clone(), zero),
    );
    let limits = TensorLimits {
        max_steps: 108,
        max_vector_bytes: 32,
    };
    assert_eq!(
        pairwise_backward(metric, &left, &right, &upstream, limits)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit,
    );
    assert_eq!(
        pairwise_backward(metric, &left, &right, &t(&[1.0; 4], &[2, 2]), LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
}
