use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        classification::{softmax_cross_entropy, softmax_cross_entropy_backward},
        TensorLimits,
    },
    value::NumericTensor,
};

#[test]
fn confident_cross_entropy_weights_vanishing_tails_before_target_conservation() {
    let logits = t(&[0.0, -800.0, -1400.0, -1600.0], &[1, 4]);
    let weight = 2.0_f64.powi(1000);
    let exact = TensorLimits {
        max_steps: 88,
        max_vector_bytes: 32,
    };
    for sign in [-1.0, 1.0] {
        let upstream = t(&[sign * weight], &[1]);
        let out = softmax_cross_entropy_backward(&logits, &[0], 0.0, &upstream, exact).unwrap();
        let grad = out.cells().iter().map(|v| v.get()).collect::<Vec<_>>();
        // Decimal references use 2^1000 * exp(-x). The tiny total
        // partition correction cannot change these binary64 results.
        assert_eq!(grad[1].signum(), sign);
        assert_eq!(grad[2].signum(), sign);
        assert!(grad[1].abs().to_bits().abs_diff(0x364c_b83c_5252_2378) <= 7);
        assert!(grad[2].abs().to_bits().abs_diff(0x0032_b9c3_3b18_b060) <= 7);
        assert_eq!(grad[3], 0.0);
        assert_eq!(grad[0], -(grad[1] + grad[2]));
        assert_eq!(
            softmax_cross_entropy_backward(
                &logits,
                &[0],
                0.0,
                &upstream,
                TensorLimits {
                    max_steps: 87,
                    ..exact
                },
            )
            .unwrap_err()
            .kind,
            Kind::ExecutionLimit
        );
    }
    // A unit cotangent cannot rescue these tails. The existing work cap
    // and all-zero answer remain sufficient without the retry.
    let one = t(&[1.0], &[1]);
    let ordinary = TensorLimits {
        max_steps: 56,
        ..exact
    };
    assert_eq!(
        softmax_cross_entropy_backward(&logits, &[0], 0.0, &one, ordinary).unwrap(),
        t(&[0.0; 4], &[1, 4])
    );
}

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 8_000_000,
    max_vector_bytes: 2_000_000,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-7 * b.abs().max(1.0), "{a} != {b}");
}

fn dot(a: &NumericTensor, b: &NumericTensor) -> f64 {
    a.cells()
        .iter()
        .zip(b.cells())
        .map(|(x, y)| x.get() * y.get())
        .sum()
}

#[test]
fn uniform_logits_have_log_class_count_loss() {
    let logits = t(&[0.0; 6], &[2, 3]);
    let loss = softmax_cross_entropy(&logits, &[0, 2], 0.0, LIMITS).unwrap();
    for value in loss.cells() {
        close(value.get(), 3.0_f64.ln());
    }
}

#[test]
fn stable_extreme_logits_do_not_overflow_softmax() {
    let logits = t(&[f64::MAX, 0.0, -f64::MAX], &[1, 3]);
    assert_eq!(
        softmax_cross_entropy(&logits, &[0], 0.0, LIMITS).unwrap(),
        t(&[0.0], &[1])
    );
}

#[test]
fn label_smoothing_changes_target_distribution() {
    let logits = t(&[2.0, 0.0], &[1, 2]);
    let unsmoothed = softmax_cross_entropy(&logits, &[0], 0.0, LIMITS).unwrap();
    let smoothed = softmax_cross_entropy(&logits, &[0], 0.2, LIMITS).unwrap();
    assert!(smoothed.cells()[0].get() > unsmoothed.cells()[0].get());
}

#[test]
fn gradient_rows_sum_to_zero() {
    let logits = t(&[1.0, 2.0, 3.0, -1.0, 0.5, 4.0], &[2, 3]);
    let upstream = t(&[1.0, -2.0], &[2]);
    for smooth in [0.0, 0.1, 0.5] {
        let gradient =
            softmax_cross_entropy_backward(&logits, &[2, 0], smooth, &upstream, LIMITS).unwrap();
        for row in 0..2 {
            close(
                gradient.cells()[row * 3..row * 3 + 3]
                    .iter()
                    .map(|value| value.get())
                    .sum(),
                0.0,
            );
        }
    }
}

#[test]
fn backward_matches_finite_differences_with_and_without_smoothing() {
    let values = [1.0, -2.0, 0.5, 3.0, 0.25, -1.5];
    let upstream = t(&[0.75, -1.25], &[2]);
    let targets = [2, 0];
    let h = 1e-6;
    for smooth in [0.0, 0.15] {
        let logits = t(&values, &[2, 3]);
        let gradient =
            softmax_cross_entropy_backward(&logits, &targets, smooth, &upstream, LIMITS).unwrap();
        for index in 0..values.len() {
            let mut plus = values;
            let mut minus = values;
            plus[index] += h;
            minus[index] -= h;
            let objective = |cells: &[f64]| {
                dot(
                    &softmax_cross_entropy(&t(cells, &[2, 3]), &targets, smooth, LIMITS).unwrap(),
                    &upstream,
                )
            };
            close(
                gradient.cells()[index].get(),
                (objective(&plus) - objective(&minus)) / (2.0 * h),
            );
        }
    }
}

#[test]
fn invalid_target_and_smoothing_precede_budget() {
    let logits = t(&[1.0, 2.0], &[1, 2]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        softmax_cross_entropy(&logits, &[2], 0.0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorIndex
    );
    for smooth in [-0.1, 1.0, f64::NAN] {
        assert_eq!(
            softmax_cross_entropy(&logits, &[0], smooth, zero)
                .unwrap_err()
                .kind,
            Kind::NumericDomain
        );
    }
}

#[test]
fn empty_batch_is_valid_but_nonempty_zero_class_batch_is_not() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        softmax_cross_entropy(&t(&[], &[0, 3]), &[], 0.0, zero).unwrap(),
        t(&[], &[0])
    );
    assert_eq!(
        softmax_cross_entropy(&t(&[], &[2, 0]), &[0, 0], 0.0, zero)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
}

#[test]
fn backward_requires_one_upstream_per_example() {
    let logits = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert_eq!(
        softmax_cross_entropy_backward(
            &logits,
            &[0, 1],
            0.0,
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
fn generated_losses_and_gradients_are_finite() {
    for batch in 1..6 {
        for classes in 1..7 {
            let logits = t(
                &(0..batch * classes)
                    .map(|i| (i % 11) as f64 - 5.0)
                    .collect::<Vec<_>>(),
                &[batch, classes],
            );
            let targets: Vec<usize> = (0..batch).map(|row| row % classes).collect();
            let loss = softmax_cross_entropy(&logits, &targets, 0.1, LIMITS).unwrap();
            let upstream = t(&vec![1.0; batch], &[batch]);
            let gradient =
                softmax_cross_entropy_backward(&logits, &targets, 0.1, &upstream, LIMITS).unwrap();
            assert!(loss.cells().iter().all(|v| v.get().is_finite()));
            assert!(gradient.cells().iter().all(|v| v.get().is_finite()));
        }
    }
}

fn relative(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= expected.abs() * 8.0 * f64::EPSILON,
        "{actual:e} != {expected:e}"
    );
}

#[test]
fn loss_is_shift_invariant_even_when_partition_rounds_to_maximum() {
    // The offset's ULP is 2, larger than log(1 + exp(-2) + exp(-4)).
    let offset = 2.0_f64.powi(53);
    for smooth in [0.0, 0.25, 0.75] {
        let row = t(&[0.0, -2.0, -4.0], &[1, 3]);
        let shifted = t(&[offset, offset - 2.0, offset - 4.0], &[1, 3]);
        for target in [0, 1, 2] {
            assert_eq!(
                softmax_cross_entropy(&row, &[target], smooth, LIMITS).unwrap(),
                softmax_cross_entropy(&shifted, &[target], smooth, LIMITS).unwrap()
            );
        }
    }
}

#[test]
fn large_uniform_logits_retain_the_log_class_count() {
    for offset in [-f64::MAX, f64::MAX] {
        let logits = t(&[offset; 3], &[1, 3]);
        for smooth in [0.0, 0.5, 0.99] {
            relative(
                softmax_cross_entropy(&logits, &[2], smooth, LIMITS)
                    .unwrap()
                    .cells()[0]
                    .get(),
                3.0_f64.ln(),
            );
        }
    }
}

#[test]
fn confident_prediction_keeps_rare_loss_and_both_gradient_components() {
    let logits = t(&[10.0, -30.0], &[1, 2]);
    let tail = (-40.0_f64).exp();
    let upstream = t(&[-2.0], &[1]);
    relative(
        softmax_cross_entropy(&logits, &[0], 0.0, LIMITS)
            .unwrap()
            .cells()[0]
            .get(),
        tail.ln_1p(),
    );
    let gradient = softmax_cross_entropy_backward(&logits, &[0], 0.0, &upstream, LIMITS).unwrap();
    let component = 2.0 * tail / (1.0 + tail);
    relative(gradient.cells()[0].get(), component);
    relative(gradient.cells()[1].get(), -component);
}

#[test]
fn smoothing_can_weight_an_overflowing_gap_into_range() {
    let logits = t(&[f64::MAX, -f64::MAX], &[1, 2]);
    // The low class's uniform weight is one quarter.
    relative(
        softmax_cross_entropy(&logits, &[0], 0.5, LIMITS)
            .unwrap()
            .cells()[0]
            .get(),
        f64::MAX * 0.5,
    );
    // With the low class as the target, its combined weight is 0.625.
    assert!(softmax_cross_entropy(&logits, &[1], 0.75, LIMITS).is_err());
}

#[test]
fn arbitrarily_small_smoothing_survives_weighting_a_huge_gap() {
    let logits = t(&[f64::MAX, -f64::MAX], &[1, 2]);
    let smoothing = f64::from_bits(1);
    // Computing smoothing / class_count first would round down to zero.
    relative(
        softmax_cross_entropy(&logits, &[0], smoothing, LIMITS)
            .unwrap()
            .cells()[0]
            .get(),
        f64::MAX * smoothing,
    );
}

#[test]
fn singleton_rows_have_exactly_zero_loss_and_gradient() {
    let logits = t(&[f64::MAX, -f64::MAX], &[2, 1]);
    assert_eq!(
        softmax_cross_entropy(&logits, &[0, 0], 0.75, LIMITS).unwrap(),
        t(&[0.0; 2], &[2])
    );
    assert_eq!(
        softmax_cross_entropy_backward(&logits, &[0, 0], 0.75, &t(&[f64::MAX; 2], &[2]), LIMITS)
            .unwrap(),
        t(&[0.0; 2], &[2, 1])
    );
}
