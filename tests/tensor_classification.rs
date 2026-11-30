use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        classification::{softmax_cross_entropy, softmax_cross_entropy_backward},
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
