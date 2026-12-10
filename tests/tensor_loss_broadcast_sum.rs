use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{loss_binary_backward, TensorLimits, TensorLoss},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 1_000_000,
    max_vector_bytes: 1_000_000,
};

fn gradients(
    terms: &[f64],
    scalar_prediction: bool,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor), DiagnosticKind> {
    let (prediction, target) = if scalar_prediction {
        (
            NumericTensor::new(&[1.0], &[1]).unwrap(),
            NumericTensor::new(&vec![0.0; terms.len()], &[terms.len()]).unwrap(),
        )
    } else {
        (
            NumericTensor::new(&vec![1.0; terms.len()], &[terms.len()]).unwrap(),
            NumericTensor::new(&[0.0], &[1]).unwrap(),
        )
    };
    loss_binary_backward(
        TensorLoss::AbsoluteError,
        &prediction,
        &target,
        &NumericTensor::new(terms, &[terms.len()]).unwrap(),
        limits,
    )
    .map_err(|error| error.kind)
}

fn both_orders(terms: &[f64], expected: f64) {
    let (left, right) = gradients(terms, true, LIMITS).unwrap();
    assert_eq!(left.shape(), &[1]);
    assert_eq!(left.cells()[0].get(), expected);
    assert_eq!(right.shape(), &[terms.len()]);
    for (cell, term) in right.cells().iter().zip(terms) {
        assert_eq!(cell.get(), -term);
    }
    let (left, right) = gradients(terms, false, LIMITS).unwrap();
    assert_eq!(left.shape(), &[terms.len()]);
    assert_eq!(right.shape(), &[1]);
    assert_eq!(right.cells()[0].get(), -expected);
    for (cell, term) in left.cells().iter().zip(terms) {
        assert_eq!(cell.get(), *term);
    }
}

#[test]
fn wide_cancellation_preserves_the_least_subnormal_either_way() {
    let max = f64::MAX;
    let least = f64::from_bits(1);
    for sign in [1.0, -1.0] {
        both_orders(
            &[sign * max, sign * max, -sign * max, -sign * max, least],
            least,
        );
        both_orders(
            &[sign * max, sign * max, -least, -sign * max, -sign * max],
            -least,
        );
        both_orders(
            &[
                least,
                sign * max,
                sign * max,
                -sign * max,
                -sign * max,
                -least,
            ],
            0.0,
        );
    }
}

#[test]
fn wide_replay_rounds_ties_to_even_across_binades() {
    let max = f64::MAX;
    let half_ulp_at_one = f64::EPSILON * 0.5;
    let least = f64::from_bits(1);
    let next_one = f64::from_bits(1.0_f64.to_bits() + 1);
    let second_one = f64::from_bits(1.0_f64.to_bits() + 2);
    let last_small = f64::from_bits(2.0_f64.to_bits() - 1);
    both_orders(&[max, max, -max, -max, 1.0, half_ulp_at_one], 1.0);
    both_orders(
        &[max, max, -max, -max, 1.0, half_ulp_at_one, least],
        next_one,
    );
    both_orders(
        &[max, max, -max, -max, next_one, half_ulp_at_one],
        second_one,
    );
    both_orders(&[max, max, -max, -max, last_small, half_ulp_at_one], 2.0);
    both_orders(
        &[max, max, -max, -max, f64::from_bits((1 << 52) - 1), least],
        f64::MIN_POSITIVE,
    );
}

#[test]
fn true_overflow_is_not_clamped_to_finite() {
    let max = f64::MAX;
    let half_ulp = f64::from_bits((970 + 1023) << 52);
    let below = f64::from_bits(half_ulp.to_bits() - 1);
    both_orders(&[max, max, -max, below], max);
    for sign in [1.0, -1.0] {
        assert_eq!(
            gradients(
                &[sign * max, sign * max, -sign * max, sign * half_ulp],
                true,
                LIMITS
            ),
            Err(DiagnosticKind::NonFiniteNumber)
        );
    }
}

#[test]
fn only_exceptional_replay_charges_extra_steps_not_extra_vector_bytes() {
    let max = f64::MAX;
    let terms = [max, max, -max, -max];
    let fast_terms = [max, -max, max, -max];
    let output_bytes = 5 * std::mem::size_of::<f64>();
    let mut limits = TensorLimits {
        max_steps: 100,
        max_vector_bytes: output_bytes,
    };
    assert!(gradients(&fast_terms, true, limits).is_ok());
    assert_eq!(
        gradients(&terms, true, limits),
        Err(DiagnosticKind::ExecutionLimit)
    );
    limits.max_steps = 10_000;
    assert!(gradients(&terms, true, limits).is_ok());
    limits.max_vector_bytes -= 1;
    assert_eq!(
        gradients(&terms, true, limits),
        Err(DiagnosticKind::VectorBudget)
    );
}

#[test]
fn a_true_invalid_local_term_is_not_hidden_by_a_replay_budget() {
    let prediction = NumericTensor::new(&[f64::MAX], &[1]).unwrap();
    let target = NumericTensor::new(&[-f64::MAX], &[1]).unwrap();
    let seed = NumericTensor::new(&[1.0], &[1]).unwrap();
    let tight = TensorLimits {
        max_steps: 32,
        max_vector_bytes: 16,
    };
    assert_eq!(
        loss_binary_backward(TensorLoss::SquaredError, &prediction, &target, &seed, tight)
            .unwrap_err()
            .kind,
        DiagnosticKind::NonFiniteNumber
    );
}

#[test]
fn largest_broadcast_is_still_bounded_under_many_carries() {
    const N: usize = 65_536;
    let max = f64::MAX;
    let mut terms = vec![max; N];
    terms[N / 2..].fill(-max);
    terms[N - 1] = f64::from_bits(1);
    let limits = TensorLimits {
        max_steps: 10_000_000,
        max_vector_bytes: (N + 1) * 8,
    };
    let (left, right) = gradients(&terms, true, limits).unwrap();
    assert_eq!(right.shape(), &[N]);
    assert_eq!(left.cells()[0].get(), max);
}

#[test]
fn overflowed_prefix_does_not_mask_a_later_invalid_local_term() {
    let prediction = NumericTensor::new(&[1.0], &[1]).unwrap();
    let limits = TensorLimits {
        max_steps: 100,
        max_vector_bytes: 4 * 8,
    };
    for (loss, targets, seeds, expected) in [
        (
            TensorLoss::BinaryCrossEntropyWithLogits,
            [0.0, 0.0, 2.0],
            [f64::MAX, f64::MAX, 0.0],
            DiagnosticKind::NumericDomain,
        ),
        (
            TensorLoss::SquaredError,
            [0.0, 0.0, f64::MAX],
            [0.5 * f64::MAX, 0.5 * f64::MAX, 1.0],
            DiagnosticKind::NonFiniteNumber,
        ),
    ] {
        let target = NumericTensor::new(&targets, &[3]).unwrap();
        let seed = NumericTensor::new(&seeds, &[3]).unwrap();
        for max_steps in [limits.max_steps, 10_000] {
            let result = loss_binary_backward(
                loss,
                &prediction,
                &target,
                &seed,
                TensorLimits {
                    max_steps,
                    ..limits
                },
            );
            assert_eq!(
                result.unwrap_err().kind,
                expected,
                "{loss:?} with {max_steps} steps"
            );
        }
    }
}
