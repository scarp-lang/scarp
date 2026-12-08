use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{loss_binary, loss_binary_backward, TensorLimits, TensorLoss},
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 1_000_000,
    max_vector_bytes: 100_000,
};

fn tensor(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn adjoint(
    op: TensorLoss,
    prediction: f64,
    target: f64,
    seed: f64,
) -> Result<(f64, f64), DiagnosticKind> {
    let (left, right) = loss_binary_backward(
        op,
        &tensor(&[prediction], &[1]),
        &tensor(&[target], &[1]),
        &tensor(&[seed], &[1]),
        LIMITS,
    )
    .map_err(|error| error.kind)?;
    Ok((left.cells()[0].get(), right.cells()[0].get()))
}

#[test]
fn squared_adjoint_keeps_a_finite_upstream_weighted_residual() {
    let max = f64::MAX;
    let subnormal = f64::from_bits(1);
    let tiny_recovered = f64::from_bits(2.0_f64.powi(-48).to_bits() - 1);
    for (prediction, target, seed, expected) in [
        (max, 0.0, 0.5, max),
        (max, -max, 0.25, max),
        (-max, max, -0.25, max),
        (max, -max, subnormal, tiny_recovered),
        (max, -max, -subnormal, -tiny_recovered),
    ] {
        assert_eq!(
            adjoint(TensorLoss::SquaredError, prediction, target, seed),
            Ok((expected, -expected))
        );
    }
    for (prediction, target, seed) in [(max, 0.0, 1.0), (max, -max, -0.5), (-max, max, f64::MAX)] {
        assert_eq!(
            adjoint(TensorLoss::SquaredError, prediction, target, seed),
            Err(DiagnosticKind::NonFiniteNumber)
        );
    }
}

#[test]
fn bounded_local_derivatives_need_no_finite_unweighted_loss() {
    let max = f64::MAX;
    for op in [
        TensorLoss::AbsoluteError,
        TensorLoss::Huber,
        TensorLoss::LogCosh,
    ] {
        assert_eq!(adjoint(op, max, -max, 3.0), Ok((3.0, -3.0)));
        assert_eq!(adjoint(op, -max, max, 3.0), Ok((-3.0, 3.0)));
        assert_eq!(adjoint(op, max, -max, -max), Ok((-max, max)));
        assert_eq!(adjoint(op, max, max, max), Ok((0.0, 0.0)));
        let error =
            loss_binary(op, &tensor(&[max], &[1]), &tensor(&[-max], &[1]), LIMITS).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::NonFiniteNumber);
    }
}

#[test]
fn zero_seed_skips_range_but_not_probability_validation() {
    for op in [
        TensorLoss::SquaredError,
        TensorLoss::AbsoluteError,
        TensorLoss::Huber,
        TensorLoss::LogCosh,
    ] {
        for seed in [0.0, -0.0] {
            assert_eq!(adjoint(op, f64::MAX, -f64::MAX, seed), Ok((0.0, 0.0)));
        }
    }
    assert_eq!(
        adjoint(TensorLoss::BinaryCrossEntropyWithLogits, 0.0, 1.25, 0.0),
        Err(DiagnosticKind::NumericDomain)
    );
}

#[test]
fn tight_bce_exp_tail_is_weighted_before_rounding() {
    let op = TensorLoss::BinaryCrossEntropyWithLogits;
    // High precision decimal reference rounded to f64, evaluated using
    // the exact f64 upstream, not an idealized mathematical 10^300.
    for (logit, expected) in [
        (720.0, 2.032230802424293e-13),
        (745.0, 2.822350730471937e-24),
        (750.0, 1.9016849634750064e-26),
        (1_000.0, 5.075958897549457e-135),
    ] {
        for seed in [1e300, -1e300] {
            let magnitude = f64::copysign(expected, seed);
            for (x, y, expected) in [(-logit, 0.0, magnitude), (logit, 1.0, -magnitude)] {
                let (dp, dy) = adjoint(op, x, y, seed).unwrap();
                assert!(
                    (dp / expected - 1.0).abs() < 3e-15,
                    "{logit}: {dp:e} vs {expected:e}"
                );
                assert_eq!(dy, -x * seed);
            }
        }
    }
    let subnormal = f64::from_bits(1);
    assert_eq!(
        adjoint(op, subnormal, 0.5, 4.0),
        Ok((subnormal, -4.0 * subnormal))
    );
    assert_eq!(
        adjoint(op, -subnormal, 0.5, 4.0),
        Ok((-subnormal, 4.0 * subnormal))
    );
    // Even the final label adjoint must remain finite.
    assert_eq!(
        adjoint(op, 1_000.0, 1.0, f64::MAX),
        Err(DiagnosticKind::NonFiniteNumber)
    );
}

#[test]
fn broadcast_weights_recover_independent_left_and_right_shapes() {
    let max = f64::MAX;
    let prediction = tensor(&[max, -max], &[2, 1]);
    let target = tensor(&[-max, max], &[2]);
    let seed = tensor(&[0.25, 3.0, -4.0, 0.25], &[2, 2]);
    let (left, right) = loss_binary_backward(
        TensorLoss::SquaredError,
        &prediction,
        &target,
        &seed,
        LIMITS,
    )
    .unwrap();
    assert_eq!(left, tensor(&[max, -max], &[2, 1]));
    assert_eq!(right, tensor(&[-max, max], &[2]));
}
