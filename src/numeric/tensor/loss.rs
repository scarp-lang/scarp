//! Broadcast-aware elementwise training losses and reverse-mode gradients.
//!
//! Each forward call returns a tensor rather than immediately reducing to a
//! scalar. Source programs can choose the reduction they need, and the tensor
//! graph can differentiate through the same kernels.

use std::cell::Cell;

use super::{broadcast_shape, finish, TensorLimits, MAX_TENSOR_RANK};

#[path = "loss_exact_sum.rs"]
mod exact_sum;
use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain},
    value::{finite_number, FiniteFloat, NumericTensor},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorLoss {
    SquaredError,
    AbsoluteError,
    Huber,
    LogCosh,
    BinaryCrossEntropyWithLogits,
}

impl TensorLoss {
    pub(crate) fn named(name: &str) -> Option<Self> {
        Some(match name {
            "tensor_squared_error" => Self::SquaredError,
            "tensor_absolute_error" => Self::AbsoluteError,
            "tensor_huber" => Self::Huber,
            "tensor_log_cosh" => Self::LogCosh,
            "tensor_bce_logits" => Self::BinaryCrossEntropyWithLogits,
            _ => return None,
        })
    }
}

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn count(shape: &[usize]) -> Result<usize, Diagnostic> {
    crate::value::tensor_element_count(shape)
        .ok_or_else(|| shape_error("tensor loss output exceeds shape or cell bounds"))
}

fn decode(mut flat: usize, shape: &[usize], coordinates: &mut [usize]) {
    for (axis, &extent) in shape.iter().enumerate().rev() {
        coordinates[axis] = flat % extent;
        flat /= extent;
    }
}

fn projected_offset(shape: &[usize], coordinates: &[usize]) -> usize {
    let suffix = &coordinates[coordinates.len() - shape.len()..];
    shape.iter().zip(suffix).fold(0, |offset, (&axis, &index)| {
        offset * axis + if axis == 1 { 0 } else { index }
    })
}

fn charge(budget: &mut Budget, count: usize, per_cell: u64) -> Result<(), Diagnostic> {
    let work = (count as u64).checked_mul(per_cell).ok_or_else(|| {
        Diagnostic::new(
            DiagnosticKind::ExecutionLimit,
            Span::default(),
            "tensor loss work estimate overflow",
        )
    })?;
    budget.charge(work, Span::default())
}

fn validate_target(operation: TensorLoss, target: f64, span: Span) -> Result<(), Diagnostic> {
    if operation == TensorLoss::BinaryCrossEntropyWithLogits
        && (!(0.0..=1.0).contains(&target) || !target.is_finite())
    {
        return Err(domain(
            span,
            "binary cross entropy target must be finite and in [0, 1]",
        ));
    }
    Ok(())
}

fn stable_log_cosh(difference: f64, span: Span) -> Result<f64, Diagnostic> {
    let magnitude = difference.abs();
    if magnitude <= 1.0 {
        // cosh(x) = 1 + 2*sinh(x/2)^2. Using log1p avoids
        // rounding cosh(x) to 1 (or subtracting log(2)) near zero.
        let half_sinh = (0.5 * magnitude).sinh();
        return finite_number(((2.0 * half_sinh) * half_sinh).ln_1p(), span).map(FiniteFloat::get);
    }
    // log(cosh(x)) = |x| + log1p(exp(-2|x|)) - log(2).
    // The exponential argument is never positive, so the intermediate cannot
    // overflow even when the final finite result is near f64::MAX.
    let correction = (-2.0 * magnitude).exp().ln_1p();
    finite_number(magnitude + correction - std::f64::consts::LN_2, span).map(FiniteFloat::get)
}

fn forward_cell(
    operation: TensorLoss,
    prediction: f64,
    target: f64,
    span: Span,
) -> Result<f64, Diagnostic> {
    validate_target(operation, target, span)?;
    let difference = finite_number(prediction - target, span)?.get();
    let result = match operation {
        TensorLoss::SquaredError => difference * difference,
        TensorLoss::AbsoluteError => difference.abs(),
        TensorLoss::Huber => {
            let magnitude = difference.abs();
            if magnitude <= 1.0 {
                0.5 * difference * difference
            } else {
                magnitude - 0.5
            }
        }
        TensorLoss::LogCosh => return stable_log_cosh(difference, span),
        TensorLoss::BinaryCrossEntropyWithLogits => {
            // max(x,0) - x*y + log1p(exp(-|x|)). Split the products so
            // target==0/1 does not manufacture inf-inf for extreme logits.
            let linear = if prediction >= 0.0 {
                prediction * (1.0 - target)
            } else {
                -prediction * target
            };
            linear + (-prediction.abs()).exp().ln_1p()
        }
    };
    finite_number(result, span).map(FiniteFloat::get)
}

// Keep powers of two on the upstream side only when forming the usual
// derivative would overflow. Multiplying a finite binary float by two is
// exact whenever the product is finite; the last multiply rounds once.
fn weighted_squared_gradient(prediction: f64, target: f64, upstream: f64) -> f64 {
    let difference = prediction - target;
    let derivative = 2.0 * difference;
    if derivative.is_finite() {
        upstream * derivative
    } else if difference.is_finite() {
        (2.0 * upstream) * difference
    } else {
        // An overflowing difference has opposite signs. Halving both
        // operands before subtraction retains a finite half-difference.
        // Here an overflowing scaled upstream implies true overflow.
        (4.0 * upstream) * (0.5 * prediction - 0.5 * target)
    }
}

fn weighted_bce_gradient(logit: f64, target: f64, upstream: f64) -> f64 {
    let magnitude = logit.abs();
    if magnitude <= 1.0 {
        if target == 0.5 && magnitude < 4.0 * f64::MIN_POSITIVE {
            // For these inputs the cubic correction is insignificant
            // even after weighting. Do not round x/4 before weighting.
            return logit * (0.25 * upstream);
        }
        // sigmoid(x)-1/2 = tanh(x/2)/2; center near a target of 1/2.
        return upstream * ((0.5 - target) + 0.5 * (0.5 * logit).tanh());
    }
    let exponential = (-magnitude).exp();
    let base = if logit > 0.0 { 1.0 - target } else { -target };
    let sign = if logit > 0.0 { -1.0 } else { 1.0 };
    if exponential < f64::MIN_POSITIVE {
        // 1 + exp(-|x|) already rounds to one. Splitting the exponential
        // prevents it rounding to zero or a coarse subnormal before the
        // upstream multiplier can bring it into representable range.
        let half = (-0.5 * magnitude).exp();
        return (sign * half).mul_add(half * upstream, base * upstream);
    }
    upstream * (base + sign * (exponential / (1.0 + exponential)))
}

fn local_gradients(
    operation: TensorLoss,
    prediction: f64,
    target: f64,
    upstream: f64,
    span: Span,
) -> Result<(f64, f64), Diagnostic> {
    validate_target(operation, target, span)?;
    if upstream == 0.0 {
        return Ok((0.0, 0.0));
    }
    let prediction_gradient = match operation {
        TensorLoss::SquaredError => weighted_squared_gradient(prediction, target, upstream),
        TensorLoss::AbsoluteError => {
            if prediction > target {
                upstream
            } else if prediction < target {
                -upstream
            } else {
                0.0
            }
        }
        // These derivatives have bounded limits even when the unweighted
        // residual overflows. No nonfinite residual is stored in a tensor.
        TensorLoss::Huber => upstream * (prediction - target).clamp(-1.0, 1.0),
        TensorLoss::LogCosh => upstream * (prediction - target).tanh(),
        TensorLoss::BinaryCrossEntropyWithLogits => {
            weighted_bce_gradient(prediction, target, upstream)
        }
    };
    let prediction_gradient = finite_number(prediction_gradient, span)?.get();
    let target_gradient = if operation == TensorLoss::BinaryCrossEntropyWithLogits {
        finite_number(-upstream * prediction, span)?.get()
    } else {
        -prediction_gradient
    };
    Ok((prediction_gradient, target_gradient))
}

pub fn loss_binary(
    operation: TensorLoss,
    prediction: &NumericTensor,
    target: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    loss_binary_with_budget(operation, prediction, target, &mut limits.budget())
}

pub(crate) fn loss_binary_with_budget(
    operation: TensorLoss,
    prediction: &NumericTensor,
    target: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = broadcast_shape(prediction.shape(), target.shape(), &mut shape)?;
    let shape = &shape[..rank];
    let output_count = count(shape)?;
    let span = Span::default();
    charge(
        budget,
        output_count,
        12 + rank as u64 + prediction.rank() as u64 + target.rank() as u64,
    )?;
    let mut output = buffer(output_count, budget, span)?;
    let mut coordinates = [0; MAX_TENSOR_RANK];
    let coordinates = &mut coordinates[..rank];
    for flat in 0..output_count {
        decode(flat, shape, coordinates);
        let prediction =
            prediction.cells()[projected_offset(prediction.shape(), coordinates)].get();
        let target = target.cells()[projected_offset(target.shape(), coordinates)].get();
        output.push(finite_number(
            forward_cell(operation, prediction, target, span)?,
            span,
        )?);
    }
    finish(output, shape)
}

struct GradientPlan<'a> {
    broadcast: &'a [usize],
    own: &'a [usize],
    varying_axes: [usize; MAX_TENSOR_RANK],
    varying_shape: [usize; MAX_TENSOR_RANK],
    varying_rank: usize,
    repeats: usize,
}

impl<'a> GradientPlan<'a> {
    fn new(broadcast: &'a [usize], own: &'a [usize]) -> Self {
        let mut plan = Self {
            broadcast,
            own,
            varying_axes: [0; MAX_TENSOR_RANK],
            varying_shape: [0; MAX_TENSOR_RANK],
            varying_rank: 0,
            repeats: 1,
        };
        let leading = broadcast.len() - own.len();
        for (axis, &extent) in broadcast.iter().enumerate() {
            let own_extent = axis.checked_sub(leading).map_or(1, |i| own[i]);
            if own_extent == 1 && extent != 1 {
                plan.varying_axes[plan.varying_rank] = axis;
                plan.varying_shape[plan.varying_rank] = extent;
                plan.varying_rank += 1;
                plan.repeats *= extent;
            }
        }
        plan
    }

    fn fixed_coordinates(&self, flat: usize, coordinates: &mut [usize]) {
        coordinates.fill(0);
        let leading = self.broadcast.len() - self.own.len();
        decode(flat, self.own, &mut coordinates[leading..]);
    }

    fn select_broadcast(&self, mut index: usize, coordinates: &mut [usize]) -> usize {
        for i in (0..self.varying_rank).rev() {
            let extent = self.varying_shape[i];
            coordinates[self.varying_axes[i]] = index % extent;
            index /= extent;
        }
        self.broadcast
            .iter()
            .zip(coordinates.iter())
            .fold(0, |flat, (&extent, &coordinate)| flat * extent + coordinate)
    }
}

pub fn loss_binary_backward(
    operation: TensorLoss,
    prediction: &NumericTensor,
    target: &NumericTensor,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    loss_binary_backward_with_budget(
        operation,
        prediction,
        target,
        upstream,
        &mut limits.budget(),
    )
}

pub(crate) fn loss_binary_backward_with_budget(
    operation: TensorLoss,
    prediction: &NumericTensor,
    target: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = broadcast_shape(prediction.shape(), target.shape(), &mut shape)?;
    let shape = &shape[..rank];
    let output_count = count(shape)?;
    if upstream.shape() != shape {
        return Err(shape_error(
            "tensor loss backward requires exact broadcast-output upstream shape",
        ));
    }
    let span = Span::default();
    charge(
        budget,
        prediction.len(),
        5 + prediction.rank() as u64 + 3 * rank as u64,
    )?;
    charge(
        budget,
        target.len(),
        5 + target.rank() as u64 + 3 * rank as u64,
    )?;
    charge(budget, output_count, 12)?;

    let mut prediction_output = buffer(prediction.len(), budget, span)?;
    let mut target_output = buffer(target.len(), budget, span)?;
    let inputs = AdjointInputs {
        operation,
        prediction,
        target,
        upstream,
    };
    inputs.accumulate(true, shape, &mut prediction_output, budget)?;
    inputs.accumulate(false, shape, &mut target_output, budget)?;
    Ok((
        finish(prediction_output, prediction.shape())?,
        finish(target_output, target.shape())?,
    ))
}

struct AdjointInputs<'a> {
    operation: TensorLoss,
    prediction: &'a NumericTensor,
    target: &'a NumericTensor,
    upstream: &'a NumericTensor,
}

impl AdjointInputs<'_> {
    fn accumulate(
        &self,
        for_prediction: bool,
        broadcast: &[usize],
        output: &mut Vec<FiniteFloat>,
        budget: &mut Budget,
    ) -> Result<(), Diagnostic> {
        let own = if for_prediction {
            self.prediction
        } else {
            self.target
        };
        if own.is_empty() {
            return Ok(());
        }
        if self.upstream.is_empty() {
            output.resize(own.len(), finite_number(0.0, Span::default())?);
            return Ok(());
        }
        let span = Span::default();
        let plan = GradientPlan::new(broadcast, own.shape());
        for flat in 0..own.len() {
            let mut coordinates = [0; MAX_TENSOR_RANK];
            plan.fixed_coordinates(flat, &mut coordinates[..broadcast.len()]);
            let terms = || {
                (0..plan.repeats).scan(coordinates, |coordinates, repeat| {
                    let coordinates = &mut coordinates[..broadcast.len()];
                    let broadcast_index = plan.select_broadcast(repeat, coordinates);
                    let prediction = self.prediction.cells()
                        [projected_offset(self.prediction.shape(), coordinates)]
                    .get();
                    let target = self.target.cells()
                        [projected_offset(self.target.shape(), coordinates)]
                    .get();
                    Some(
                        local_gradients(
                            self.operation,
                            prediction,
                            target,
                            self.upstream.cells()[broadcast_index].get(),
                            span,
                        )
                        .map(|(left, right)| if for_prediction { left } else { right }),
                    )
                })
            };
            let invalid_term = Cell::new(false);
            let mut remaining = terms().inspect(|term| {
                if term.is_err() {
                    invalid_term.set(true);
                }
            });
            let total = match compensated(remaining.by_ref(), span) {
                Err(error)
                    if error.kind == DiagnosticKind::NonFiniteNumber && !invalid_term.get() =>
                {
                    // A wide prefix can stop the first traversal before a
                    // domain or local-range error. Complete its precharged
                    // traversal once before requesting extra replay work.
                    for term in remaining {
                        term?;
                    }
                    exact_sum::replay(terms(), plan.repeats, budget, span)?
                }
                other => other?,
            };
            output.push(finite_number(total, span)?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::DiagnosticKind as Kind;

    const LIMITS: TensorLimits = TensorLimits {
        max_steps: 4_000_000,
        max_vector_bytes: 1_000_000,
    };

    fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
        NumericTensor::new(values, shape).unwrap()
    }

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 3e-9 * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
    }

    #[test]
    fn exact_forward_values_cover_all_losses() {
        let prediction = t(&[1.0, 3.0, -1.0], &[3]);
        let target = t(&[2.0, 1.0, -1.0], &[3]);
        assert_eq!(
            loss_binary(TensorLoss::SquaredError, &prediction, &target, LIMITS).unwrap(),
            t(&[1.0, 4.0, 0.0], &[3])
        );
        assert_eq!(
            loss_binary(TensorLoss::AbsoluteError, &prediction, &target, LIMITS).unwrap(),
            t(&[1.0, 2.0, 0.0], &[3])
        );
        assert_eq!(
            loss_binary(TensorLoss::Huber, &prediction, &target, LIMITS).unwrap(),
            t(&[0.5, 1.5, 0.0], &[3])
        );
    }

    #[test]
    fn loss_gradients_match_finite_differences() {
        let p = [0.25, -0.75, 1.5];
        let y = [0.5, -0.25, 1.0];
        let upstream = t(&[1.0, -2.0, 0.5], &[3]);
        for operation in [
            TensorLoss::SquaredError,
            TensorLoss::AbsoluteError,
            TensorLoss::Huber,
            TensorLoss::LogCosh,
        ] {
            let (dp, dy) =
                loss_binary_backward(operation, &t(&p, &[3]), &t(&y, &[3]), &upstream, LIMITS)
                    .unwrap();
            let objective = |left: &[f64], right: &[f64]| {
                loss_binary(operation, &t(left, &[3]), &t(right, &[3]), LIMITS)
                    .unwrap()
                    .cells()
                    .iter()
                    .zip(upstream.cells())
                    .map(|(loss, g)| loss.get() * g.get())
                    .sum::<f64>()
            };
            let h = 1e-6;
            for index in 0..3 {
                let mut plus = p;
                let mut minus = p;
                plus[index] += h;
                minus[index] -= h;
                close(
                    dp.cells()[index].get(),
                    (objective(&plus, &y) - objective(&minus, &y)) / (2.0 * h),
                );
                let mut plus = y;
                let mut minus = y;
                plus[index] += h;
                minus[index] -= h;
                close(
                    dy.cells()[index].get(),
                    (objective(&p, &plus) - objective(&p, &minus)) / (2.0 * h),
                );
            }
        }
    }

    #[test]
    fn bce_logits_is_stable_for_extreme_finite_logits() {
        let prediction = t(&[-f64::MAX, f64::MAX, -1000.0, 1000.0], &[4]);
        let target = t(&[0.0, 1.0, 1.0, 0.0], &[4]);
        let result = loss_binary(
            TensorLoss::BinaryCrossEntropyWithLogits,
            &prediction,
            &target,
            LIMITS,
        )
        .unwrap();
        assert!(result.cells().iter().all(|value| value.get().is_finite()));
        assert_eq!(result.cells()[0].get(), 0.0);
        assert_eq!(result.cells()[1].get(), 0.0);
        assert_eq!(result.cells()[2].get(), 1000.0);
        assert_eq!(result.cells()[3].get(), 1000.0);
    }

    #[test]
    fn bce_logits_target_domain_is_checked_before_output() {
        let prediction = t(&[0.0], &[1]);
        for target in [-0.1, 1.1] {
            assert_eq!(
                loss_binary(
                    TensorLoss::BinaryCrossEntropyWithLogits,
                    &prediction,
                    &t(&[target], &[1]),
                    LIMITS,
                )
                .unwrap_err()
                .kind,
                Kind::NumericDomain
            );
        }
    }

    #[test]
    fn bce_logits_gradients_match_closed_form() {
        let prediction = t(&[-2.0, 0.0, 2.0], &[3]);
        let target = t(&[0.0, 0.5, 1.0], &[3]);
        let upstream = t(&[2.0, -1.0, 3.0], &[3]);
        let (dp, dy) = loss_binary_backward(
            TensorLoss::BinaryCrossEntropyWithLogits,
            &prediction,
            &target,
            &upstream,
            LIMITS,
        )
        .unwrap();
        for index in 0..3 {
            let x = prediction.cells()[index].get();
            let y = target.cells()[index].get();
            let g = upstream.cells()[index].get();
            let sigmoid = 1.0 / (1.0 + (-x).exp());
            close(dp.cells()[index].get(), g * (sigmoid - y));
            close(dy.cells()[index].get(), -g * x);
        }
    }

    #[test]
    fn broadcasting_forward_and_backward_reduce_to_original_shapes() {
        let prediction = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let target = t(&[1.0, 2.0, 4.0], &[3]);
        let upstream = t(&[1.0; 6], &[2, 3]);
        let forward = loss_binary(TensorLoss::SquaredError, &prediction, &target, LIMITS).unwrap();
        assert_eq!(forward.shape(), &[2, 3]);
        let (dp, dy) = loss_binary_backward(
            TensorLoss::SquaredError,
            &prediction,
            &target,
            &upstream,
            LIMITS,
        )
        .unwrap();
        assert_eq!(dp, t(&[0.0, 0.0, -2.0, 6.0, 6.0, 4.0], &[2, 3]));
        assert_eq!(dy, t(&[-6.0, -6.0, -2.0], &[3]));
    }

    #[test]
    fn absolute_and_huber_choose_zero_subgradient_at_exact_match() {
        let prediction = t(&[1.0], &[1]);
        let target = t(&[1.0], &[1]);
        for operation in [TensorLoss::AbsoluteError, TensorLoss::Huber] {
            let (left, right) =
                loss_binary_backward(operation, &prediction, &target, &t(&[7.0], &[1]), LIMITS)
                    .unwrap();
            assert_eq!(left, t(&[0.0], &[1]));
            assert_eq!(right, t(&[0.0], &[1]));
        }
    }

    #[test]
    fn empty_broadcast_outputs_need_no_work_or_payload() {
        let prediction = t(&[], &[0, 3]);
        let target = t(&[1.0, 2.0, 3.0], &[3]);
        let upstream = t(&[], &[0, 3]);
        let zero = TensorLimits {
            max_steps: 0,
            max_vector_bytes: 0,
        };
        let backward = TensorLimits {
            max_steps: 256,
            max_vector_bytes: 3 * std::mem::size_of::<FiniteFloat>(),
        };
        for operation in [
            TensorLoss::SquaredError,
            TensorLoss::AbsoluteError,
            TensorLoss::Huber,
            TensorLoss::LogCosh,
            TensorLoss::BinaryCrossEntropyWithLogits,
        ] {
            assert_eq!(
                loss_binary(operation, &prediction, &target, zero).unwrap(),
                prediction
            );
            let (dp, dy) =
                loss_binary_backward(operation, &prediction, &target, &upstream, backward).unwrap();
            assert_eq!(dp, prediction);
            assert_eq!(dy, t(&[0.0, 0.0, 0.0], &[3]));
        }
    }

    #[test]
    fn upstream_shape_must_be_exact_not_merely_broadcastable() {
        let prediction = t(&[1.0, 2.0], &[2]);
        let target = t(&[0.0, 0.0], &[2]);
        let zero = TensorLimits {
            max_steps: 0,
            max_vector_bytes: 0,
        };
        assert_eq!(
            loss_binary_backward(
                TensorLoss::SquaredError,
                &prediction,
                &target,
                &t(&[1.0], &[1]),
                zero,
            )
            .unwrap_err()
            .kind,
            Kind::VectorLength
        );
    }
}

#[cfg(test)]
mod precision_tests {
    use super::*;

    fn relative(actual: f64, expected: f64, tolerance: f64) {
        assert_ne!(expected, 0.0);
        assert!(
            ((actual - expected) / expected).abs() <= tolerance,
            "actual {actual:e}, expected {expected:e}"
        );
    }

    #[test]
    fn log_cosh_preserves_the_quadratic_signal_and_even_symmetry() {
        for x in [1e-9, 1e-20, 1e-80, 1e-155] {
            // At these magnitudes the O(x^4) correction cannot change
            // the leading term to the accuracy asserted here.
            let expected = (0.5 * x) * x;
            let positive = stable_log_cosh(x, Span::default()).unwrap();
            let negative = stable_log_cosh(-x, Span::default()).unwrap();
            relative(positive, expected, 2e-13);
            assert_eq!(positive.to_bits(), negative.to_bits());
        }
        assert_eq!(stable_log_cosh(0.0, Span::default()).unwrap(), 0.0);
    }

    #[test]
    fn log_cosh_remains_accurate_on_both_sides_of_the_formula_boundary() {
        let span = Span::default();
        for x in [
            0.75_f64,
            1.0,
            f64::from_bits(1.0_f64.to_bits() + 1),
            2.0,
            8.0,
        ] {
            // Direct cosh is well-conditioned and cannot overflow here.
            relative(stable_log_cosh(x, span).unwrap(), x.cosh().ln(), 3e-15);
        }
        assert_eq!(stable_log_cosh(f64::MAX, span).unwrap(), f64::MAX);
    }

    #[test]
    fn bce_gradients_retain_tiny_confident_and_centered_residuals() {
        let operation = TensorLoss::BinaryCrossEntropyWithLogits;
        let span = Span::default();
        for x in [40.0_f64, 100.0, 700.0] {
            let tail = (-x).exp();
            let (confident_positive, dy_pos) =
                local_gradients(operation, x, 1.0, 1.0, span).unwrap();
            let (confident_negative, dy_neg) =
                local_gradients(operation, -x, 0.0, 1.0, span).unwrap();
            // exp(-x) / (1 + exp(-x)) rounds to exp(-x) at these logits.
            relative(confident_positive, -tail, 2e-15);
            relative(confident_negative, tail, 2e-15);
            assert_eq!(dy_pos, -x);
            assert_eq!(dy_neg, x);
        }
        for x in [1e-18, 1e-80, -1e-80, -1e-200] {
            let (gradient, dy) = local_gradients(operation, x, 0.5, 2.0, span).unwrap();
            // sigmoid(x)-1/2 = x/4 + O(x^3); the upstream is two.
            relative(gradient, x * 0.5, 2e-15);
            assert_eq!(dy, -2.0 * x);
        }
    }
}
