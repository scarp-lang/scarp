//! Explicit vector reverse-mode primitives and immutable gradient updates.
//! These functions do not record a graph or differentiate user functions.

use super::{buffer, compensated, domain, length_error, vector, Builtin};
use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    value::{finite_number, NumericVector, Value},
};

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let e = value.exp();
        e / (1.0 + e)
    }
}

fn derivative(function: Builtin, x: f64) -> f64 {
    match function {
        Builtin::ReluBackward => {
            if x > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        Builtin::SigmoidBackward => {
            // Unlike sigmoid(x) * (1 - sigmoid(x)), this retains the
            // positive tail after sigmoid(x) rounds to one.
            let e = (-x.abs()).exp();
            let denom = 1.0 + e;
            e / (denom * denom)
        }
        Builtin::TanhBackward => {
            // sech^2(x), with the factor four inside exp so subnormal
            // results do not vanish prematurely. An overflowing negative
            // exponent is benign and represents an underflow to zero.
            let exponent = -2.0 * x.abs();
            let denom = 1.0 + exponent.exp();
            (exponent + std::f64::consts::LN_2 * 2.0).exp() / (denom * denom)
        }
        Builtin::SoftplusBackward => sigmoid(x),
        _ => unreachable!("activation derivative dispatch"),
    }
}

/// Delay rounding a deep-tail probability until after weighting by a large
/// scalar. Normal probabilities (and ordinary small multipliers) keep the
/// established multiply path; this is not a general correctly rounded VJP.
fn weighted_probability(
    shift: f64,
    probability: f64,
    total: f64,
    scalar: f64,
    budget: &mut Budget,
    span: Span,
) -> Result<f64, Diagnostic> {
    // A larger negative shift is below half a minimum subnormal even
    // multiplied by the largest finite binary64 value. Reject -infinity here
    // too; finite logits can have an overflowing negative difference.
    if probability.is_normal() || scalar.abs() <= 1.0 || shift <= -1500.0 {
        return Ok(probability * scalar);
    }
    budget.charge(10, span)?;
    // Split ln(2) avoids losing its low bits when lifting a large negative
    // exponent. The high part has enough trailing zero bits that multiplying
    // it by either small integer power is exact.
    const LN2_HI: f64 = 0.693_147_180_369_123_8;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    let lifted = |power: f64| {
        let base = power.mul_add(LN2_HI, shift);
        let correction = power * LN2_LO;
        let exponent = base + correction;
        // The discarded correction is tiny. Incorporate its first-order
        // effect after exp instead of rounding the large exponent twice.
        let residual = (base - exponent) + correction;
        let weight = exponent.exp();
        weight.mul_add(residual, weight)
    };
    if shift >= -1350.0 {
        // Both scaled factors are normal even with the maximum denominator.
        let small = scalar * f64::MIN_POSITIVE;
        Ok((lifted(1022.0) / total) * small)
    } else {
        // The far end needs a larger lift to retain exp's significand before
        // producing a subnormal result. When the result can be nonzero, the
        // scalar here is large enough to be scaled to a normal coefficient.
        let small = scalar * f64::from_bits(1);
        Ok(lifted(1074.0) * (small / total))
    }
}

fn softmax_backward(
    logits: &NumericVector,
    gradient: &NumericVector,
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    if logits.is_empty() {
        return Err(domain(span, "softmax_backward requires nonempty logits"));
    }
    let count = logits.len();
    // Maximum, weight sum, constant check, gradient maximum, weighted
    // reduction, optional scaled retry and final pass are all prepaid.
    budget.charge(12 * count as u64, span)?;
    let mut output = buffer(count, budget, span)?;
    let first = gradient.as_slice()[0].get();
    if gradient.as_slice().iter().all(|g| g.get() == first) {
        // The softmax Jacobian annihilates constant upstream gradients.
        output.resize(count, finite_number(0.0, span)?);
        return vector(output, span);
    }

    let maximum = logits
        .as_slice()
        .iter()
        .map(|v| v.get())
        .fold(f64::NEG_INFINITY, f64::max);
    let weight = |value: f64| (value - maximum).exp();
    let total = compensated(logits.as_slice().iter().map(|v| Ok(weight(v.get()))), span)?;
    let probability = |value: f64| weight(value) / total;
    let pairs = || logits.as_slice().iter().zip(gradient.as_slice());
    let center = match compensated(
        pairs().map(|(x, g)| {
            weighted_probability(
                x.get() - maximum,
                probability(x.get()),
                total,
                g.get(),
                budget,
                span,
            )
        }),
        span,
    ) {
        Ok(value) => value,
        // The numerical fallback must not turn a metering failure into a
        // successful result (or a different diagnostic).
        Err(error) if error.kind == DiagnosticKind::ExecutionLimit => return Err(error),
        Err(_) => {
            // Weighted sums are mathematically within the gradient range.
            // Scale when intermediate accumulation would overflow.
            let scale = gradient
                .as_slice()
                .iter()
                .map(|g| g.get().abs())
                .fold(0.0, f64::max);
            let normalized = compensated(
                pairs().map(|(x, g)| Ok(probability(x.get()) * (g.get() / scale))),
                span,
            )?;
            normalized.clamp(-1.0, 1.0) * scale
        }
    };
    for (x, g) in pairs() {
        let p = probability(x.get());
        let difference = g.get() - center;
        // A finite weighted difference can exist even when the unweighted
        // difference overflows; scale each term before subtracting then.
        let mut weighted =
            |scalar| weighted_probability(x.get() - maximum, p, total, scalar, budget, span);
        let value = if difference.is_finite() {
            weighted(difference)?
        } else {
            weighted(g.get())? - weighted(center)?
        };
        output.push(finite_number(value, span)?);
    }
    vector(output, span)
}

pub(super) fn evaluate(
    function: Builtin,
    args: &[Value],
    budget: &mut Budget,
    span: Span,
    at: impl Fn(usize) -> Span,
) -> Result<Value, Diagnostic> {
    let values = args[0].require_vector(at(0))?;
    let gradient = args[1].require_vector(at(1))?;
    if values.len() != gradient.len() {
        return Err(length_error(span));
    }
    if function == Builtin::SoftmaxBackward {
        return softmax_backward(values, gradient, budget, span);
    }
    if function == Builtin::SgdStep {
        return sgd_with_budget(
            values,
            gradient,
            args[2].require_float(at(2))?,
            budget,
            span,
            at(2),
        )
        .map(Value::Vector);
    }
    let work = if function == Builtin::ReluBackward {
        1
    } else {
        6
    };
    budget.charge((work * values.len() as u64).max(1), span)?;
    let mut output = buffer(values.len(), budget, span)?;
    for (x, g) in values.as_slice().iter().zip(gradient.as_slice()) {
        output.push(finite_number(
            g.get() * derivative(function, x.get()),
            span,
        )?);
    }
    vector(output, span)
}

pub(super) fn sgd_with_budget(
    values: &NumericVector,
    gradient: &NumericVector,
    rate: f64,
    budget: &mut Budget,
    span: Span,
    rate_span: Span,
) -> Result<NumericVector, Diagnostic> {
    if values.len() != gradient.len() {
        return Err(length_error(span));
    }
    if rate < 0.0 {
        return Err(domain(
            rate_span,
            "sgd_step requires a nonnegative learning rate",
        ));
    }
    budget.charge((2 * values.len() as u64).max(1), span)?;
    let mut output = buffer(values.len(), budget, span)?;
    for (x, g) in values.as_slice().iter().zip(gradient.as_slice()) {
        // Match separate scale/subtract semantics, including the finite
        // intermediate product and the final finite subtraction.
        let delta = finite_number(rate * g.get(), span)?.get();
        output.push(finite_number(x.get() - delta, span)?);
    }
    NumericVector::from_finite(output).ok_or_else(|| length_error(span))
}
