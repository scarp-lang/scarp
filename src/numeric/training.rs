//! Explicit vector reverse-mode primitives and immutable gradient updates.
//! These functions do not record a graph or differentiate user functions.

use super::{buffer, compensated, domain, length_error, vector, Builtin};
use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
    value::{finite_number, NumericVector, Value},
};

// In the subnormal tail the denominator rounds to one. Apply the exponential
// in two factors so a large cotangent can preserve a representable result
// even when the derivative alone would underflow or lose most of its bits.
fn scale_derivative(cotangent: f64, derivative: f64, exponent: f64) -> f64 {
    if derivative >= f64::MIN_POSITIVE {
        cotangent * derivative
    } else {
        let half = (exponent * 0.5).exp();
        (cotangent * half) * half
    }
}

pub(super) fn sigmoid_vjp(x: f64, cotangent: f64) -> f64 {
    let exponent = -x.abs();
    let weight = exponent.exp();
    let denominator = 1.0 + weight;
    scale_derivative(cotangent, weight / (denominator * denominator), exponent)
}

pub(super) fn tanh_vjp(x: f64, cotangent: f64) -> f64 {
    let exponent = -2.0 * x.abs();
    let denominator = 1.0 + exponent.exp();
    let scaled_exponent = exponent + 2.0 * std::f64::consts::LN_2;
    let derivative = scaled_exponent.exp() / (denominator * denominator);
    scale_derivative(cotangent, derivative, scaled_exponent)
}

pub(super) fn softplus_vjp(x: f64, cotangent: f64) -> f64 {
    if x >= 0.0 {
        cotangent * (1.0 / (1.0 + (-x).exp()))
    } else {
        let weight = x.exp();
        scale_derivative(cotangent, weight / (1.0 + weight), x)
    }
}

fn activation_vjp(function: Builtin, x: f64, cotangent: f64) -> f64 {
    match function {
        Builtin::ReluBackward => cotangent * if x > 0.0 { 1.0 } else { 0.0 },
        Builtin::SigmoidBackward => sigmoid_vjp(x, cotangent),
        Builtin::TanhBackward => tanh_vjp(x, cotangent),
        Builtin::SoftplusBackward => softplus_vjp(x, cotangent),
        _ => unreachable!("activation derivative dispatch"),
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
        pairs().map(|(x, g)| Ok(probability(x.get()) * g.get())),
        span,
    ) {
        Ok(value) => value,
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
        let value = if difference.is_finite() {
            p * difference
        } else {
            p * g.get() - p * center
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
            activation_vjp(function, x.get(), g.get()),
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
