//! Explicit vector reverse-mode primitives and immutable gradient updates.
//! These functions do not record a graph or differentiate user functions.

use super::{buffer, compensated, domain, length_error, vector, Builtin, CompensatedSum};
use crate::{
    diagnostics::{Diagnostic, Span},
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

// Weight before subtraction only if the ordinary difference overflows.
// This preserves adjacent finite differences and avoids rounding each weighted
// operand separately in the usual case.
fn weighted_difference(weight: f64, left: f64, right: f64) -> f64 {
    let difference = left - right;
    if difference.is_finite() {
        weight * difference
    } else {
        weight * left - weight * right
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
    // Maximum/anchor, weight sum, constant check, weighted
    // reduction, optional scaled retry, tail conservation and final pass are prepaid.
    budget.charge(12 * count as u64, span)?;
    let mut output = buffer(count, budget, span)?;
    let first = gradient.as_slice()[0].get();
    if gradient.as_slice().iter().all(|g| g.get() == first) {
        // The softmax Jacobian annihilates constant upstream gradients.
        output.resize(count, finite_number(0.0, span)?);
        return vector(output, span);
    }

    // Anchor at the upstream gradient of the first maximal logit. This
    // component has a large probability and its centered deviation is zero.
    // Unlike an absolute mean, a centered mean can retain tiny corrections
    // even when the corresponding absolute upstream value is enormous.
    let pairs = || logits.as_slice().iter().zip(gradient.as_slice());
    let mut maximum = f64::NEG_INFINITY;
    let mut anchor = first;
    for (x, g) in pairs() {
        if x.get() > maximum {
            maximum = x.get();
            anchor = g.get();
        }
    }
    let weight = |value: f64| (value - maximum).exp();
    let total = compensated(logits.as_slice().iter().map(|v| Ok(weight(v.get()))), span)?;
    let probability = |value: f64| weight(value) / total;

    // Retain both coordinate frames. Centering on a dominant large upstream
    // value is essential near confident saturation, but can discard small
    // gradients of other components when the large gradients cancel out.
    // The absolute frame implements the original overflow-safe weighted mean.
    let absolute = match compensated(
        pairs().map(|(x, g)| Ok(probability(x.get()) * g.get())),
        span,
    ) {
        Ok(value) => value,
        Err(_) => {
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

    // Every non-anchor component has probability <= 1/2, so even an
    // overflowing difference of two finite gradients has a finite weighted
    // value. The anchor's contribution is exactly zero. If the *sum* of
    // those weighted differences exceeds range, use the absolute frame.
    let centered = compensated(
        pairs().map(|(x, g)| Ok(weighted_difference(probability(x.get()), g.get(), anchor))),
        span,
    )
    .ok();

    let conserve_tail = total == 1.0;
    let mut dominant = None;
    let mut tail_gradient = CompensatedSum::default();
    for (index, (x, g)) in pairs().enumerate() {
        if conserve_tail && x.get() == maximum {
            // A total rounded to one implies a unique maximum. Subtracting
            // the rounded center here would drop its representable gradient.
            // The softmax Jacobian instead gives this component as the
            // negative sum of all the other components.
            dominant = Some(index);
            output.push(finite_number(0.0, span)?);
            continue;
        }
        let p = probability(x.get());
        let upstream = g.get();
        let deviation = upstream - anchor;
        // Both forms are mathematically identical:
        // p*(g - mean(g)) = p*((g-anchor) - mean(g-anchor)).
        // Prefer the form with smaller operands to reduce cancellation.
        // A large or overflowing anchored deviation must not displace a
        // small absolute upstream value or its finite absolute center.
        let value = match centered {
            Some(center)
                if deviation.abs().max(center.abs()) < upstream.abs().max(absolute.abs()) =>
            {
                weighted_difference(p, deviation, center)
            }
            _ => weighted_difference(p, upstream, absolute),
        };
        let value = finite_number(value, span)?;
        if conserve_tail {
            // Tail weights have sum at most half an ULP of one. Even with
            // opposing extreme gradients, this accumulator cannot overflow.
            tail_gradient.add::<false>(value.get(), span)?;
        }
        output.push(value);
    }
    if let Some(index) = dominant {
        let tail = tail_gradient.finish(span)?;
        if tail != 0.0 {
            output[index] = finite_number(-tail, span)?;
        }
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
