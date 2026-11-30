//! Explicitly budgeted gradient transforms and regularization helpers.

use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain, length_error},
    value::{finite_number, NumericVector},
};

use super::{finish, nonnegative, OptimizerLimits};

fn same_length(left: &NumericVector, right: &NumericVector) -> Result<usize, Diagnostic> {
    if left.len() == right.len() {
        Ok(left.len())
    } else {
        Err(length_error(Span::default()))
    }
}

pub fn weight_decay_gradient(
    gradient: &NumericVector,
    weights: &NumericVector,
    decay: f64,
    limits: OptimizerLimits,
) -> Result<NumericVector, Diagnostic> {
    let mut budget = limits.budget();
    weight_decay_gradient_with_budget(gradient, weights, decay, &mut budget)
}

pub(crate) fn weight_decay_gradient_with_budget(
    gradient: &NumericVector,
    weights: &NumericVector,
    decay: f64,
    budget: &mut Budget,
) -> Result<NumericVector, Diagnostic> {
    let n = same_length(gradient, weights)?;
    nonnegative(decay, "weight decay must be finite and nonnegative")?;
    budget.charge((3 * n as u64).max(1), Span::default())?;
    if decay == 0.0 {
        return Ok(gradient.clone());
    }
    let mut output = buffer(n, budget, Span::default())?;
    for (g, w) in gradient.as_slice().iter().zip(weights.as_slice()) {
        output.push(finite_number(g.get() + decay * w.get(), Span::default())?);
    }
    finish(output)
}

pub fn gradient_l2_norm(
    gradients: &[&NumericVector],
    limits: OptimizerLimits,
) -> Result<f64, Diagnostic> {
    let mut budget = limits.budget();
    gradient_l2_norm_with_budget(gradients, &mut budget)
}

pub(crate) fn gradient_l2_norm_with_budget(
    gradients: &[&NumericVector],
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    let cells = gradients.iter().try_fold(0usize, |count, gradient| {
        count
            .checked_add(gradient.len())
            .ok_or_else(|| length_error(Span::default()))
    })?;
    budget.charge((5 * cells as u64).max(1), Span::default())?;
    let scale = gradients
        .iter()
        .flat_map(|gradient| gradient.as_slice())
        .map(|value| value.get().abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(0.0);
    }
    let squares = gradients
        .iter()
        .flat_map(|gradient| gradient.as_slice())
        .map(|value| {
            let normalized = value.get() / scale;
            Ok(normalized * normalized)
        });
    finite_number(
        scale * compensated(squares, Span::default())?.sqrt(),
        Span::default(),
    )
    .map(crate::value::FiniteFloat::get)
}

/// Clip a set of gradient vectors by their joint L2 norm. Unchanged vectors
/// share their existing immutable storage. Clipped vectors are all produced or
/// none are returned.
pub fn clip_global_norm(
    gradients: &[&NumericVector],
    maximum: f64,
    limits: OptimizerLimits,
) -> Result<Vec<NumericVector>, Diagnostic> {
    let mut budget = limits.budget();
    clip_global_norm_with_budget(gradients, maximum, &mut budget)
}

pub(crate) fn clip_global_norm_with_budget(
    gradients: &[&NumericVector],
    maximum: f64,
    budget: &mut Budget,
) -> Result<Vec<NumericVector>, Diagnostic> {
    nonnegative(
        maximum,
        "global gradient norm bound must be finite and nonnegative",
    )?;
    let norm = gradient_l2_norm_with_budget(gradients, budget)?;
    if norm <= maximum || norm == 0.0 {
        return Ok(gradients
            .iter()
            .map(|gradient| (*gradient).clone())
            .collect());
    }
    let factor = maximum / norm;
    let cells: usize = gradients.iter().map(|gradient| gradient.len()).sum();
    budget.charge((2 * cells as u64).max(1), Span::default())?;
    let mut result = Vec::new();
    result.try_reserve_exact(gradients.len()).map_err(|_| {
        domain(
            Span::default(),
            "could not reserve global gradient result metadata",
        )
    })?;
    for gradient in gradients {
        let mut values = buffer(gradient.len(), budget, Span::default())?;
        for value in gradient.as_slice() {
            values.push(finite_number(value.get() * factor, Span::default())?);
        }
        result.push(finish(values)?);
    }
    Ok(result)
}

pub fn gradient_unit_vector(
    gradient: &NumericVector,
    epsilon: f64,
    limits: OptimizerLimits,
) -> Result<NumericVector, Diagnostic> {
    let mut budget = limits.budget();
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(domain(
            Span::default(),
            "gradient normalization epsilon must be finite and positive",
        ));
    }
    let norm = gradient_l2_norm_with_budget(&[gradient], &mut budget)?;
    budget.charge((2 * gradient.len() as u64).max(1), Span::default())?;
    if norm == 0.0 {
        return Ok(gradient.clone());
    }
    let denominator = norm.max(epsilon);
    let mut output = buffer(gradient.len(), &mut budget, Span::default())?;
    for value in gradient.as_slice() {
        output.push(finite_number(value.get() / denominator, Span::default())?);
    }
    finish(output)
}
