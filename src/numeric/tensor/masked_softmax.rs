//! Checked row-wise softmax with one immutable mask shared across rows.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain},
    value::{finite_number, FiniteFloat, NumericTensor, Value},
};

use super::{attention::score_adjoint, finish, TensorLimits};

#[derive(Clone, Copy)]
pub(crate) enum Mask<'a> {
    Host(&'a [bool]),
    Source(&'a [Value]),
}

impl Mask<'_> {
    fn len(self) -> usize {
        match self {
            Self::Host(values) => values.len(),
            Self::Source(values) => values.len(),
        }
    }

    fn includes(self, index: usize) -> bool {
        match self {
            Self::Host(values) => values[index],
            Self::Source(values) => values[index].as_boolean().expect("typed Boolean mask"),
        }
    }
}

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

pub(crate) fn width_for_mask(shape: &[usize], mask_count: usize) -> Result<usize, Diagnostic> {
    match shape.last() {
        Some(&width) if width == mask_count => Ok(width),
        _ => Err(shape_error(
            "masked softmax requires a non-scalar tensor and one mask entry per final-axis cell",
        )),
    }
}

/// Normalize selected cells independently along the final axis. Disabled
/// coordinates are positive zero. A nonempty row must have a selected cell.
pub fn masked_softmax(
    input: &NumericTensor,
    enabled: &[bool],
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    masked_softmax_with_budget(input, Mask::Host(enabled), &mut limits.budget())
}

pub(crate) fn masked_softmax_with_budget(
    input: &NumericTensor,
    enabled: Mask<'_>,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let width = width_for_mask(input.shape(), enabled.len())?;
    if input.is_empty() {
        return finish(Vec::new(), input.shape());
    }
    let span = Span::default();
    budget.charge(input.len() as u64 * 9 + width as u64, span)?;
    if !(0..width).any(|index| enabled.includes(index)) {
        return Err(domain(
            span,
            "masked softmax requires at least one selected cell in each nonempty row",
        ));
    }
    let zero = finite_number(0.0, span)?;
    let mut output = buffer(input.len(), budget, span)?;
    for row in input.cells().chunks_exact(width) {
        let largest = row
            .iter()
            .enumerate()
            .filter(|(i, _)| enabled.includes(*i))
            .map(|(_, x)| x.get())
            .fold(f64::NEG_INFINITY, f64::max);
        let start = output.len();
        let sum = compensated(
            row.iter().enumerate().map(|(index, x)| {
                let weight = if enabled.includes(index) {
                    finite_number((x.get() - largest).exp(), span)?
                } else {
                    zero
                };
                output.push(weight);
                Ok(weight.get())
            }),
            span,
        )?;
        for weight in &mut output[start..] {
            *weight = finite_number(weight.get() / sum, span)?;
        }
    }
    finish(output, input.shape())
}

/// Explicit masked softmax adjoint. The tape can reuse the forward
/// probabilities instead of evaluating or allocating them again.
pub fn masked_softmax_backward(
    input: &NumericTensor,
    enabled: &[bool],
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    masked_softmax_backward_with_budget(input, Mask::Host(enabled), upstream, &mut limits.budget())
}

pub(crate) fn masked_softmax_backward_with_budget(
    input: &NumericTensor,
    enabled: Mask<'_>,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    if input.shape() != upstream.shape() {
        return Err(shape_error(
            "masked softmax backward requires the exact output shape",
        ));
    }
    let probabilities = masked_softmax_with_budget(input, enabled, budget)?;
    masked_softmax_from_primal(&probabilities, upstream, budget)
}

pub(crate) fn masked_softmax_from_primal(
    probabilities: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    debug_assert_eq!(probabilities.shape(), upstream.shape());
    if probabilities.is_empty() {
        return finish(Vec::new(), probabilities.shape());
    }
    let width = *probabilities.shape().last().expect("masked softmax rank");
    let span = Span::default();
    budget.charge(probabilities.len() as u64 * 8, span)?;
    let mut output = buffer(probabilities.len(), budget, span)?;
    for (weights, seed) in probabilities
        .cells()
        .chunks_exact(width)
        .zip(upstream.cells().chunks_exact(width))
    {
        let (origin, center) = centered_seed(weights, seed, budget)?;
        for (weight, cell) in weights.iter().zip(seed) {
            let value = if weight.get() == 0.0 {
                0.0
            } else {
                score_adjoint(weight.get(), cell.get() - origin, center)?
            };
            output.push(finite_number(value, span)?);
        }
    }
    finish(output, probabilities.shape())
}

fn centered_seed(
    weights: &[FiniteFloat],
    seed: &[FiniteFloat],
    budget: &mut Budget,
) -> Result<(f64, f64), Diagnostic> {
    let span = Span::default();
    let active = || weights.iter().zip(seed).filter(|(p, _)| p.get() != 0.0);
    let origin = active().next().map_or(0.0, |(_, first)| first.get());
    // Softmax is invariant under a common shift of the output adjoints.
    // Use a selected seed as origin, so even a constant near MAX cancels
    // exactly without depending on whether rounded probabilities sum to 1.
    let shifted = active().map(|(p, g)| {
        let delta = finite_number(g.get() - origin, span)?.get();
        Ok(p.get() * delta)
    });
    if let Ok(center) = compensated(shifted, span) {
        return Ok((origin, center));
    }
    // Opposite-sign near-extreme seeds can make a valid shifted gap too
    // wide. Retry with the original values and a separately metered center.
    budget.charge(weights.len() as u64 * 4, span)?;
    Ok((0.0, weighted_center(weights, seed, budget)?))
}

fn weighted_center(
    weights: &[FiniteFloat],
    seed: &[FiniteFloat],
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    let span = Span::default();
    let original = compensated(
        weights.iter().zip(seed).map(|(p, g)| Ok(p.get() * g.get())),
        span,
    );
    if let Ok(value) = original {
        return Ok(value);
    }
    // The mathematical center is a convex combination. If compensation
    // crosses the finite boundary, normalize active seeds before retrying.
    budget.charge(weights.len() as u64 * 4, span)?;
    let scale = weights
        .iter()
        .zip(seed)
        .filter(|(p, _)| p.get() != 0.0)
        .map(|(_, g)| g.get().abs())
        .fold(0.0, f64::max);
    if scale == 0.0 {
        return Ok(0.0);
    }
    let value = compensated(
        weights
            .iter()
            .zip(seed)
            .filter(|(p, _)| p.get() != 0.0)
            .map(|(p, g)| Ok(p.get() * (g.get() / scale))),
        span,
    )?;
    Ok(value.clamp(-1.0, 1.0) * scale)
}
