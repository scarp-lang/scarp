//! Stable multiclass cross-entropy over rank-two logits.
//!
//! Targets are checked host or source indices. Each row loss is computed with a
//! maximum-shifted log-partition; no probability tensor is materialized.
//! Optional label smoothing uses a uniform class prior.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain},
    value::{finite_number, FiniteFloat, IntegerVector, NumericTensor},
};

use super::{finish, TensorLimits};

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

/// Source indices can stay in their immutable integer vector. Do not
/// allocate a second, machine-width label array simply to call the kernel.
#[derive(Clone, Copy)]
pub(crate) enum Labels<'a> {
    Host(&'a [usize]),
    Source(&'a [i64]),
}

impl Labels<'_> {
    fn len(self) -> usize {
        match self {
            Self::Host(values) => values.len(),
            Self::Source(values) => values.len(),
        }
    }

    fn first_invalid(self, classes: usize) -> Option<String> {
        match self {
            Self::Host(values) => values
                .iter()
                .find(|&&label| label >= classes)
                .map(usize::to_string),
            Self::Source(values) => values
                .iter()
                .find(|&&label| usize::try_from(label).map_or(true, |index| index >= classes))
                .map(i64::to_string),
        }
    }

    // Geometry validates the entire label vector before any step uses it.
    fn at(self, row: usize) -> usize {
        match self {
            Self::Host(values) => values[row],
            Self::Source(values) => values[row] as usize,
        }
    }
}

pub(crate) fn logits_shape(shape: &[usize]) -> Result<(usize, usize), Diagnostic> {
    let [batch, classes] = shape else {
        return Err(shape_error(
            "cross entropy logits must be rank two [batch, classes]",
        ));
    };
    Ok((*batch, *classes))
}

fn geometry(logits: &NumericTensor, targets: Labels<'_>) -> Result<(usize, usize), Diagnostic> {
    let (batch, classes) = logits_shape(logits.shape())?;
    if targets.len() != batch {
        return Err(shape_error(
            "cross entropy target count must match the logits batch",
        ));
    }
    if batch != 0 && classes == 0 {
        return Err(domain(
            Span::default(),
            "cross entropy requires at least one class",
        ));
    }
    if let Some(target) = targets.first_invalid(classes) {
        return Err(Diagnostic::new(
            DiagnosticKind::VectorIndex,
            Span::default(),
            format!("cross entropy target {target} is outside class count {classes}"),
        ));
    }
    Ok((batch, classes))
}

fn smoothing(value: f64) -> Result<f64, Diagnostic> {
    if value.is_finite() && (0.0..1.0).contains(&value) {
        Ok(value)
    } else {
        Err(domain(
            Span::default(),
            "label smoothing must be finite and in [0, 1)",
        ))
    }
}

struct ShiftedPartition {
    maximum: f64,
    tail: f64,
}

impl ShiftedPartition {
    fn new(row: &[FiniteFloat]) -> Result<Self, Diagnostic> {
        // Geometry ensures every visited row has a class. Reserve one
        // maximum term (exactly 1) so a small but representable tail is
        // not rounded away before taking the logarithm.
        let mut pivot = 0;
        for (index, value) in row.iter().enumerate().skip(1) {
            if value.get() > row[pivot].get() {
                pivot = index;
            }
        }
        let maximum = row[pivot].get();
        let tail = compensated(
            row.iter()
                .enumerate()
                .filter(|(index, _)| *index != pivot)
                .map(|(_, value)| Ok((value.get() - maximum).exp())),
            Span::default(),
        )?;
        Ok(Self { maximum, tail })
    }

    fn probability(&self, logit: f64, denominator: f64) -> f64 {
        (logit - self.maximum).exp() / denominator
    }

    fn weighted_gap(&self, logit: f64, weight: f64, divisor: f64) -> f64 {
        let gap = self.maximum - logit;
        if gap.is_finite() {
            (gap / divisor) * weight
        } else {
            // Only the subtraction overflowed; the weighted gap can still
            // fit. Divide before applying the weight for a uniform prior.
            let half_gap = self.maximum * 0.5 - logit * 0.5;
            (half_gap / divisor) * (weight * 2.0)
        }
    }
}

pub fn softmax_cross_entropy(
    logits: &NumericTensor,
    targets: &[usize],
    label_smoothing: f64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    softmax_cross_entropy_with_budget(logits, Labels::Host(targets), label_smoothing, &mut budget)
}

pub(crate) fn softmax_cross_entropy_with_budget(
    logits: &NumericTensor,
    targets: Labels<'_>,
    label_smoothing: f64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (batch, classes) = geometry(logits, targets)?;
    let smooth = smoothing(label_smoothing)?;
    budget.charge(logits.len() as u64 * 8 + batch as u64 * 6, Span::default())?;
    let mut output = buffer(batch, budget, Span::default())?;
    for row in 0..batch {
        let target = targets.at(row);
        let cells = &logits.cells()[row * classes..(row + 1) * classes];
        let partition = ShiftedPartition::new(cells)?;
        let target_gap = partition.weighted_gap(cells[target].get(), 1.0 - smooth, 1.0);
        let uniform_gap = if smooth == 0.0 {
            0.0
        } else {
            compensated(
                cells
                    .iter()
                    .map(|value| Ok(partition.weighted_gap(value.get(), smooth, classes as f64))),
                Span::default(),
            )?
        };
        output.push(finite_number(
            partition.tail.ln_1p() + target_gap + uniform_gap,
            Span::default(),
        )?);
    }
    finish(output, &[batch])
}

pub fn softmax_cross_entropy_backward(
    logits: &NumericTensor,
    targets: &[usize],
    label_smoothing: f64,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    softmax_cross_entropy_backward_with_budget(
        logits,
        Labels::Host(targets),
        label_smoothing,
        upstream,
        &mut budget,
    )
}

pub(crate) fn softmax_cross_entropy_backward_with_budget(
    logits: &NumericTensor,
    targets: Labels<'_>,
    label_smoothing: f64,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (batch, classes) = geometry(logits, targets)?;
    let smooth = smoothing(label_smoothing)?;
    if upstream.shape() != [batch] {
        return Err(shape_error(
            "cross entropy backward requires one upstream value per row",
        ));
    }
    budget.charge(logits.len() as u64 * 12 + batch as u64 * 8, Span::default())?;
    let mut output = buffer(logits.len(), budget, Span::default())?;
    for row in 0..batch {
        let target = targets.at(row);
        let start = row * classes;
        let cells = &logits.cells()[start..start + classes];
        let partition = ShiftedPartition::new(cells)?;
        let g = upstream.cells()[row].get();
        let denominator = 1.0 + partition.tail;
        let uniform = smooth / classes as f64;
        let non_target =
            |value: FiniteFloat| partition.probability(value.get(), denominator) - uniform;
        // Compute the target component by conservation, not p(target)-1:
        // p(target) may round to 1 even with nonzero off-target gradients.
        let target_gradient = -compensated(
            cells
                .iter()
                .enumerate()
                .filter(|(class, _)| *class != target)
                .map(|(_, value)| Ok(non_target(*value))),
            Span::default(),
        )?;
        for (class, value) in cells.iter().enumerate() {
            let gradient = if class == target {
                target_gradient
            } else {
                non_target(*value)
            };
            output.push(finite_number(g * gradient, Span::default())?);
        }
    }
    finish(output, logits.shape())
}

/// Return the top classes independently per logits row. The indices are
/// flattened in row-major order; the scores retain [batch, count] shape.
/// Lower class indices win a tie, including equal signed zeros.
pub fn class_topk(
    logits: &NumericTensor,
    count: usize,
    limits: TensorLimits,
) -> Result<(IntegerVector, NumericTensor), Diagnostic> {
    class_topk_with_budget(logits, count, &mut limits.budget())
}

pub(crate) fn class_topk_with_budget(
    logits: &NumericTensor,
    count: usize,
    budget: &mut Budget,
) -> Result<(IntegerVector, NumericTensor), Diagnostic> {
    let (batch, classes) = logits_shape(logits.shape())?;
    if count > classes {
        return Err(Diagnostic::new(
            DiagnosticKind::VectorIndex,
            Span::default(),
            format!("requested {count} top classes from a row with {classes} classes"),
        ));
    }
    let shape = [batch, count];
    let total = crate::value::tensor_element_count(&shape)
        .ok_or_else(|| shape_error("top classification output exceeds tensor bounds"))?;
    let levels = u64::from(usize::BITS - count.leading_zeros());
    budget.charge(
        (logits.len() as u64 + total as u64) * levels,
        Span::default(),
    )?;
    let mut indices = buffer(total, budget, Span::default())?;
    let mut scores = buffer(total, budget, Span::default())?;
    // A zero result requires no per-class work or heap, including batch zero.
    if total != 0 {
        let mut ranking = buffer(count, budget, Span::default())?;
        for row in logits.cells().chunks_exact(classes) {
            crate::numeric::topk::rank_into(row, count, &mut ranking);
            indices.extend_from_slice(&ranking);
            scores.extend(ranking.iter().map(|&class| row[class as usize]));
        }
    }
    Ok((
        IntegerVector::from_values(indices).expect("bounded ranking index vector"),
        finish(scores, &shape)?,
    ))
}
