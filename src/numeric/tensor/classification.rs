//! Stable multiclass cross-entropy over rank-two logits.
//!
//! Targets are checked host indices. Each row loss is computed with a
//! maximum-shifted log-partition; no probability tensor is materialized.
//! Optional label smoothing uses a uniform class prior.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain},
    value::{finite_number, NumericTensor},
};

use super::{finish, TensorLimits};

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn geometry(logits: &NumericTensor, targets: &[usize]) -> Result<(usize, usize), Diagnostic> {
    if logits.rank() != 2 {
        return Err(shape_error(
            "cross entropy logits must be rank two [batch, classes]",
        ));
    }
    let batch = logits.shape()[0];
    let classes = logits.shape()[1];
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
    if let Some(&target) = targets.iter().find(|&&target| target >= classes) {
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

fn row_partition(
    logits: &NumericTensor,
    row: usize,
    classes: usize,
) -> Result<(f64, f64), Diagnostic> {
    let start = row * classes;
    let maximum = logits.cells()[start..start + classes]
        .iter()
        .map(|value| value.get())
        .fold(f64::NEG_INFINITY, f64::max);
    let sum = compensated(
        logits.cells()[start..start + classes].iter().map(|value| {
            let shifted = value.get() - maximum;
            Ok(if shifted.is_finite() {
                shifted.exp()
            } else {
                0.0
            })
        }),
        Span::default(),
    )?;
    Ok((maximum, sum.ln()))
}

pub fn softmax_cross_entropy(
    logits: &NumericTensor,
    targets: &[usize],
    label_smoothing: f64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    softmax_cross_entropy_with_budget(logits, targets, label_smoothing, &mut budget)
}

pub(crate) fn softmax_cross_entropy_with_budget(
    logits: &NumericTensor,
    targets: &[usize],
    label_smoothing: f64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (batch, classes) = geometry(logits, targets)?;
    let smooth = smoothing(label_smoothing)?;
    budget.charge(logits.len() as u64 * 8 + batch as u64 * 6, Span::default())?;
    let mut output = buffer(batch, budget, Span::default())?;
    for (row, &target) in targets.iter().enumerate() {
        let (maximum, log_sum) = row_partition(logits, row, classes)?;
        let log_partition = finite_number(maximum + log_sum, Span::default())?.get();
        let target_logit = logits.cells()[row * classes + target].get();
        let mean_logit = if smooth == 0.0 {
            0.0
        } else {
            compensated(
                logits.cells()[row * classes..(row + 1) * classes]
                    .iter()
                    .map(|value| Ok(value.get() / classes as f64)),
                Span::default(),
            )?
        };
        let expected_logit = (1.0 - smooth) * target_logit + smooth * mean_logit;
        output.push(finite_number(
            log_partition - expected_logit,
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
        targets,
        label_smoothing,
        upstream,
        &mut budget,
    )
}

pub(crate) fn softmax_cross_entropy_backward_with_budget(
    logits: &NumericTensor,
    targets: &[usize],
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
    for (row, &target) in targets.iter().enumerate() {
        let start = row * classes;
        let (maximum, log_sum) = row_partition(logits, row, classes)?;
        let g = upstream.cells()[row].get();
        let uniform = smooth / classes as f64;
        for class in 0..classes {
            let shifted = logits.cells()[start + class].get() - maximum;
            let probability = if shifted.is_finite() {
                shifted.exp() / log_sum.exp()
            } else {
                0.0
            };
            let target_weight = uniform + if class == target { 1.0 - smooth } else { 0.0 };
            output.push(finite_number(
                g * (probability - target_weight),
                Span::default(),
            )?);
        }
    }
    finish(output, logits.shape())
}
