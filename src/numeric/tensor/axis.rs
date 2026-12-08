//! Explicitly budgeted axis-wise tensor kernels.
//!
//! The routines in this module operate directly on immutable row-major tensor
//! storage.  They do not materialize transposes or expanded intermediates, and
//! all result payloads are charged through the caller's shared execution budget.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain, log_shifted_partition, CompensatedSum},
    value::{finite_number, FiniteFloat, NumericTensor, MAX_TENSOR_RANK},
};

use super::{
    checked_shape,
    exact_sum::{replay_scan_from, sum_with_overflow_fallback},
    finish,
    linear::exact_products,
    reduction_ext::l2_gradient_cell,
    shape_error,
    variance::{exponent_product, weighted_exponential_tail, VarianceGroup, MIN_WEIGHTED_SHIFT},
    TensorLimits,
};

#[derive(Clone, Copy, Debug)]
struct AxisPlan {
    shape: [usize; MAX_TENSOR_RANK],
    rank: usize,
    axis: usize,
    extent: usize,
    count: usize,
    inner: usize,
    groups: usize,
}

impl AxisPlan {
    fn new(shape: &[usize], axis: usize) -> Result<Self, Diagnostic> {
        let count = checked_shape(shape)?;
        if axis >= shape.len() {
            return Err(shape_error("tensor axis is outside the input rank"));
        }
        let mut stored = [0; MAX_TENSOR_RANK];
        stored[..shape.len()].copy_from_slice(shape);
        let extent = shape[axis];
        // A valid zero-cell shape may contain enormous products of unused
        // axes. There is then no input group or stride to compute, even if
        // the selected axis has nonzero extent.
        let (inner, groups) = if count == 0 {
            (0, 0)
        } else {
            (shape[axis + 1..].iter().product::<usize>(), count / extent)
        };
        Ok(Self {
            shape: stored,
            rank: shape.len(),
            axis,
            extent,
            count,
            inner,
            groups,
        })
    }

    fn input_shape(&self) -> &[usize] {
        &self.shape[..self.rank]
    }

    fn reduced_shape(&self, keep_dims: bool) -> ([usize; MAX_TENSOR_RANK], usize) {
        let mut shape = self.shape;
        if keep_dims {
            shape[self.axis] = 1;
            (shape, self.rank)
        } else {
            shape.copy_within(self.axis + 1..self.rank, self.axis);
            (shape, self.rank - 1)
        }
    }

    fn group_base(&self, group: usize) -> usize {
        let outer = group / self.inner;
        let inner = group % self.inner;
        outer * self.extent * self.inner + inner
    }

    fn input_index(&self, group: usize, axis_index: usize) -> usize {
        self.group_base(group) + axis_index * self.inner
    }

    fn reduced_offset_from_input(&self, flat: usize) -> usize {
        let row = self.extent * self.inner;
        (flat / row) * self.inner + flat % self.inner
    }

    fn require_nonempty(&self, operation: &str) -> Result<(), Diagnostic> {
        if self.extent == 0 {
            Err(domain(
                Span::default(),
                &format!("{operation} requires a nonempty reduction axis"),
            ))
        } else {
            Ok(())
        }
    }

    fn same_shape(&self, tensor: &NumericTensor, operation: &str) -> Result<(), Diagnostic> {
        if tensor.shape() == self.input_shape() {
            Ok(())
        } else {
            Err(shape_error(operation))
        }
    }

    fn exact_reduced_shape(
        &self,
        keep_dims: bool,
        tensor: &NumericTensor,
        operation: &str,
    ) -> Result<(), Diagnostic> {
        let (shape, rank) = self.reduced_shape(keep_dims);
        if tensor.shape() == &shape[..rank] {
            Ok(())
        } else {
            Err(shape_error(operation))
        }
    }
}

fn charge_work(budget: &mut Budget, units: usize, per_cell: u64) -> Result<(), Diagnostic> {
    let work = (units as u64).checked_mul(per_cell).ok_or_else(|| {
        Diagnostic::new(
            crate::diagnostics::DiagnosticKind::ExecutionLimit,
            Span::default(),
            "tensor axis work overflow",
        )
    })?;
    budget.charge(work, Span::default())
}

fn stable_mean(
    cells: &[FiniteFloat],
    plan: AxisPlan,
    group: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<f64, Diagnostic> {
    let denominator = plan.extent as f64;
    let values = || (0..plan.extent).map(|axis| cells[plan.input_index(group, axis)].get());
    if let Ok(sum) = compensated(values().map(Ok), span) {
        return Ok(sum / denominator);
    }
    exact_products::mean_terms(values(), budget)
}

fn stable_l2_group(
    cells: &[FiniteFloat],
    plan: AxisPlan,
    group: usize,
    span: Span,
) -> Result<(f64, f64), Diagnostic> {
    let scale = (0..plan.extent)
        .map(|axis| cells[plan.input_index(group, axis)].get().abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok((0.0, 0.0));
    }
    let squares = (0..plan.extent).map(|axis| {
        let normalized = cells[plan.input_index(group, axis)].get() / scale;
        Ok(normalized * normalized)
    });
    Ok((scale, compensated(squares, span)?.sqrt()))
}

fn shifted_exp(value: f64, maximum: f64) -> f64 {
    let shifted = value - maximum;
    if shifted.is_finite() {
        shifted.exp()
    } else {
        0.0
    }
}

fn log_partition_group(
    cells: &[FiniteFloat],
    plan: AxisPlan,
    group: usize,
    span: Span,
) -> Result<(f64, f64), Diagnostic> {
    let maximum = (0..plan.extent)
        .map(|axis| cells[plan.input_index(group, axis)].get())
        .fold(f64::NEG_INFINITY, f64::max);
    let shifts = (0..plan.extent).map(|axis| cells[plan.input_index(group, axis)].get() - maximum);
    Ok((maximum, log_shifted_partition(shifts, span)?))
}

fn dot_group(
    left: &[FiniteFloat],
    right: &[FiniteFloat],
    plan: AxisPlan,
    group: usize,
    span: Span,
) -> Result<f64, Diagnostic> {
    let terms = (0..plan.extent).map(|axis| {
        let index = plan.input_index(group, axis);
        finite_number(left[index].get() * right[index].get(), span).map(FiniteFloat::get)
    });
    compensated(terms, span)
}

/// Arithmetic mean over one axis.
pub fn mean_axis(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    mean_axis_with_budget(input, axis, keep_dims, &mut limits.budget())
}

pub(crate) fn mean_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor mean")?;
    let (shape, rank) = plan.reduced_shape(keep_dims);
    let target = &shape[..rank];
    charge_work(budget, plan.groups, (4 + plan.rank) as u64)?;
    charge_work(budget, input.len(), 5)?;
    let span = Span::default();
    let mut output = buffer(plan.groups, budget, span)?;
    for group in 0..plan.groups {
        output.push(finite_number(
            stable_mean(input.cells(), plan, group, budget, span)?,
            span,
        )?);
    }
    finish(output, target)
}

/// Reverse pass for `mean_axis`.
pub fn mean_axis_backward(
    original_shape: &[usize],
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    mean_axis_backward_with_budget(
        original_shape,
        axis,
        keep_dims,
        upstream,
        &mut limits.budget(),
    )
}

pub(crate) fn mean_axis_backward_with_budget(
    original_shape: &[usize],
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(original_shape, axis)?;
    plan.require_nonempty("tensor mean")?;
    plan.exact_reduced_shape(
        keep_dims,
        upstream,
        "tensor mean backward requires the exact reduced shape",
    )?;
    charge_work(budget, plan.count, (3 + plan.rank) as u64)?;
    let span = Span::default();
    let mut output = buffer(plan.count, budget, span)?;
    let denominator = plan.extent as f64;
    for flat in 0..plan.count {
        let reduced = plan.reduced_offset_from_input(flat);
        output.push(finite_number(
            upstream.cells()[reduced].get() / denominator,
            span,
        )?);
    }
    finish(output, original_shape)
}

/// Population variance over one axis.  The mean and squared deviations are
/// evaluated independently for each row-major axis group.
pub fn variance_axis(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    variance_axis_with_budget(input, axis, keep_dims, &mut limits.budget())
}

pub(crate) fn variance_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor variance")?;
    let (shape, rank) = plan.reduced_shape(keep_dims);
    let span = Span::default();
    charge_work(budget, plan.groups, (6 + plan.rank) as u64)?;
    charge_work(budget, input.len(), 13)?;
    let mut output = buffer(plan.groups, budget, span)?;
    for group in 0..plan.groups {
        let base = plan.group_base(group);
        let values = || (0..plan.extent).map(|axis| input.cells()[base + axis * plan.inner].get());
        let statistics = VarianceGroup::new(values, plan.extent, span)?;
        output.push(finite_number(statistics.population(values(), span)?, span)?);
    }
    finish(output, &shape[..rank])
}

/// Reverse pass for population variance: `2 * (x - mean(x)) / n` times the
/// upstream cotangent.
pub fn variance_axis_backward(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    variance_axis_backward_with_budget(input, axis, keep_dims, upstream, &mut limits.budget())
}

pub(crate) fn variance_axis_backward_with_budget(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor variance")?;
    plan.exact_reduced_shape(
        keep_dims,
        upstream,
        "tensor variance backward requires the exact reduced shape",
    )?;
    let span = Span::default();
    charge_work(budget, plan.groups, (4 + plan.rank) as u64)?;
    // Bound the shifted mean, physical-sum retry, strided writes, and
    // exponent decomposition of all four factors in a worst-case cell.
    charge_work(budget, input.len(), 44)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let gradient = upstream.cells()[group].get();
        if gradient == 0.0 {
            continue;
        }
        let base = plan.group_base(group);
        let values = || (0..plan.extent).map(|axis| input.cells()[base + axis * plan.inner].get());
        let statistics = VarianceGroup::new(values, plan.extent, span)?;
        let sum = statistics.physical_sum(values(), span);
        for (axis, value) in values().enumerate() {
            output[base + axis * plan.inner] =
                finite_number(statistics.gradient(value, gradient, sum), span)?;
        }
    }
    finish(output, input.shape())
}

/// Root-mean-square reduction over one axis.  Scaling before squaring permits
/// finite RMS values even when the unscaled sum of squares would overflow.
pub fn rms_axis(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    rms_axis_with_budget(input, axis, keep_dims, &mut limits.budget())
}

pub(crate) fn rms_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor rms")?;
    let (shape, rank) = plan.reduced_shape(keep_dims);
    let span = Span::default();
    charge_work(budget, plan.groups, (4 + plan.rank) as u64)?;
    charge_work(budget, input.len(), 7)?;
    let mut output = buffer(plan.groups, budget, span)?;
    for group in 0..plan.groups {
        let (scale, normalized_norm) = stable_l2_group(input.cells(), plan, group, span)?;
        let rms = if scale == 0.0 {
            0.0
        } else {
            let normalized_rms = normalized_norm / (plan.extent as f64).sqrt();
            finite_number(scale * normalized_rms, span)?.get()
        };
        output.push(finite_number(rms, span)?);
    }
    finish(output, &shape[..rank])
}

/// Reverse pass for RMS. A zero-valued group has the zero subgradient.
pub fn rms_axis_backward(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    rms_axis_backward_with_budget(input, axis, keep_dims, upstream, &mut limits.budget())
}

pub(crate) fn rms_axis_backward_with_budget(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor rms")?;
    plan.exact_reduced_shape(
        keep_dims,
        upstream,
        "tensor rms backward requires the exact reduced shape",
    )?;
    let span = Span::default();
    charge_work(budget, plan.groups, (4 + plan.rank) as u64)?;
    charge_work(budget, input.len(), 12)?;
    let denominator = plan.extent as f64;
    let count_root = denominator.sqrt();
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let (scale, normalized_norm) = stable_l2_group(input.cells(), plan, group, span)?;
        if scale == 0.0 {
            continue;
        }
        let root = scale * (normalized_norm / count_root);
        let g = upstream.cells()[group].get();
        for offset in 0..plan.extent {
            let index = plan.input_index(group, offset);
            let x = input.cells()[index].get();
            let value = if x == 0.0 || g == 0.0 {
                g * x
            } else {
                let direction = if root.is_normal() {
                    (x / root) / denominator
                } else {
                    0.0
                };
                if direction.is_normal() {
                    g * direction
                } else {
                    // Instead of dividing by the rounded physical RMS,
                    // g*x / (scale * normalized_norm * sqrt(n)) keeps
                    // both the unrounded norm and the weighted direction.
                    budget.charge(25, span)?;
                    l2_gradient_cell(x, g, scale, normalized_norm * count_root)
                }
            };
            output[index] = finite_number(value, span)?;
        }
    }
    finish(output, input.shape())
}

/// Stable log-sum-exp reduction over one axis.
pub fn logsumexp_axis(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    logsumexp_axis_with_budget(input, axis, keep_dims, &mut limits.budget())
}

pub(crate) fn logsumexp_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor logsumexp")?;
    let (shape, rank) = plan.reduced_shape(keep_dims);
    let span = Span::default();
    charge_work(budget, plan.groups, (5 + plan.rank) as u64)?;
    charge_work(budget, input.len(), 8)?;
    let mut output = buffer(plan.groups, budget, span)?;
    for group in 0..plan.groups {
        let (maximum, log_sum) = log_partition_group(input.cells(), plan, group, span)?;
        output.push(finite_number(maximum + log_sum, span)?);
    }
    finish(output, &shape[..rank])
}

/// Reverse pass for log-sum-exp, equal to a softmax-weighted upstream.
pub fn logsumexp_axis_backward(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    logsumexp_axis_backward_with_budget(input, axis, keep_dims, upstream, &mut limits.budget())
}

pub(crate) fn logsumexp_axis_backward_with_budget(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor logsumexp")?;
    plan.exact_reduced_shape(
        keep_dims,
        upstream,
        "tensor logsumexp backward requires the exact reduced shape",
    )?;
    let span = Span::default();
    charge_work(budget, input.len(), 12)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let (maximum, log_sum) = log_partition_group(input.cells(), plan, group, span)?;
        let normalization = log_sum.exp();
        let upstream_value = upstream.cells()[group].get();
        for axis_index in 0..plan.extent {
            let index = plan.input_index(group, axis_index);
            let shift = input.cells()[index].get() - maximum;
            let probability = shift.exp() / normalization;
            let value =
                if !probability.is_normal() && shift >= MIN_WEIGHTED_SHIFT && upstream_value != 0.0
                {
                    // A rounded-to-zero tail can contribute a finite gradient
                    // when multiplied by a large cotangent. Carry the four
                    // exponent factors separately until the final rounding.
                    // Below -1456, even MAX * exp(shift) is below half the
                    // least subnormal, so no finite cotangent can rescue it.
                    budget.charge(8, span)?;
                    weighted_exponential_tail(shift, normalization, upstream_value)
                } else {
                    upstream_value * probability
                };
            output[index] = finite_number(value, span)?;
        }
    }
    finish(output, input.shape())
}

/// Stable softmax over one axis.
pub fn softmax_axis(
    input: &NumericTensor,
    axis: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    softmax_axis_with_budget(input, axis, &mut limits.budget())
}

pub(crate) fn softmax_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor softmax")?;
    let span = Span::default();
    charge_work(budget, input.len(), 12)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let (maximum, log_sum) = log_partition_group(input.cells(), plan, group, span)?;
        let normalization = log_sum.exp();
        for axis_index in 0..plan.extent {
            let index = plan.input_index(group, axis_index);
            output[index] = finite_number(
                shifted_exp(input.cells()[index].get(), maximum) / normalization,
                span,
            )?;
        }
    }
    finish(output, input.shape())
}

/// Apply a softmax probability before it is rounded into the binary64 tail.
fn softmax_cotangent_weight(
    probability: f64,
    logit: f64,
    partition: Option<(f64, f64)>,
    weight: f64,
) -> f64 {
    if probability.is_normal() || weight == 0.0 {
        return probability * weight;
    }
    if let Some((maximum, normalization)) = partition {
        let shift = logit - maximum;
        if shift >= MIN_WEIGHTED_SHIFT {
            return weighted_exponential_tail(shift, normalization, weight);
        }
    }
    probability * weight
}

/// Apply a log-probability to a bounded normalized sum and its original scale.
/// At this cutoff, even MAX times the tensor element cap times exp(shift)
/// rounds below half the least subnormal.
const MIN_SCALED_LOG_PROBABILITY: f64 = -1500.0;

fn scale_log_probability_tail(shift: f64, denominator: f64, sum: f64, scale: f64) -> f64 {
    let factor = (shift * 0.25).exp();
    exponent_product([sum / denominator, scale, factor, factor, factor, factor])
}

/// Vector-Jacobian product for axis softmax.
pub fn softmax_axis_backward(
    input: &NumericTensor,
    axis: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    softmax_axis_backward_with_budget(input, axis, upstream, &mut limits.budget())
}

pub(crate) fn softmax_axis_backward_with_budget(
    input: &NumericTensor,
    axis: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor softmax")?;
    plan.same_shape(
        upstream,
        "tensor softmax backward requires upstream to match the input shape",
    )?;
    let span = Span::default();
    charge_work(budget, input.len(), 20)?;
    let softmax = softmax_axis_with_budget(input, axis, budget)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let indices = || (0..plan.extent).map(|i| plan.input_index(group, i));
        let first = upstream.cells()[plan.input_index(group, 0)].get();
        if indices().all(|i| upstream.cells()[i].get() == first) {
            continue;
        }
        let tail_partition = if indices().any(|i| !softmax.cells()[i].get().is_normal()) {
            // No additional tensor buffer: reconstruct the shifted partition
            // only for groups where a stored probability lost precision.
            charge_work(budget, plan.extent, 12)?;
            let (maximum, log_sum) = log_partition_group(input.cells(), plan, group, span)?;
            Some((maximum, log_sum.exp()))
        } else {
            None
        };
        let weight = |index: usize, value: f64| {
            softmax_cotangent_weight(
                softmax.cells()[index].get(),
                input.cells()[index].get(),
                tail_partition,
                value,
            )
        };
        let center = if tail_partition.is_some() {
            compensated(
                indices().map(|i| Ok(weight(i, upstream.cells()[i].get()))),
                span,
            )
        } else {
            dot_group(softmax.cells(), upstream.cells(), plan, group, span)
        };
        let center = match center {
            Ok(value) => value,
            Err(_) => {
                // A convex average of finite gradients stays in their
                // range even if rounding causes the partial dot to exceed it.
                let scale = indices()
                    .map(|i| upstream.cells()[i].get().abs())
                    .fold(0.0, f64::max);
                let terms = indices()
                    .map(|i| Ok(softmax.cells()[i].get() * (upstream.cells()[i].get() / scale)));
                compensated(terms, span)?.clamp(-1.0, 1.0) * scale
            }
        };
        let dominant = indices().find(|&i| softmax.cells()[i].get() == 1.0);
        let mut tail_gradient = CompensatedSum::default();
        for index in indices() {
            if dominant == Some(index) {
                // Restore this coordinate by ordered conservation below.
                continue;
            }
            let gradient = upstream.cells()[index].get();
            let difference = gradient - center;
            let value = if difference.is_finite() {
                weight(index, difference)
            } else if let Some((maximum, denominator)) =
                tail_partition.filter(|_| !softmax.cells()[index].get().is_normal())
            {
                let shift = input.cells()[index].get() - maximum;
                if shift < MIN_SCALED_LOG_PROBABILITY {
                    0.0
                } else {
                    // Range beyond MAX can only come from opposing
                    // signs. Combine half the difference before weighting;
                    // separately rounded tails could both round to zero.
                    let half_difference = gradient * 0.5 - center * 0.5;
                    scale_log_probability_tail(shift, denominator, half_difference, 2.0)
                }
            } else {
                weight(index, gradient) - weight(index, center)
            };
            let value = finite_number(value, span)?;
            if dominant.is_some() {
                tail_gradient.add::<false>(value.get(), span)?;
            }
            output[index] = value;
        }
        if let Some(index) = dominant {
            let residual = tail_gradient.finish(span)?;
            if residual != 0.0 {
                output[index] = finite_number(-residual, span)?;
            }
        }
    }
    finish(output, input.shape())
}

/// Stable log-softmax over one axis.
pub fn log_softmax_axis(
    input: &NumericTensor,
    axis: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    log_softmax_axis_with_budget(input, axis, &mut limits.budget())
}

pub(crate) fn log_softmax_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor log-softmax")?;
    let span = Span::default();
    charge_work(budget, input.len(), 12)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let (maximum, log_sum) = log_partition_group(input.cells(), plan, group, span)?;
        for axis_index in 0..plan.extent {
            let index = plan.input_index(group, axis_index);
            // Adding the maximum back first can erase the whole normalizer
            // when scores share a very large offset. Stay in shifted scores.
            output[index] = finite_number((input.cells()[index].get() - maximum) - log_sum, span)?;
        }
    }
    finish(output, input.shape())
}

/// Vector-Jacobian product for log-softmax.
pub fn log_softmax_axis_backward(
    input: &NumericTensor,
    axis: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    log_softmax_axis_backward_with_budget(input, axis, upstream, &mut limits.budget())
}

pub(crate) fn log_softmax_axis_backward_with_budget(
    input: &NumericTensor,
    axis: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor log-softmax")?;
    plan.same_shape(
        upstream,
        "tensor log-softmax backward requires upstream to match the input shape",
    )?;
    let span = Span::default();
    charge_work(budget, input.len(), 20)?;
    let log_softmax = log_softmax_axis_with_budget(input, axis, budget)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let indices = || (0..plan.extent).map(|i| plan.input_index(group, i));
        let (sum, scale) = match compensated(indices().map(|i| Ok(upstream.cells()[i].get())), span)
        {
            Ok(sum) => (sum, None),
            Err(_) => {
                // Both the normalization and the subtraction must take
                // place before restoring gradient scale. The raw group sum
                // can be unrepresentable while every resulting cell is finite.
                charge_work(budget, plan.extent, 6)?;
                let head = plan.input_index(group, 0);
                if indices().all(|i| {
                    input.cells()[i] == input.cells()[head]
                        && upstream.cells()[i] == upstream.cells()[head]
                }) {
                    // Uniform probabilities and constant gradients
                    // cancel exactly; avoid amplifying probability rounding.
                    continue;
                }
                let mut positive = false;
                let mut negative = false;
                for index in indices() {
                    let value = upstream.cells()[index].get();
                    positive |= value > 0.0;
                    negative |= value < 0.0;
                }
                let recovered = if positive && negative {
                    // Opposing signs can make a transient overflow finite.
                    // Try a bounded exact sum before scaling away small terms.
                    match sum_with_overflow_fallback(
                        indices().map(|i| upstream.cells()[i].get()),
                        budget,
                        span,
                    ) {
                        Ok(value) => Some(value.get()),
                        Err(error) if error.kind == DiagnosticKind::NonFiniteNumber => None,
                        Err(error) => return Err(error),
                    }
                } else {
                    None
                };
                if let Some(exact) = recovered {
                    (exact, None)
                } else {
                    // A truly unrepresentable total can still yield finite
                    // individual adjoints when kept in scaled coordinates.
                    let scale = indices()
                        .map(|i| upstream.cells()[i].get().abs())
                        .fold(0.0, f64::max);
                    let normalized = compensated(
                        indices().map(|i| Ok(upstream.cells()[i].get() / scale)),
                        span,
                    )?;
                    (normalized, Some(scale))
                }
            }
        };
        let tail_partition = if sum != 0.0
            && indices().any(|i| {
                let log_probability = log_softmax.cells()[i].get();
                log_probability >= MIN_SCALED_LOG_PROBABILITY && !log_probability.exp().is_normal()
            }) {
            charge_work(budget, plan.extent, 12)?;
            let (maximum, log_sum) = log_partition_group(input.cells(), plan, group, span)?;
            Some((maximum, log_sum.exp()))
        } else {
            None
        };
        for index in indices() {
            let probability = log_softmax.cells()[index].get().exp();
            let gradient = upstream.cells()[index].get();
            let tail = tail_partition.filter(|(maximum, _)| {
                !probability.is_normal()
                    && input.cells()[index].get() - maximum >= MIN_SCALED_LOG_PROBABILITY
            });
            let value = if let Some((maximum, denominator)) = tail {
                // Reconstruct exp(logit-max) and the denominator separately
                // so subtracting log(denominator) from a large negative logit
                // does not discard low bits before exponentiation.
                budget.charge(8, span)?;
                let shift = input.cells()[index].get() - maximum;
                gradient - scale_log_probability_tail(shift, denominator, sum, scale.unwrap_or(1.0))
            } else {
                match scale {
                    Some(scale) => probability.mul_add(-sum, gradient / scale) * scale,
                    None => gradient - probability * sum,
                }
            };
            output[index] = finite_number(value, span)?;
        }
    }
    finish(output, input.shape())
}

/// L2-normalize every group along one axis.  A zero-norm group is rejected so
/// that the operation and its derivative have a single deterministic domain.
pub fn normalize_axis(
    input: &NumericTensor,
    axis: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    normalize_axis_with_budget(input, axis, &mut limits.budget())
}

pub(crate) fn normalize_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor normalize")?;
    let span = Span::default();
    charge_work(budget, input.len(), 12)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let (scale, normalized_norm) = stable_l2_group(input.cells(), plan, group, span)?;
        if scale == 0.0 {
            return Err(domain(span, "tensor normalize requires nonzero axis norms"));
        }
        for axis_index in 0..plan.extent {
            let index = plan.input_index(group, axis_index);
            let scaled = input.cells()[index].get() / scale;
            output[index] = finite_number(scaled / normalized_norm, span)?;
        }
    }
    finish(output, input.shape())
}

/// Vector-Jacobian product for L2 normalization.
pub fn normalize_axis_backward(
    input: &NumericTensor,
    axis: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    normalize_axis_backward_with_budget(input, axis, upstream, &mut limits.budget())
}

pub(crate) fn normalize_axis_backward_with_budget(
    input: &NumericTensor,
    axis: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    plan.require_nonempty("tensor normalize")?;
    plan.same_shape(
        upstream,
        "tensor normalize backward requires upstream to match the input shape",
    )?;
    let span = Span::default();
    charge_work(budget, input.len(), 24)?;
    let normalized = normalize_axis_with_budget(input, axis, budget)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let (scale, normalized_norm) = stable_l2_group(input.cells(), plan, group, span)?;
        let dot = dot_group(normalized.cells(), upstream.cells(), plan, group, span)?;
        for axis_index in 0..plan.extent {
            let index = plan.input_index(group, axis_index);
            let projected = normalized.cells()[index].get() * dot;
            let scaled = (upstream.cells()[index].get() - projected) / scale;
            output[index] = finite_number(scaled / normalized_norm, span)?;
        }
    }
    finish(output, input.shape())
}

/// Reverse one axis. The operation is its own derivative permutation.
pub fn reverse_axis(
    input: &NumericTensor,
    axis: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    reverse_axis_with_budget(input, axis, &mut limits.budget())
}

pub(crate) fn reverse_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    let span = Span::default();
    charge_work(budget, input.len(), (2 + plan.rank) as u64)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        for axis_index in 0..plan.extent {
            let from = plan.input_index(group, axis_index);
            let to = plan.input_index(group, plan.extent - 1 - axis_index);
            output[to] = input.cells()[from];
        }
    }
    finish(output, input.shape())
}

pub(crate) fn reverse_axis_backward_with_budget(
    input_shape: &[usize],
    axis: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input_shape, axis)?;
    plan.same_shape(
        upstream,
        "tensor reverse backward requires upstream to match the input shape",
    )?;
    reverse_axis_with_budget(upstream, axis, budget)
}

/// Select a half-open range from one axis. The result keeps the original rank.
pub fn slice_axis(
    input: &NumericTensor,
    axis: usize,
    start: usize,
    end: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    slice_axis_with_budget(input, axis, start, end, &mut limits.budget())
}

pub(crate) fn slice_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    start: usize,
    end: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    if start > end || end > plan.extent {
        return Err(shape_error("tensor slice bounds exceed the selected axis"));
    }
    let width = end - start;
    let mut shape = [0; MAX_TENSOR_RANK];
    shape[..plan.rank].copy_from_slice(input.shape());
    shape[axis] = width;
    let target = &shape[..plan.rank];
    let output_count = checked_shape(target)?;
    let span = Span::default();
    charge_work(budget, output_count, (3 + plan.rank) as u64)?;
    let mut output = buffer(output_count, budget, span)?;
    if output_count != 0 {
        let slab_width = plan.extent * plan.inner;
        let selected = start * plan.inner..end * plan.inner;
        for slab in input.cells().chunks_exact(slab_width) {
            output.extend_from_slice(&slab[selected.clone()]);
        }
    }
    finish(output, target)
}

/// Scatter a slice cotangent back into an input-shaped zero tensor.
pub fn slice_axis_backward(
    original_shape: &[usize],
    axis: usize,
    start: usize,
    end: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    slice_axis_backward_with_budget(
        original_shape,
        axis,
        start,
        end,
        upstream,
        &mut limits.budget(),
    )
}

pub(crate) fn slice_axis_backward_with_budget(
    original_shape: &[usize],
    axis: usize,
    start: usize,
    end: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(original_shape, axis)?;
    if start > end || end > plan.extent {
        return Err(shape_error("tensor slice bounds exceed the selected axis"));
    }
    let mut sliced = [0; MAX_TENSOR_RANK];
    sliced[..plan.rank].copy_from_slice(original_shape);
    sliced[axis] = end - start;
    if upstream.shape() != &sliced[..plan.rank] {
        return Err(shape_error(
            "tensor slice backward requires the exact forward slice shape",
        ));
    }
    let span = Span::default();
    charge_work(budget, plan.count, (3 + plan.rank) as u64)?;
    let mut output = buffer(plan.count, budget, span)?;
    output.resize(plan.count, finite_number(0.0, span)?);
    if !upstream.is_empty() {
        let output_width = plan.extent * plan.inner;
        let upstream_width = (end - start) * plan.inner;
        let selected = start * plan.inner..end * plan.inner;
        for (output, upstream) in output
            .chunks_exact_mut(output_width)
            .zip(upstream.cells().chunks_exact(upstream_width))
        {
            output[selected.clone()].copy_from_slice(upstream);
        }
    }
    finish(output, original_shape)
}

fn validate_permutation(rank: usize, axes: &[usize]) -> Result<(), Diagnostic> {
    if axes.len() != rank {
        return Err(shape_error(
            "tensor permutation must specify exactly one axis per input dimension",
        ));
    }
    let mut seen = [false; MAX_TENSOR_RANK];
    for &axis in axes {
        if axis >= rank || seen[axis] {
            return Err(shape_error(
                "tensor permutation axes must be unique and within the input rank",
            ));
        }
        seen[axis] = true;
    }
    Ok(())
}

pub(crate) fn permute_shape(
    input: &[usize],
    axes: &[usize],
    output: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    checked_shape(input)?;
    validate_permutation(input.len(), axes)?;
    for (to, &from) in axes.iter().enumerate() {
        output[to] = input[from];
    }
    Ok(input.len())
}

pub(crate) fn slice_shape(
    input: &[usize],
    axis: usize,
    start: usize,
    end: usize,
    output: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    checked_shape(input)?;
    if axis >= input.len() {
        return Err(shape_error("tensor slice axis is outside the input rank"));
    }
    if start > end || end > input[axis] {
        return Err(shape_error("tensor slice bounds exceed the selected axis"));
    }
    output[..input.len()].copy_from_slice(input);
    output[axis] = end - start;
    checked_shape(&output[..input.len()])?;
    Ok(input.len())
}

/// Arbitrary rank-preserving axis permutation.
pub fn permute_axes(
    input: &NumericTensor,
    axes: &[usize],
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    permute_axes_with_budget(input, axes, &mut limits.budget())
}

pub(crate) fn permute_axes_with_budget(
    input: &NumericTensor,
    axes: &[usize],
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    validate_permutation(input.rank(), axes)?;
    let span = Span::default();
    charge_work(budget, input.len(), (1 + 2 * input.rank()) as u64)?;
    if input.permutation_reuses_storage(axes) {
        return Ok(input
            .permute(axes)
            .expect("validated tensor view permutation"));
    }
    budget.charge_vector_allocation(input.len() * std::mem::size_of::<FiniteFloat>(), span)?;
    input.permute(axes).ok_or_else(|| {
        crate::diagnostics::Diagnostic::new(
            crate::diagnostics::DiagnosticKind::VectorAllocation,
            span,
            "cannot reserve tensor permutation",
        )
    })
}

/// Apply the inverse permutation to an upstream tensor.
pub fn permute_axes_backward(
    original_shape: &[usize],
    axes: &[usize],
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    permute_axes_backward_with_budget(original_shape, axes, upstream, &mut limits.budget())
}

pub(crate) fn permute_axes_backward_with_budget(
    original_shape: &[usize],
    axes: &[usize],
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    checked_shape(original_shape)?;
    validate_permutation(original_shape.len(), axes)?;
    let mut expected = [0; MAX_TENSOR_RANK];
    for (output, &input) in axes.iter().enumerate() {
        expected[output] = original_shape[input];
    }
    if upstream.shape() != &expected[..axes.len()] {
        return Err(shape_error(
            "tensor permutation backward requires the exact forward output shape",
        ));
    }
    let mut inverse = [0; MAX_TENSOR_RANK];
    for (output, &input) in axes.iter().enumerate() {
        inverse[input] = output;
    }
    permute_axes_with_budget(upstream, &inverse[..axes.len()], budget)
}

/// Inclusive prefix sums along one axis. Empty axes produce an empty tensor.
pub fn cumulative_sum_axis(
    input: &NumericTensor,
    axis: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    cumulative_sum_axis_with_budget(input, axis, &mut limits.budget())
}

pub(crate) fn cumulative_sum_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(input.shape(), axis)?;
    cumulative_scan_with_budget::<false>(input, plan, budget)
}

/// Reverse-mode derivative of an inclusive prefix sum is an inclusive suffix
/// sum of the upstream cotangents.
pub fn cumulative_sum_axis_backward(
    original_shape: &[usize],
    axis: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    cumulative_sum_axis_backward_with_budget(original_shape, axis, upstream, &mut limits.budget())
}

pub(crate) fn cumulative_sum_axis_backward_with_budget(
    original_shape: &[usize],
    axis: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = AxisPlan::new(original_shape, axis)?;
    plan.same_shape(
        upstream,
        "tensor cumulative-sum backward requires upstream to match the input shape",
    )?;
    cumulative_scan_with_budget::<true>(upstream, plan, budget)
}

fn cumulative_scan_with_budget<const REVERSE: bool>(
    input: &NumericTensor,
    plan: AxisPlan,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let span = Span::default();
    charge_work(budget, input.len(), (5 + plan.rank) as u64)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let base = plan.group_base(group);
        let terms = || {
            (0..plan.extent).map(|step| {
                let axis_index = if REVERSE {
                    plan.extent - 1 - step
                } else {
                    step
                };
                let index = base + axis_index * plan.inner;
                (index, input.cells()[index].get())
            })
        };
        let mut sum = CompensatedSum::default();
        for (step, (index, value)) in terms().enumerate() {
            let result = sum
                .add::<true>(value, span)
                .and_then(|()| finite_number(sum.sum + sum.correction, span));
            match result {
                Ok(value) => output[index] = value,
                Err(_) => {
                    // The running estimate can overflow even when the true
                    // current prefix and every preceding result are finite.
                    replay_scan_from(terms(), step, &mut output, budget, span)?;
                    break;
                }
            }
        }
    }
    finish(output, input.shape())
}
