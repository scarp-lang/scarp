//! Explicitly budgeted axis-wise tensor kernels.
//!
//! The routines in this module operate directly on immutable row-major tensor
//! storage.  They do not materialize transposes or expanded intermediates, and
//! all result payloads are charged through the caller's shared execution budget.

use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain, log_shifted_partition, CompensatedSum},
    value::{finite_number, FiniteFloat, NumericTensor, MAX_TENSOR_RANK},
};

use super::{
    checked_shape, finish, shape_error,
    variance::{weighted_exponential_tail, VarianceGroup, MIN_WEIGHTED_SHIFT},
    TensorLimits,
};

#[derive(Clone, Copy, Debug)]
struct AxisPlan {
    shape: [usize; MAX_TENSOR_RANK],
    rank: usize,
    axis: usize,
    extent: usize,
    outer: usize,
    inner: usize,
    groups: usize,
}

impl AxisPlan {
    fn new(shape: &[usize], axis: usize) -> Result<Self, Diagnostic> {
        checked_shape(shape)?;
        if axis >= shape.len() {
            return Err(shape_error("tensor axis is outside the input rank"));
        }
        let mut stored = [0; MAX_TENSOR_RANK];
        stored[..shape.len()].copy_from_slice(shape);
        let outer = shape[..axis].iter().product::<usize>();
        let extent = shape[axis];
        let inner = shape[axis + 1..].iter().product::<usize>();
        let groups = outer.checked_mul(inner).ok_or_else(|| {
            shape_error("tensor axis group count exceeds its bounded representation")
        })?;
        Ok(Self {
            shape: stored,
            rank: shape.len(),
            axis,
            extent,
            outer,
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

// A finite binary64 is an integer times 2^-1074 and occupies at most
// 2,098 bits in those units. The axis length is at most u64::MAX, so
// 34 limbs cover the sum even when every value has the same sign.
const MEAN_SUM_LIMBS: usize = 34;
type MeanSum = [u64; MEAN_SUM_LIMBS];

fn add_mean_limb(sum: &mut MeanSum, mut index: usize, mut value: u64) {
    while value != 0 {
        let (word, carry) = sum[index].overflowing_add(value);
        sum[index] = word;
        value = u64::from(carry);
        index += 1;
    }
}

fn rounded_overflow_mean(values: impl Iterator<Item = f64>, count: u64) -> f64 {
    let mut positive = [0; MEAN_SUM_LIMBS];
    let mut negative = [0; MEAN_SUM_LIMBS];
    const FRACTION_MASK: u64 = (1 << 52) - 1;
    for value in values {
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let mantissa = (bits & FRACTION_MASK) | (u64::from(exponent != 0) << 52);
        let shift = exponent.saturating_sub(1);
        let index = shift / 64;
        let offset = shift % 64;
        let sum = if bits >> 63 == 0 {
            &mut positive
        } else {
            &mut negative
        };
        add_mean_limb(sum, index, mantissa << offset);
        if offset != 0 {
            add_mean_limb(sum, index + 1, mantissa >> (64 - offset));
        }
    }

    let negative_sum = negative.iter().rev().cmp(positive.iter().rev()).is_gt();
    let (mut magnitude, other) = if negative_sum {
        (negative, positive)
    } else {
        (positive, negative)
    };
    let mut borrow = false;
    for (word, rhs) in magnitude.iter_mut().zip(other) {
        let (diff, rhs_borrow) = word.overflowing_sub(rhs);
        let (diff, carry_borrow) = diff.overflowing_sub(u64::from(borrow));
        *word = diff;
        borrow = rhs_borrow || carry_borrow;
    }
    debug_assert!(!borrow);

    // Divide the exact magnitude by the axis length without rounding.
    let mut remainder = 0_u128;
    let divisor = u128::from(count);
    for word in magnitude.iter_mut().rev() {
        let digit = (remainder << 64) | u128::from(*word);
        *word = (digit / divisor) as u64;
        remainder = digit % divisor;
    }
    let bit_count = magnitude
        .iter()
        .rposition(|&word| word != 0)
        .map_or(0, |i| i * 64 + (64 - magnitude[i].leading_zeros() as usize));
    let shift = bit_count.saturating_sub(53);
    let index = shift / 64;
    let offset = shift % 64;
    let mut significand = magnitude[index] >> offset;
    if offset != 0 {
        significand |= magnitude[index + 1] << (64 - offset);
    }
    let round_up = if shift == 0 {
        remainder * 2 > divisor || (remainder * 2 == divisor && significand & 1 != 0)
    } else {
        let guard_index = (shift - 1) / 64;
        let guard_mask = 1_u64 << ((shift - 1) % 64);
        let guard = magnitude[guard_index] & guard_mask != 0;
        let sticky = remainder != 0
            || magnitude[guard_index] & (guard_mask - 1) != 0
            || magnitude[..guard_index].iter().any(|&word| word != 0);
        guard && (sticky || significand & 1 != 0)
    };
    // Carry out of the significand naturally increments the encoded exponent.
    let encoded = ((shift as u64) << 52) + significand + u64::from(round_up);
    f64::from_bits(encoded | (u64::from(negative_sum) << 63))
}

fn stable_mean(
    cells: &[FiniteFloat],
    plan: AxisPlan,
    group: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<f64, Diagnostic> {
    let values = || (0..plan.extent).map(|axis| cells[plan.input_index(group, axis)].get());
    if let Ok(sum) = compensated(values().map(Ok), span) {
        return Ok(sum / plan.extent as f64);
    }

    // Charge for two bounded limb carries per element and the bounded
    // comparison, subtraction, division and rounding passes per group.
    charge_work(budget, plan.extent, (2 * MEAN_SUM_LIMBS + 4) as u64)?;
    charge_work(budget, MEAN_SUM_LIMBS, 6)?;
    Ok(rounded_overflow_mean(values(), plan.extent as u64))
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
    charge_work(
        budget,
        original_shape.iter().product(),
        (3 + plan.rank) as u64,
    )?;
    let span = Span::default();
    let count = original_shape.iter().product();
    let mut output = buffer(count, budget, span)?;
    let denominator = plan.extent as f64;
    for flat in 0..count {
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
    let mut rms = buffer(plan.groups, budget, span)?;
    for group in 0..plan.groups {
        let (scale, normalized_norm) = stable_l2_group(input.cells(), plan, group, span)?;
        let value = if scale == 0.0 {
            0.0
        } else {
            let normalized_rms = normalized_norm / (plan.extent as f64).sqrt();
            scale * normalized_rms
        };
        rms.push(finite_number(value, span)?);
    }
    let denominator = plan.extent as f64;
    let mut output = buffer(input.len(), budget, span)?;
    for flat in 0..input.len() {
        let reduced = plan.reduced_offset_from_input(flat);
        let root = rms[reduced].get();
        let value = if root == 0.0 {
            0.0
        } else {
            let normalized = input.cells()[flat].get() / root;
            upstream.cells()[reduced].get() * (normalized / denominator)
        };
        output.push(finite_number(value, span)?);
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
        let center = match dot_group(softmax.cells(), upstream.cells(), plan, group, span) {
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
            let probability = softmax.cells()[index].get();
            let gradient = upstream.cells()[index].get();
            let difference = gradient - center;
            let value = if difference.is_finite() {
                probability * difference
            } else {
                probability * gradient - probability * center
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
                let scale = indices()
                    .map(|i| upstream.cells()[i].get().abs())
                    .fold(0.0, f64::max);
                let normalized = compensated(
                    indices().map(|i| Ok(upstream.cells()[i].get() / scale)),
                    span,
                )?;
                (normalized, Some(scale))
            }
        };
        for index in indices() {
            let probability = log_softmax.cells()[index].get().exp();
            let gradient = upstream.cells()[index].get();
            let value = match scale {
                Some(scale) => probability.mul_add(-sum, gradient / scale) * scale,
                None => gradient - probability * sum,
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
    if width == plan.extent {
        return Ok(input.clone());
    }
    if output_count == 0 {
        return finish(Vec::new(), target);
    }
    if plan.outer == 1 {
        // A single row-major outer group needs only a contiguous window.
        // The checked shape and bounds above cap the offset and length,
        // and window composes with any existing input storage offset.
        let cells = input
            .as_vector()
            .window(start * plan.inner, output_count)
            .ok_or_else(|| shape_error("tensor slice window exceeds the input cells"))?;
        return NumericTensor::from_vector(cells, target)
            .ok_or_else(|| shape_error("tensor slice window does not match the result shape"));
    }
    let mut output = buffer(output_count, budget, span)?;
    for outer in 0..plan.outer {
        for selected in start..end {
            let base = (outer * plan.extent + selected) * plan.inner;
            output.extend_from_slice(&input.cells()[base..base + plan.inner]);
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
    let count = checked_shape(original_shape)?;
    let span = Span::default();
    charge_work(budget, count, (3 + plan.rank) as u64)?;
    let mut output = buffer(count, budget, span)?;
    output.resize(count, finite_number(0.0, span)?);
    let width = end - start;
    for outer in 0..plan.outer {
        for selected in 0..width {
            let destination = (outer * plan.extent + start + selected) * plan.inner;
            let source = (outer * width + selected) * plan.inner;
            output[destination..destination + plan.inner]
                .copy_from_slice(&upstream.cells()[source..source + plan.inner]);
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
    if input.is_empty() || axes.iter().copied().eq(0..input.rank()) {
        return Ok(input
            .permute(axes)
            .expect("validated tensor identity/empty permutation"));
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
    let span = Span::default();
    charge_work(budget, input.len(), (5 + plan.rank) as u64)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let mut sum = 0.0_f64;
        let mut correction = 0.0_f64;
        for axis_index in 0..plan.extent {
            let index = plan.input_index(group, axis_index);
            let value = input.cells()[index].get();
            let next = finite_number(sum + value, span)?.get();
            let delta = if sum.abs() >= value.abs() {
                (sum - next) + value
            } else {
                (value - next) + sum
            };
            correction = finite_number(correction + delta, span)?.get();
            sum = next;
            output[index] = finite_number(sum + correction, span)?;
        }
    }
    finish(output, input.shape())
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
    let span = Span::default();
    charge_work(budget, upstream.len(), (5 + plan.rank) as u64)?;
    let mut output = buffer(upstream.len(), budget, span)?;
    output.resize(upstream.len(), finite_number(0.0, span)?);
    for group in 0..plan.groups {
        let mut sum = 0.0_f64;
        let mut correction = 0.0_f64;
        for axis_index in (0..plan.extent).rev() {
            let index = plan.input_index(group, axis_index);
            let value = upstream.cells()[index].get();
            let next = finite_number(sum + value, span)?.get();
            let delta = if sum.abs() >= value.abs() {
                (sum - next) + value
            } else {
                (value - next) + sum
            };
            correction = finite_number(correction + delta, span)?.get();
            sum = next;
            output[index] = finite_number(sum + correction, span)?;
        }
    }
    finish(output, original_shape)
}
