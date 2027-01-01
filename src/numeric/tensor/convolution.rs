//! Bounded batched one-dimensional convolution and reverse-mode gradients.
//!
//! Input tensors use their final axis as the signal dimension; every leading
//! axis is an independent batch coordinate. The kernel is rank one and shared
//! by all batches. Padding is explicit zero padding. No expanded padded tensor,
//! im2col matrix, or transposed gradient buffer is materialized.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated},
    value::{finite_number, FiniteFloat, NumericTensor, MAX_TENSOR_RANK},
};

use super::{checked_shape, finish, linear::exact_products, shape_error, TensorLimits};

fn contraction(
    pairs: impl Iterator<Item = (f64, f64)> + Clone,
    replay_bound: usize,
    span: Span,
    budget: &mut Budget,
) -> Result<FiniteFloat, Diagnostic> {
    let ordinary = pairs
        .clone()
        .map(|(left, right)| finite_number(left * right, span).map(FiniteFloat::get));
    let value = match compensated(ordinary, span) {
        Ok(sum) => sum,
        Err(_) => exact_products::bounded_dot_terms(pairs, replay_bound, budget)?,
    };
    finite_number(value, span)
}

// Find the indices of an increasing affine sequence inside an inclusive
// window. Sequence extents have already been checked when creating the plan.
fn intersect_steps(
    origin: usize,
    step: usize,
    count: usize,
    first: usize,
    last: usize,
) -> std::ops::Range<usize> {
    if count == 0 || origin > last {
        return 0..0;
    }
    let final_position = origin + (count - 1) * step;
    if final_position < first {
        return 0..0;
    }
    // Most interior windows need neither division.
    let start = if origin >= first {
        0
    } else {
        (first - origin).div_ceil(step)
    };
    let end = if final_position <= last {
        count
    } else {
        (last - origin) / step + 1
    };
    start..end
}

fn intersect_signal(
    origin: usize,
    step: usize,
    count: usize,
    padding: usize,
    length: usize,
) -> std::ops::Range<usize> {
    if length == 0 {
        0..0
    } else {
        intersect_steps(origin, step, count, padding, padding + length - 1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Conv1dPlan {
    input_shape: [usize; MAX_TENSOR_RANK],
    rank: usize,
    batches: usize,
    input_len: usize,
    kernel_len: usize,
    stride: usize,
    dilation: usize,
    pad_left: usize,
    output_len: usize,
}

impl Conv1dPlan {
    fn new(
        input_shape: &[usize],
        kernel_shape: &[usize],
        stride: usize,
        dilation: usize,
        pad_left: usize,
        pad_right: usize,
    ) -> Result<Self, Diagnostic> {
        checked_shape(input_shape)?;
        checked_shape(kernel_shape)?;
        if input_shape.is_empty() {
            return Err(shape_error(
                "tensor conv1d requires input rank at least one",
            ));
        }
        if kernel_shape.len() != 1 {
            return Err(shape_error("tensor conv1d requires a rank-one kernel"));
        }
        let kernel_len = kernel_shape[0];
        if kernel_len == 0 {
            return Err(shape_error("tensor conv1d requires a nonempty kernel"));
        }
        if stride == 0 {
            return Err(shape_error("tensor conv1d stride must be positive"));
        }
        if dilation == 0 {
            return Err(shape_error("tensor conv1d dilation must be positive"));
        }
        let effective_kernel = kernel_len
            .checked_sub(1)
            .and_then(|n| n.checked_mul(dilation))
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| shape_error("tensor conv1d effective kernel size overflow"))?;
        let input_len = input_shape[input_shape.len() - 1];
        let padded = input_len
            .checked_add(pad_left)
            .and_then(|n| n.checked_add(pad_right))
            .ok_or_else(|| shape_error("tensor conv1d padded length overflow"))?;
        let output_len = if padded < effective_kernel {
            0
        } else {
            (padded - effective_kernel) / stride + 1
        };
        let batches = if input_shape[..input_shape.len() - 1].contains(&0) {
            0
        } else {
            input_shape[..input_shape.len() - 1]
                .iter()
                .try_fold(1usize, |count, &axis| count.checked_mul(axis))
                .ok_or_else(|| shape_error("tensor conv1d batch count overflow"))?
        };
        let mut stored = [0; MAX_TENSOR_RANK];
        stored[..input_shape.len()].copy_from_slice(input_shape);
        let plan = Self {
            input_shape: stored,
            rank: input_shape.len(),
            batches,
            input_len,
            kernel_len,
            stride,
            dilation,
            pad_left,
            output_len,
        };
        let mut shape = [0; MAX_TENSOR_RANK];
        plan.output_shape(&mut shape)?;
        Ok(plan)
    }

    fn input_shape(&self) -> &[usize] {
        &self.input_shape[..self.rank]
    }

    fn output_shape(&self, output: &mut [usize; MAX_TENSOR_RANK]) -> Result<usize, Diagnostic> {
        output[..self.rank].copy_from_slice(self.input_shape());
        output[self.rank - 1] = self.output_len;
        checked_shape(&output[..self.rank])?;
        Ok(self.rank)
    }

    fn output_count(&self) -> usize {
        self.batches * self.output_len
    }

    fn padded_position(&self, output: usize, kernel: usize) -> Option<usize> {
        output
            .checked_mul(self.stride)?
            .checked_add(kernel.checked_mul(self.dilation)?)
    }

    fn source_position(&self, output: usize, kernel: usize) -> Option<usize> {
        let padded = self.padded_position(output, kernel)?;
        let source = padded.checked_sub(self.pad_left)?;
        (source < self.input_len).then_some(source)
    }

    fn valid_taps(&self, output_base: usize) -> std::ops::Range<usize> {
        intersect_signal(
            output_base,
            self.dilation,
            self.kernel_len,
            self.pad_left,
            self.input_len,
        )
    }

    fn valid_windows(&self, kernel_offset: usize) -> std::ops::Range<usize> {
        intersect_signal(
            kernel_offset,
            self.stride,
            self.output_len,
            self.pad_left,
            self.input_len,
        )
    }

    fn output_for_input_kernel(&self, input: usize, kernel: usize) -> Option<usize> {
        let padded_input = input.checked_add(self.pad_left)?;
        let kernel_offset = kernel.checked_mul(self.dilation)?;
        let numerator = padded_input.checked_sub(kernel_offset)?;
        if numerator % self.stride != 0 {
            return None;
        }
        let output = numerator / self.stride;
        (output < self.output_len).then_some(output)
    }
}

fn work_overflow() -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::ExecutionLimit,
        Span::default(),
        "tensor conv1d work estimate overflow",
    )
}

fn charge_product(
    budget: &mut Budget,
    factors: &[usize],
    multiplier: u64,
) -> Result<(), Diagnostic> {
    let cells = factors
        .iter()
        .try_fold(1u64, |value, &factor| value.checked_mul(factor as u64))
        .ok_or_else(work_overflow)?;
    let work = cells.checked_mul(multiplier).ok_or_else(work_overflow)?;
    budget.charge(work, Span::default())
}

// Average pools divide by the full window, including implicit padding.
// Preserve the ordered compensated sum for ordinary windows and subnormals;
// only retry when the undivided sum of a finite window overflows.
fn pool_mean(
    terms: impl Iterator<Item = f64> + Clone,
    extent: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<FiniteFloat, Diagnostic> {
    let denominator = extent as f64;
    if let Ok(sum) = compensated(terms.clone().map(Ok), span) {
        return finite_number(sum / denominator, span);
    }

    // Divide before summing to keep small cancellation residuals whenever
    // possible. Meter the repeat scan before starting it.
    charge_product(budget, &[extent], 2)?;
    let small_threshold = f64::MIN_POSITIVE * denominator;
    let mut scale = 0.0_f64;
    let mut has_small = false;
    let average = compensated(
        terms.clone().filter_map(|value| {
            let magnitude = value.abs();
            scale = scale.max(magnitude);
            if magnitude == 0.0 {
                return None;
            }
            if magnitude < small_threshold {
                has_small = true;
                return None;
            }
            Some(Ok(value / denominator))
        }),
        span,
    );
    if let Ok(mut average) = average {
        if has_small {
            // Terms whose individual quotients would be subnormal must
            // accumulate before division. These bounded magnitudes cannot
            // overflow a sum within any supported pooling window.
            charge_product(budget, &[extent], 2)?;
            let small_sum = compensated(
                terms
                    .clone()
                    .filter(|value| value.abs() < small_threshold)
                    .map(Ok),
                span,
            )?;
            average += small_sum / denominator;
        }
        return finite_number(average.clamp(-scale, scale), span);
    }

    // Division rounding can still overflow a same-sign sum. Normalize by
    // the maximum magnitude and bound the resulting mean before rescaling.
    charge_product(budget, &[extent], 3)?;
    let scale = terms.clone().map(f64::abs).fold(0.0_f64, f64::max);
    let normalized = compensated(terms.map(|value| Ok(value / scale)), span)?;
    finite_number((normalized / denominator).clamp(-1.0, 1.0) * scale, span)
}

pub(crate) fn conv1d_shape(
    input_shape: &[usize],
    kernel_shape: &[usize],
    stride: usize,
    dilation: usize,
    pad_left: usize,
    pad_right: usize,
    output: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    Conv1dPlan::new(
        input_shape,
        kernel_shape,
        stride,
        dilation,
        pad_left,
        pad_right,
    )?
    .output_shape(output)
}

/// Cross-correlation-style 1-D convolution over the final input axis.
///
/// The kernel is not reversed. This convention matches common neural-network
/// convolution APIs and makes the reverse pass straightforward and explicit.
pub fn conv1d(
    input: &NumericTensor,
    kernel: &NumericTensor,
    stride: usize,
    dilation: usize,
    pad_left: usize,
    pad_right: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    conv1d_with_budget(
        input,
        kernel,
        stride,
        dilation,
        pad_left,
        pad_right,
        &mut limits.budget(),
    )
}

pub(crate) fn conv1d_with_budget(
    input: &NumericTensor,
    kernel: &NumericTensor,
    stride: usize,
    dilation: usize,
    pad_left: usize,
    pad_right: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = Conv1dPlan::new(
        input.shape(),
        kernel.shape(),
        stride,
        dilation,
        pad_left,
        pad_right,
    )?;
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut shape)?;
    let span = Span::default();
    charge_product(
        budget,
        &[plan.output_count(), plan.kernel_len],
        6 + plan.rank as u64,
    )?;
    let mut output = buffer(plan.output_count(), budget, span)?;
    for batch in 0..plan.batches {
        let input_base = batch * plan.input_len;
        for out in 0..plan.output_len {
            let output_base = out * plan.stride;
            let taps = plan.valid_taps(output_base);
            let length = taps.len();
            let pairs = taps.map(|k| {
                let source = (output_base + k * plan.dilation) - plan.pad_left;
                (
                    input.cells()[input_base + source].get(),
                    kernel.cells()[k].get(),
                )
            });
            output.push(contraction(pairs, length, span, budget)?);
        }
    }
    finish(output, &shape[..rank])
}

/// Reverse-mode derivatives for `conv1d`.
///
/// Returns gradients matching the exact input and kernel shapes. Each gradient
/// cell is accumulated directly from its contributing windows with compensated
/// summation; no padded input or expanded patch matrix is built.
// Explicit geometry and budget match the corresponding 2-D kernel API.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_backward(
    input: &NumericTensor,
    kernel: &NumericTensor,
    stride: usize,
    dilation: usize,
    pad_left: usize,
    pad_right: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    conv1d_backward_with_budget(
        input,
        kernel,
        stride,
        dilation,
        pad_left,
        pad_right,
        upstream,
        &mut limits.budget(),
    )
}

// Explicit geometry and budget match the corresponding 2-D kernel API.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d_backward_with_budget(
    input: &NumericTensor,
    kernel: &NumericTensor,
    stride: usize,
    dilation: usize,
    pad_left: usize,
    pad_right: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let plan = Conv1dPlan::new(
        input.shape(),
        kernel.shape(),
        stride,
        dilation,
        pad_left,
        pad_right,
    )?;
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut shape)?;
    if upstream.shape() != &shape[..rank] {
        return Err(shape_error(
            "tensor conv1d backward requires the exact forward output shape",
        ));
    }
    let span = Span::default();
    // Input gradients enumerate only kernel taps that could map to each input
    // cell. Kernel gradients enumerate the same valid windows as the forward
    // pass. Both work charges precede either output allocation.
    charge_product(
        budget,
        &[input.len(), plan.kernel_len],
        5 + plan.rank as u64,
    )?;
    charge_product(
        budget,
        &[plan.output_count(), plan.kernel_len],
        6 + plan.rank as u64,
    )?;
    let mut input_gradient = buffer(input.len(), budget, span)?;
    let mut kernel_gradient = buffer(kernel.len(), budget, span)?;

    for batch in 0..plan.batches {
        let input_base = batch * plan.input_len;
        let output_base = batch * plan.output_len;
        for input_index in 0..plan.input_len {
            let pairs = (0..plan.kernel_len).filter_map(|k| {
                let output = plan.output_for_input_kernel(input_index, k)?;
                Some((
                    upstream.cells()[output_base + output].get(),
                    kernel.cells()[k].get(),
                ))
            });
            input_gradient.push(contraction(pairs, plan.kernel_len, span, budget)?);
        }
        debug_assert_eq!(input_gradient.len(), input_base + plan.input_len);
    }

    for k in 0..plan.kernel_len {
        let kernel_offset = k * plan.dilation;
        let windows = plan.valid_windows(kernel_offset);
        let pairs = (0..plan.batches).flat_map(|batch| {
            let input_base = batch * plan.input_len;
            let output_base = batch * plan.output_len;
            windows.clone().map(move |out| {
                let source = (kernel_offset + out * plan.stride) - plan.pad_left;
                (
                    upstream.cells()[output_base + out].get(),
                    input.cells()[input_base + source].get(),
                )
            })
        });
        kernel_gradient.push(contraction(
            pairs,
            plan.batches * windows.len(),
            span,
            budget,
        )?);
    }

    Ok((
        finish(input_gradient, plan.input_shape())?,
        finish(kernel_gradient, kernel.shape())?,
    ))
}

/// Transposed convolution with an explicitly requested final output length.
///
/// This is the linear adjoint of `conv1d` with respect to its input when the
/// supplied `input` is interpreted as an upstream cotangent. It is useful for
/// decoder-style models and for checking convolution adjoint identities.
// Explicit geometry and budget match the corresponding 2-D kernel API.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d(
    input: &NumericTensor,
    kernel: &NumericTensor,
    output_len: usize,
    stride: usize,
    dilation: usize,
    pad_left: usize,
    pad_right: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    conv_transpose1d_with_budget(
        input,
        kernel,
        output_len,
        stride,
        dilation,
        pad_left,
        pad_right,
        &mut limits.budget(),
    )
}

// Explicit geometry and budget match the corresponding 2-D kernel API.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_transpose1d_with_budget(
    input: &NumericTensor,
    kernel: &NumericTensor,
    output_len: usize,
    stride: usize,
    dilation: usize,
    pad_left: usize,
    pad_right: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    if input.rank() == 0 {
        return Err(shape_error(
            "tensor transposed conv1d requires input rank at least one",
        ));
    }
    let mut original_shape = [0; MAX_TENSOR_RANK];
    original_shape[..input.rank()].copy_from_slice(input.shape());
    original_shape[input.rank() - 1] = output_len;
    checked_shape(&original_shape[..input.rank()])?;
    let plan = Conv1dPlan::new(
        &original_shape[..input.rank()],
        kernel.shape(),
        stride,
        dilation,
        pad_left,
        pad_right,
    )?;
    if plan.output_len != input.shape()[input.rank() - 1]
        || input.shape()[..input.rank() - 1] != original_shape[..input.rank() - 1]
    {
        return Err(shape_error(
            "tensor transposed conv1d output length is inconsistent with the forward geometry",
        ));
    }
    let span = Span::default();
    let count = checked_shape(&original_shape[..input.rank()])?;
    charge_product(budget, &[count, plan.kernel_len], 5 + plan.rank as u64)?;
    let mut output = buffer(count, budget, span)?;
    for batch in 0..plan.batches {
        let upstream_base = batch * plan.output_len;
        for destination in 0..output_len {
            let pairs = (0..plan.kernel_len).filter_map(|k| {
                let upstream = plan.output_for_input_kernel(destination, k)?;
                Some((
                    input.cells()[upstream_base + upstream].get(),
                    kernel.cells()[k].get(),
                ))
            });
            output.push(contraction(pairs, plan.kernel_len, span, budget)?);
        }
    }
    finish(output, &original_shape[..input.rank()])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Conv2dPlan {
    input_shape: [usize; MAX_TENSOR_RANK],
    rank: usize,
    batches: usize,
    input_height: usize,
    input_width: usize,
    kernel_height: usize,
    kernel_width: usize,
    stride_y: usize,
    stride_x: usize,
    dilation_y: usize,
    dilation_x: usize,
    pad_top: usize,
    pad_left: usize,
    output_height: usize,
    output_width: usize,
}

impl Conv2dPlan {
    #[allow(clippy::too_many_arguments)]
    fn new(
        input_shape: &[usize],
        kernel_shape: &[usize],
        stride_y: usize,
        stride_x: usize,
        dilation_y: usize,
        dilation_x: usize,
        pad_top: usize,
        pad_bottom: usize,
        pad_left: usize,
        pad_right: usize,
    ) -> Result<Self, Diagnostic> {
        checked_shape(input_shape)?;
        checked_shape(kernel_shape)?;
        if input_shape.len() < 2 {
            return Err(shape_error(
                "tensor conv2d requires input rank at least two",
            ));
        }
        if kernel_shape.len() != 2 {
            return Err(shape_error("tensor conv2d requires a rank-two kernel"));
        }
        if kernel_shape[0] == 0 || kernel_shape[1] == 0 {
            return Err(shape_error("tensor conv2d requires nonempty kernel axes"));
        }
        if stride_y == 0 || stride_x == 0 {
            return Err(shape_error("tensor conv2d strides must be positive"));
        }
        if dilation_y == 0 || dilation_x == 0 {
            return Err(shape_error("tensor conv2d dilations must be positive"));
        }
        let effective_height = kernel_shape[0]
            .checked_sub(1)
            .and_then(|n| n.checked_mul(dilation_y))
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| shape_error("tensor conv2d effective kernel height overflow"))?;
        let effective_width = kernel_shape[1]
            .checked_sub(1)
            .and_then(|n| n.checked_mul(dilation_x))
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| shape_error("tensor conv2d effective kernel width overflow"))?;
        let input_height = input_shape[input_shape.len() - 2];
        let input_width = input_shape[input_shape.len() - 1];
        let padded_height = input_height
            .checked_add(pad_top)
            .and_then(|n| n.checked_add(pad_bottom))
            .ok_or_else(|| shape_error("tensor conv2d padded height overflow"))?;
        let padded_width = input_width
            .checked_add(pad_left)
            .and_then(|n| n.checked_add(pad_right))
            .ok_or_else(|| shape_error("tensor conv2d padded width overflow"))?;
        let output_height = if padded_height < effective_height {
            0
        } else {
            (padded_height - effective_height) / stride_y + 1
        };
        let output_width = if padded_width < effective_width {
            0
        } else {
            (padded_width - effective_width) / stride_x + 1
        };
        let prefix = &input_shape[..input_shape.len() - 2];
        let batches = if prefix.contains(&0) {
            0
        } else {
            prefix
                .iter()
                .try_fold(1usize, |count, &axis| count.checked_mul(axis))
                .ok_or_else(|| shape_error("tensor conv2d batch count overflow"))?
        };
        let mut stored = [0; MAX_TENSOR_RANK];
        stored[..input_shape.len()].copy_from_slice(input_shape);
        let plan = Self {
            input_shape: stored,
            rank: input_shape.len(),
            batches,
            input_height,
            input_width,
            kernel_height: kernel_shape[0],
            kernel_width: kernel_shape[1],
            stride_y,
            stride_x,
            dilation_y,
            dilation_x,
            pad_top,
            pad_left,
            output_height,
            output_width,
        };
        let mut shape = [0; MAX_TENSOR_RANK];
        plan.output_shape(&mut shape)?;
        Ok(plan)
    }

    fn input_shape(&self) -> &[usize] {
        &self.input_shape[..self.rank]
    }

    fn output_shape(&self, output: &mut [usize; MAX_TENSOR_RANK]) -> Result<usize, Diagnostic> {
        output[..self.rank].copy_from_slice(self.input_shape());
        output[self.rank - 2] = self.output_height;
        output[self.rank - 1] = self.output_width;
        checked_shape(&output[..self.rank])?;
        Ok(self.rank)
    }

    fn input_plane(&self) -> usize {
        self.input_height * self.input_width
    }

    fn output_plane(&self) -> usize {
        self.output_height * self.output_width
    }

    fn output_count(&self) -> usize {
        self.batches * self.output_plane()
    }

    fn source_y(&self, output_y: usize, kernel_y: usize) -> Option<usize> {
        let padded = output_y
            .checked_mul(self.stride_y)?
            .checked_add(kernel_y.checked_mul(self.dilation_y)?)?;
        let source = padded.checked_sub(self.pad_top)?;
        (source < self.input_height).then_some(source)
    }

    fn source_x(&self, output_x: usize, kernel_x: usize) -> Option<usize> {
        let padded = output_x
            .checked_mul(self.stride_x)?
            .checked_add(kernel_x.checked_mul(self.dilation_x)?)?;
        let source = padded.checked_sub(self.pad_left)?;
        (source < self.input_width).then_some(source)
    }

    fn output_y_for_input_kernel(&self, input_y: usize, kernel_y: usize) -> Option<usize> {
        let padded = input_y.checked_add(self.pad_top)?;
        let offset = kernel_y.checked_mul(self.dilation_y)?;
        let numerator = padded.checked_sub(offset)?;
        if numerator % self.stride_y != 0 {
            return None;
        }
        let output = numerator / self.stride_y;
        (output < self.output_height).then_some(output)
    }

    fn output_x_for_input_kernel(&self, input_x: usize, kernel_x: usize) -> Option<usize> {
        let padded = input_x.checked_add(self.pad_left)?;
        let offset = kernel_x.checked_mul(self.dilation_x)?;
        let numerator = padded.checked_sub(offset)?;
        if numerator % self.stride_x != 0 {
            return None;
        }
        let output = numerator / self.stride_x;
        (output < self.output_width).then_some(output)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_shape(
    input_shape: &[usize],
    kernel_shape: &[usize],
    stride_y: usize,
    stride_x: usize,
    dilation_y: usize,
    dilation_x: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    output: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    Conv2dPlan::new(
        input_shape,
        kernel_shape,
        stride_y,
        stride_x,
        dilation_y,
        dilation_x,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
    )?
    .output_shape(output)
}

/// Shared-kernel 2-D cross correlation over the final two input axes.
#[allow(clippy::too_many_arguments)]
pub fn conv2d(
    input: &NumericTensor,
    kernel: &NumericTensor,
    stride_y: usize,
    stride_x: usize,
    dilation_y: usize,
    dilation_x: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    conv2d_with_budget(
        input,
        kernel,
        stride_y,
        stride_x,
        dilation_y,
        dilation_x,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        &mut limits.budget(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_with_budget(
    input: &NumericTensor,
    kernel: &NumericTensor,
    stride_y: usize,
    stride_x: usize,
    dilation_y: usize,
    dilation_x: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = Conv2dPlan::new(
        input.shape(),
        kernel.shape(),
        stride_y,
        stride_x,
        dilation_y,
        dilation_x,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
    )?;
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut shape)?;
    let span = Span::default();
    charge_product(
        budget,
        &[plan.output_count(), plan.kernel_height, plan.kernel_width],
        7 + plan.rank as u64,
    )?;
    let mut output = buffer(plan.output_count(), budget, span)?;
    for batch in 0..plan.batches {
        let input_base = batch * plan.input_plane();
        for output_y in 0..plan.output_height {
            let ybase = output_y * plan.stride_y;
            let rows = intersect_signal(
                ybase,
                plan.dilation_y,
                plan.kernel_height,
                plan.pad_top,
                plan.input_height,
            );
            for output_x in 0..plan.output_width {
                let xbase = output_x * plan.stride_x;
                let cols = intersect_signal(
                    xbase,
                    plan.dilation_x,
                    plan.kernel_width,
                    plan.pad_left,
                    plan.input_width,
                );
                let pairs = rows.clone().flat_map(|kernel_y| {
                    let source_y = ybase + kernel_y * plan.dilation_y - plan.pad_top;
                    let input_row = input_base + source_y * plan.input_width;
                    cols.clone().map(move |kernel_x| {
                        let source_x = xbase + kernel_x * plan.dilation_x - plan.pad_left;
                        let input_index = input_row + source_x;
                        let kernel_index = kernel_y * plan.kernel_width + kernel_x;
                        (
                            input.cells()[input_index].get(),
                            kernel.cells()[kernel_index].get(),
                        )
                    })
                });
                output.push(contraction(pairs, rows.len() * cols.len(), span, budget)?);
            }
        }
    }
    finish(output, &shape[..rank])
}

/// Reverse-mode input and shared-kernel gradients for `conv2d`.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_backward(
    input: &NumericTensor,
    kernel: &NumericTensor,
    stride_y: usize,
    stride_x: usize,
    dilation_y: usize,
    dilation_x: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    conv2d_backward_with_budget(
        input,
        kernel,
        stride_y,
        stride_x,
        dilation_y,
        dilation_x,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        upstream,
        &mut limits.budget(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d_backward_with_budget(
    input: &NumericTensor,
    kernel: &NumericTensor,
    stride_y: usize,
    stride_x: usize,
    dilation_y: usize,
    dilation_x: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let plan = Conv2dPlan::new(
        input.shape(),
        kernel.shape(),
        stride_y,
        stride_x,
        dilation_y,
        dilation_x,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
    )?;
    let mut output_shape = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut output_shape)?;
    if upstream.shape() != &output_shape[..rank] {
        return Err(shape_error(
            "tensor conv2d backward requires the exact forward output shape",
        ));
    }
    let span = Span::default();
    charge_product(
        budget,
        &[input.len(), plan.kernel_height, plan.kernel_width],
        6 + plan.rank as u64,
    )?;
    charge_product(
        budget,
        &[plan.output_count(), plan.kernel_height, plan.kernel_width],
        7 + plan.rank as u64,
    )?;
    let mut input_gradient = buffer(input.len(), budget, span)?;
    let mut kernel_gradient = buffer(kernel.len(), budget, span)?;

    for batch in 0..plan.batches {
        let upstream_base = batch * plan.output_plane();
        for input_y in 0..plan.input_height {
            for input_x in 0..plan.input_width {
                let pairs = (0..plan.kernel_height).flat_map(|kernel_y| {
                    (0..plan.kernel_width).filter_map(move |kernel_x| {
                        let output_y = plan.output_y_for_input_kernel(input_y, kernel_y)?;
                        let output_x = plan.output_x_for_input_kernel(input_x, kernel_x)?;
                        let upstream_index =
                            upstream_base + output_y * plan.output_width + output_x;
                        let kernel_index = kernel_y * plan.kernel_width + kernel_x;
                        Some((
                            upstream.cells()[upstream_index].get(),
                            kernel.cells()[kernel_index].get(),
                        ))
                    })
                });
                input_gradient.push(contraction(pairs, kernel.len(), span, budget)?);
            }
        }
    }

    for kernel_y in 0..plan.kernel_height {
        let yoffset = kernel_y * plan.dilation_y;
        let rows = intersect_signal(
            yoffset,
            plan.stride_y,
            plan.output_height,
            plan.pad_top,
            plan.input_height,
        );
        for kernel_x in 0..plan.kernel_width {
            let xoffset = kernel_x * plan.dilation_x;
            let cols = intersect_signal(
                xoffset,
                plan.stride_x,
                plan.output_width,
                plan.pad_left,
                plan.input_width,
            );
            let pairs = (0..plan.batches).flat_map(|batch| {
                let input_base = batch * plan.input_plane();
                let upstream_base = batch * plan.output_plane();
                let cols = cols.clone();
                rows.clone().flat_map(move |output_y| {
                    let source_y = yoffset + output_y * plan.stride_y - plan.pad_top;
                    let input_row = input_base + source_y * plan.input_width;
                    let upstream_row = upstream_base + output_y * plan.output_width;
                    cols.clone().map(move |output_x| {
                        let source_x = xoffset + output_x * plan.stride_x - plan.pad_left;
                        (
                            upstream.cells()[upstream_row + output_x].get(),
                            input.cells()[input_row + source_x].get(),
                        )
                    })
                })
            });
            let contributing_windows = plan.batches * rows.len() * cols.len();
            kernel_gradient.push(contraction(pairs, contributing_windows, span, budget)?);
        }
    }

    Ok((
        finish(input_gradient, plan.input_shape())?,
        finish(kernel_gradient, kernel.shape())?,
    ))
}

/// Average pooling over the final axis. Explicit padding contributes zeros and
/// is included in the fixed window denominator, so the operation is linear and
/// has an exact transpose-style backward pass.
pub fn avg_pool1d(
    input: &NumericTensor,
    window: usize,
    stride: usize,
    pad_left: usize,
    pad_right: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    avg_pool1d_with_budget(
        input,
        window,
        stride,
        pad_left,
        pad_right,
        &mut limits.budget(),
    )
}

pub(crate) fn avg_pool1d_with_budget(
    input: &NumericTensor,
    window: usize,
    stride: usize,
    pad_left: usize,
    pad_right: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = Conv1dPlan::new(input.shape(), &[window], stride, 1, pad_left, pad_right)?;
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut shape)?;
    let span = Span::default();
    charge_product(
        budget,
        &[plan.output_count(), plan.kernel_len],
        4 + plan.rank as u64,
    )?;
    let mut output = buffer(plan.output_count(), budget, span)?;
    for batch in 0..plan.batches {
        let input_base = batch * plan.input_len;
        for out in 0..plan.output_len {
            let terms = (0..window).filter_map(|k| {
                let source = plan.source_position(out, k)?;
                Some(input.cells()[input_base + source].get())
            });
            output.push(pool_mean(terms, window, budget, span)?);
        }
    }
    finish(output, &shape[..rank])
}

pub fn avg_pool1d_backward(
    original_shape: &[usize],
    window: usize,
    stride: usize,
    pad_left: usize,
    pad_right: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    avg_pool1d_backward_with_budget(
        original_shape,
        window,
        stride,
        pad_left,
        pad_right,
        upstream,
        &mut limits.budget(),
    )
}

pub(crate) fn avg_pool1d_backward_with_budget(
    original_shape: &[usize],
    window: usize,
    stride: usize,
    pad_left: usize,
    pad_right: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = Conv1dPlan::new(original_shape, &[window], stride, 1, pad_left, pad_right)?;
    let mut expected = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut expected)?;
    if upstream.shape() != &expected[..rank] {
        return Err(shape_error(
            "tensor average-pool1d backward requires the exact forward output shape",
        ));
    }
    let span = Span::default();
    let count = checked_shape(original_shape)?;
    charge_product(budget, &[count, window], 4 + plan.rank as u64)?;
    let denominator = window as f64;
    let mut output = buffer(count, budget, span)?;
    for batch in 0..plan.batches {
        let upstream_base = batch * plan.output_len;
        for input_index in 0..plan.input_len {
            let terms = (0..window).filter_map(|k| {
                let out = plan.output_for_input_kernel(input_index, k)?;
                Some(Ok(upstream.cells()[upstream_base + out].get() / denominator))
            });
            output.push(finite_number(compensated(terms, span)?, span)?);
        }
    }
    finish(output, original_shape)
}

/// Max pooling over the final axis without implicit padding. Equal maxima use
/// the first element in source order, giving a deterministic subgradient.
pub fn max_pool1d(
    input: &NumericTensor,
    window: usize,
    stride: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    max_pool1d_with_budget(input, window, stride, &mut limits.budget())
}

pub(crate) fn max_pool1d_with_budget(
    input: &NumericTensor,
    window: usize,
    stride: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = Conv1dPlan::new(input.shape(), &[window], stride, 1, 0, 0)?;
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut shape)?;
    let span = Span::default();
    charge_product(budget, &[plan.output_count(), window], 3 + plan.rank as u64)?;
    let mut output = buffer(plan.output_count(), budget, span)?;
    for batch in 0..plan.batches {
        let input_base = batch * plan.input_len;
        for out in 0..plan.output_len {
            let first = plan
                .source_position(out, 0)
                .expect("valid no-padding max-pool window");
            let mut maximum = input.cells()[input_base + first];
            for k in 1..window {
                let source = plan
                    .source_position(out, k)
                    .expect("valid no-padding max-pool window");
                let candidate = input.cells()[input_base + source];
                if candidate.get() > maximum.get() {
                    maximum = candidate;
                }
            }
            output.push(maximum);
        }
    }
    finish(output, &shape[..rank])
}

pub fn max_pool1d_backward(
    input: &NumericTensor,
    window: usize,
    stride: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    max_pool1d_backward_with_budget(input, window, stride, upstream, &mut limits.budget())
}

pub(crate) fn max_pool1d_backward_with_budget(
    input: &NumericTensor,
    window: usize,
    stride: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = Conv1dPlan::new(input.shape(), &[window], stride, 1, 0, 0)?;
    let mut expected = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut expected)?;
    if upstream.shape() != &expected[..rank] {
        return Err(shape_error(
            "tensor max-pool1d backward requires the exact forward output shape",
        ));
    }
    let span = Span::default();
    charge_product(budget, &[plan.output_count(), window], 6 + plan.rank as u64)?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for batch in 0..plan.batches {
        let input_base = batch * plan.input_len;
        let upstream_base = batch * plan.output_len;
        for out in 0..plan.output_len {
            let mut winner = plan
                .source_position(out, 0)
                .expect("valid no-padding max-pool window");
            for k in 1..window {
                let source = plan
                    .source_position(out, k)
                    .expect("valid no-padding max-pool window");
                if input.cells()[input_base + source].get()
                    > input.cells()[input_base + winner].get()
                {
                    winner = source;
                }
            }
            let destination = input_base + winner;
            output[destination] = finite_number(
                output[destination].get() + upstream.cells()[upstream_base + out].get(),
                span,
            )?;
        }
    }
    finish(output, input.shape())
}

#[allow(clippy::too_many_arguments)]
pub fn avg_pool2d(
    input: &NumericTensor,
    window_height: usize,
    window_width: usize,
    stride_y: usize,
    stride_x: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    avg_pool2d_with_budget(
        input,
        window_height,
        window_width,
        stride_y,
        stride_x,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        &mut limits.budget(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn avg_pool2d_with_budget(
    input: &NumericTensor,
    window_height: usize,
    window_width: usize,
    stride_y: usize,
    stride_x: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = Conv2dPlan::new(
        input.shape(),
        &[window_height, window_width],
        stride_y,
        stride_x,
        1,
        1,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
    )?;
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut shape)?;
    let span = Span::default();
    charge_product(
        budget,
        &[plan.output_count(), window_height, window_width],
        5 + plan.rank as u64,
    )?;
    let window_area = window_height * window_width;
    let mut output = buffer(plan.output_count(), budget, span)?;
    for batch in 0..plan.batches {
        let input_base = batch * plan.input_plane();
        for oy in 0..plan.output_height {
            for ox in 0..plan.output_width {
                let terms = (0..window_height).flat_map(|ky| {
                    (0..window_width).filter_map(move |kx| {
                        let iy = plan.source_y(oy, ky)?;
                        let ix = plan.source_x(ox, kx)?;
                        Some(input.cells()[input_base + iy * plan.input_width + ix].get())
                    })
                });
                output.push(pool_mean(terms, window_area, budget, span)?);
            }
        }
    }
    finish(output, &shape[..rank])
}

#[allow(clippy::too_many_arguments)]
pub fn avg_pool2d_backward(
    original_shape: &[usize],
    window_height: usize,
    window_width: usize,
    stride_y: usize,
    stride_x: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    avg_pool2d_backward_with_budget(
        original_shape,
        window_height,
        window_width,
        stride_y,
        stride_x,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        upstream,
        &mut limits.budget(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn avg_pool2d_backward_with_budget(
    original_shape: &[usize],
    window_height: usize,
    window_width: usize,
    stride_y: usize,
    stride_x: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = Conv2dPlan::new(
        original_shape,
        &[window_height, window_width],
        stride_y,
        stride_x,
        1,
        1,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
    )?;
    let mut expected = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut expected)?;
    if upstream.shape() != &expected[..rank] {
        return Err(shape_error(
            "tensor average-pool2d backward requires the exact forward output shape",
        ));
    }
    let span = Span::default();
    let count = checked_shape(original_shape)?;
    charge_product(
        budget,
        &[count, window_height, window_width],
        5 + plan.rank as u64,
    )?;
    let denominator = (window_height * window_width) as f64;
    let mut output = buffer(count, budget, span)?;
    for batch in 0..plan.batches {
        let upstream_base = batch * plan.output_plane();
        for iy in 0..plan.input_height {
            for ix in 0..plan.input_width {
                let terms = (0..window_height).flat_map(|ky| {
                    (0..window_width).filter_map(move |kx| {
                        let oy = plan.output_y_for_input_kernel(iy, ky)?;
                        let ox = plan.output_x_for_input_kernel(ix, kx)?;
                        Some(Ok(upstream.cells()
                            [upstream_base + oy * plan.output_width + ox]
                            .get()
                            / denominator))
                    })
                });
                output.push(finite_number(compensated(terms, span)?, span)?);
            }
        }
    }
    finish(output, original_shape)
}

pub fn max_pool2d(
    input: &NumericTensor,
    window_height: usize,
    window_width: usize,
    stride_y: usize,
    stride_x: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    max_pool2d_with_budget(
        input,
        window_height,
        window_width,
        stride_y,
        stride_x,
        &mut limits.budget(),
    )
}

pub(crate) fn max_pool2d_with_budget(
    input: &NumericTensor,
    window_height: usize,
    window_width: usize,
    stride_y: usize,
    stride_x: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = Conv2dPlan::new(
        input.shape(),
        &[window_height, window_width],
        stride_y,
        stride_x,
        1,
        1,
        0,
        0,
        0,
        0,
    )?;
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut shape)?;
    let span = Span::default();
    charge_product(
        budget,
        &[plan.output_count(), window_height, window_width],
        4 + plan.rank as u64,
    )?;
    let mut output = buffer(plan.output_count(), budget, span)?;
    for batch in 0..plan.batches {
        let input_base = batch * plan.input_plane();
        for oy in 0..plan.output_height {
            for ox in 0..plan.output_width {
                let first_y = plan
                    .source_y(oy, 0)
                    .expect("valid no-padding max-pool window");
                let first_x = plan
                    .source_x(ox, 0)
                    .expect("valid no-padding max-pool window");
                let mut maximum = input.cells()[input_base + first_y * plan.input_width + first_x];
                for ky in 0..window_height {
                    for kx in 0..window_width {
                        let iy = plan.source_y(oy, ky).expect("valid max-pool row");
                        let ix = plan.source_x(ox, kx).expect("valid max-pool column");
                        let candidate = input.cells()[input_base + iy * plan.input_width + ix];
                        if candidate.get() > maximum.get() {
                            maximum = candidate;
                        }
                    }
                }
                output.push(maximum);
            }
        }
    }
    finish(output, &shape[..rank])
}

#[allow(clippy::too_many_arguments)]
pub fn max_pool2d_backward(
    input: &NumericTensor,
    window_height: usize,
    window_width: usize,
    stride_y: usize,
    stride_x: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    max_pool2d_backward_with_budget(
        input,
        window_height,
        window_width,
        stride_y,
        stride_x,
        upstream,
        &mut limits.budget(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn max_pool2d_backward_with_budget(
    input: &NumericTensor,
    window_height: usize,
    window_width: usize,
    stride_y: usize,
    stride_x: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let plan = Conv2dPlan::new(
        input.shape(),
        &[window_height, window_width],
        stride_y,
        stride_x,
        1,
        1,
        0,
        0,
        0,
        0,
    )?;
    let mut expected = [0; MAX_TENSOR_RANK];
    let rank = plan.output_shape(&mut expected)?;
    if upstream.shape() != &expected[..rank] {
        return Err(shape_error(
            "tensor max-pool2d backward requires the exact forward output shape",
        ));
    }
    let span = Span::default();
    charge_product(
        budget,
        &[plan.output_count(), window_height, window_width],
        7 + plan.rank as u64,
    )?;
    let mut output = buffer(input.len(), budget, span)?;
    output.resize(input.len(), finite_number(0.0, span)?);
    for batch in 0..plan.batches {
        let input_base = batch * plan.input_plane();
        let upstream_base = batch * plan.output_plane();
        for oy in 0..plan.output_height {
            for ox in 0..plan.output_width {
                let mut winner_y = plan.source_y(oy, 0).expect("valid max-pool row");
                let mut winner_x = plan.source_x(ox, 0).expect("valid max-pool column");
                for ky in 0..window_height {
                    for kx in 0..window_width {
                        let iy = plan.source_y(oy, ky).expect("valid max-pool row");
                        let ix = plan.source_x(ox, kx).expect("valid max-pool column");
                        let candidate =
                            input.cells()[input_base + iy * plan.input_width + ix].get();
                        let winner = input.cells()
                            [input_base + winner_y * plan.input_width + winner_x]
                            .get();
                        if candidate > winner {
                            winner_y = iy;
                            winner_x = ix;
                        }
                    }
                }
                let destination = input_base + winner_y * plan.input_width + winner_x;
                let upstream_index = upstream_base + oy * plan.output_width + ox;
                output[destination] = finite_number(
                    output[destination].get() + upstream.cells()[upstream_index].get(),
                    span,
                )?;
            }
        }
    }
    finish(output, input.shape())
}
