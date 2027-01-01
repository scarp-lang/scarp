//! First differences and finite-window means along an explicit axis.
//! Outputs preserve row-major order and never materialize a transposition.

use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain},
    value::{finite_number, NumericTensor, MAX_TENSOR_RANK},
};

use super::{charge, count, finish, shape_error, TensorLimits};

pub(crate) fn difference_shape(
    shape: &[usize],
    axis: usize,
    destination: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    if axis >= shape.len() {
        return Err(shape_error(
            "tensor difference axis is outside the input rank",
        ));
    }
    destination[..shape.len()].copy_from_slice(shape);
    destination[axis] = shape[axis].saturating_sub(1);
    count(&destination[..shape.len()])?;
    Ok(shape.len())
}

/// Adjacent forward differences, next minus current. A length-zero or
/// length-one reduced axis yields an empty axis (not a negative dimension).
pub fn difference_axis(
    input: &NumericTensor,
    axis: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    difference_axis_with_budget(input, axis, &mut limits.budget())
}

pub(crate) fn difference_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let mut destination = [0; MAX_TENSOR_RANK];
    let rank = difference_shape(input.shape(), axis, &mut destination)?;
    let shape = &destination[..rank];
    let output_count = count(shape)?;
    if output_count == 0 {
        return finish(Vec::new(), shape);
    }
    charge(budget, output_count, 3)?;
    let mut values = buffer(output_count, budget, Span::default())?;
    let inner = count(&input.shape()[axis + 1..])?;
    let outer = count(&input.shape()[..axis])?;
    let extent = input.shape()[axis];
    for o in 0..outer {
        for k in 0..extent - 1 {
            for i in 0..inner {
                let index = (o * extent + k) * inner + i;
                let next = input.cells()[index + inner].get();
                let current = input.cells()[index].get();
                values.push(finite_number(next - current, Span::default())?);
            }
        }
    }
    finish(values, shape)
}

/// Adjoint of first differences. Requires the exact forward output shape.
pub fn difference_axis_backward(
    input: &NumericTensor,
    axis: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    difference_axis_backward_with_budget(input, axis, upstream, &mut limits.budget())
}

pub(crate) fn difference_axis_backward_with_budget(
    input: &NumericTensor,
    axis: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let mut destination = [0; MAX_TENSOR_RANK];
    let rank = difference_shape(input.shape(), axis, &mut destination)?;
    if &destination[..rank] != upstream.shape() {
        return Err(shape_error(
            "tensor difference backward requires the exact forward output shape",
        ));
    }
    if input.len() == 0 {
        return finish(Vec::new(), input.shape());
    }
    charge(budget, input.len(), 4)?;
    let mut values = buffer(input.len(), budget, Span::default())?;
    let inner = count(&input.shape()[axis + 1..])?;
    let outer = count(&input.shape()[..axis])?;
    let extent = input.shape()[axis];
    for o in 0..outer {
        for k in 0..extent {
            for i in 0..inner {
                let previous = if k > 0 {
                    upstream.cells()[(o * (extent - 1) + k - 1) * inner + i].get()
                } else {
                    0.0
                };
                let next = if k + 1 < extent {
                    upstream.cells()[(o * (extent - 1) + k) * inner + i].get()
                } else {
                    0.0
                };
                values.push(finite_number(previous - next, Span::default())?);
            }
        }
    }
    finish(values, input.shape())
}

pub(crate) fn moving_mean_shape(
    shape: &[usize],
    axis: usize,
    window: usize,
    destination: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    if axis >= shape.len() {
        return Err(shape_error(
            "tensor moving mean axis is outside the input rank",
        ));
    }
    if window == 0 {
        return Err(domain(
            Span::default(),
            "tensor moving mean window must be positive",
        ));
    }
    destination[..shape.len()].copy_from_slice(shape);
    destination[axis] = if window > shape[axis] {
        0
    } else {
        shape[axis] - window + 1
    };
    count(&destination[..shape.len()])?;
    Ok(shape.len())
}

/// Complete sliding-window means with stride one and no padding. A window
/// longer than its axis yields an empty output. Use compensated summation on
/// normalized terms, so a representable mean does not need a representable
/// unscaled sum.
pub fn moving_mean_axis(
    input: &NumericTensor,
    axis: usize,
    window: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    moving_mean_axis_with_budget(input, axis, window, &mut limits.budget())
}

fn scaled_mean<F: Fn(usize) -> f64>(
    count: usize,
    divisor: usize,
    term: F,
) -> Result<f64, Diagnostic> {
    debug_assert!(count <= divisor && divisor > 0);
    let scale = (0..count).map(|k| term(k).abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(0.0);
    }
    // Try the sum of unscaled terms first, preserving very small
    // cancellation residuals beside much larger, cancelling values.
    if let Ok(sum) = compensated((0..count).map(|k| Ok(term(k))), Span::default()) {
        return Ok(sum / divisor as f64);
    }
    // Dividing before summation avoids overflowing an undivided sum.
    // Accumulate quotients that could be subnormal together before division.
    let threshold = divisor as f64 * f64::MIN_POSITIVE;
    let divided = compensated(
        (0..count).filter_map(|k| {
            let x = term(k);
            (x.abs() >= threshold).then_some(Ok(x / divisor as f64))
        }),
        Span::default(),
    );
    if let Ok(average) = divided {
        let small = compensated(
            (0..count).filter_map(|k| {
                let x = term(k);
                (x.abs() < threshold).then_some(Ok(x))
            }),
            Span::default(),
        )? / divisor as f64;
        let result = average + small;
        if result.is_finite() {
            return Ok(result.clamp(-scale, scale));
        }
    }
    // Otherwise the normalized mean is bounded by one in magnitude.
    let normalized =
        compensated((0..count).map(|k| Ok(term(k) / scale)), Span::default())? / divisor as f64;
    Ok(normalized.clamp(-1.0, 1.0) * scale)
}

pub(crate) fn moving_mean_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    window: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let mut destination = [0; MAX_TENSOR_RANK];
    let rank = moving_mean_shape(input.shape(), axis, window, &mut destination)?;
    let shape = &destination[..rank];
    let output_count = count(shape)?;
    if output_count == 0 {
        return finish(Vec::new(), shape);
    }
    charge(budget, output_count, 18 * window as u64)?;
    let mut values = buffer(output_count, budget, Span::default())?;
    let inner = count(&input.shape()[axis + 1..])?;
    let outer = count(&input.shape()[..axis])?;
    let extent = input.shape()[axis];
    for o in 0..outer {
        for k in 0..shape[axis] {
            for i in 0..inner {
                let start = (o * extent + k) * inner + i;
                let mean = scaled_mean(window, window, |j| input.cells()[start + j * inner].get())?;
                values.push(finite_number(mean, Span::default())?);
            }
        }
    }
    finish(values, shape)
}

/// Adjoint of valid sliding-window means. Every source cell receives the
/// mean of its incident upstream entries (dividing by the full window length).
pub fn moving_mean_axis_backward(
    input: &NumericTensor,
    axis: usize,
    window: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    moving_mean_axis_backward_with_budget(input, axis, window, upstream, &mut limits.budget())
}

pub(crate) fn moving_mean_axis_backward_with_budget(
    input: &NumericTensor,
    axis: usize,
    window: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let mut destination = [0; MAX_TENSOR_RANK];
    let rank = moving_mean_shape(input.shape(), axis, window, &mut destination)?;
    if &destination[..rank] != upstream.shape() {
        return Err(shape_error(
            "tensor moving mean backward requires the exact forward output shape",
        ));
    }
    if input.len() == 0 {
        return finish(Vec::new(), input.shape());
    }
    let output_extent = destination[axis];
    let extent = input.shape()[axis];
    let inner = count(&input.shape()[axis + 1..])?;
    let outer = count(&input.shape()[..axis])?;
    // No large multiplication based on a completely unused window.
    charge(budget, input.len(), 4)?;
    if output_extent > 0 {
        charge(budget, upstream.len(), 18 * window as u64)?;
    }
    let mut values = buffer(input.len(), budget, Span::default())?;
    for o in 0..outer {
        for k in 0..extent {
            let first = k.saturating_sub(window - 1);
            let end = (k + 1).min(output_extent);
            for i in 0..inner {
                let covered = end.saturating_sub(first);
                let mean = scaled_mean(covered, window, |j| {
                    upstream.cells()[(o * output_extent + first + j) * inner + i].get()
                })?;
                values.push(finite_number(mean, Span::default())?);
            }
        }
    }
    finish(values, input.shape())
}
