//! Scale-safe norms and clipping of complete tensors and strided axis slices.
//!
//! Unlike normalizing a tensor and multiplying by the limit, clipping must
//! preserve representable tiny components even when the norm overflows.

use super::{count, finish, shape_error, TensorLimits};
use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain},
    value::{finite_number, NumericTensor},
};

/// The finite vector norms supported by tensor clipping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipNorm {
    L1,
    L2,
    Infinity,
}

#[derive(Debug, Clone, Copy)]
struct Slice {
    start: usize,
    stride: usize,
    len: usize,
}

impl Slice {
    fn indices(self) -> impl Iterator<Item = usize> {
        (0..self.len).map(move |i| self.start + i * self.stride)
    }
}

fn validate_limit(maximum: f64) -> Result<(), Diagnostic> {
    if !maximum.is_finite() || maximum < 0.0 {
        return Err(domain(
            Span::default(),
            "tensor norm clipping requires a finite, nonnegative maximum",
        ));
    }
    Ok(())
}

// Return a factorization of the norm into a largest magnitude and a
// dimensionless factor. Neither factor overflows for an admitted tensor.
fn components(
    input: &NumericTensor,
    slice: Slice,
    norm: ClipNorm,
) -> Result<(f64, f64), Diagnostic> {
    let scale = slice
        .indices()
        .map(|i| input.cells()[i].get().abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok((0.0, 0.0));
    }
    let factor = match norm {
        ClipNorm::Infinity => 1.0,
        ClipNorm::L1 => compensated(
            slice
                .indices()
                .map(|i| Ok(input.cells()[i].get().abs() / scale)),
            Span::default(),
        )?,
        ClipNorm::L2 => compensated(
            slice.indices().map(|i| {
                let scaled = input.cells()[i].get() / scale;
                Ok(scaled * scaled)
            }),
            Span::default(),
        )?
        .sqrt(),
    };
    Ok((scale, factor))
}

// Convert a positive finite f64 into a normal significand and an unrestricted
// binary exponent. This also works for the least positive subnormal.
fn binary_parts(x: f64) -> (f64, i32) {
    debug_assert!(x > 0.0 && x.is_finite());
    let (bits, adjust) = if x < f64::MIN_POSITIVE {
        ((x * 4_503_599_627_370_496.0).to_bits(), 52)
    } else {
        (x.to_bits(), 0)
    };
    (
        f64::from_bits((bits & ((1_u64 << 52) - 1)) | 1.0_f64.to_bits()),
        (bits >> 52) as i32 - 1023 - adjust,
    )
}

fn normal_power(exponent: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&exponent));
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

// Compute x * maximum / (scale * factor) without passing a prematurely
// rounded subnormal ratio through multiplication. The ratio is at most one
// here, so no legitimate finite result can overflow.
fn clipped_cell(x: f64, maximum: f64, scale: f64, factor: f64) -> f64 {
    if x == 0.0 || maximum == 0.0 {
        return 0.0_f64.copysign(x);
    }
    let ratio = (maximum / scale) / factor;
    if ratio.is_normal() {
        return x * ratio.min(1.0);
    }
    let (a, ae) = binary_parts(x.abs());
    let (b, be) = binary_parts(maximum);
    let (c, ce) = binary_parts(scale);
    let (mantissa, adjust) = binary_parts(((a * b) / c) / factor);
    let exponent = ae + be - ce + adjust;
    let magnitude = match exponent {
        ..=-1076 => 0.0,
        -1075..=-1023 => (mantissa * normal_power(exponent + 1022)) * f64::MIN_POSITIVE,
        1024.. => x.abs(),
        _ => mantissa * normal_power(exponent),
    };
    magnitude.min(x.abs()).copysign(x)
}

fn charge(budget: &mut Budget, length: usize, factor: u64) -> Result<(), Diagnostic> {
    let steps = (length as u64).checked_mul(factor).ok_or_else(|| {
        Diagnostic::new(
            DiagnosticKind::ExecutionLimit,
            Span::default(),
            "tensor norm work overflow",
        )
    })?;
    budget.charge(steps, Span::default())
}

/// Reduce all cells to one scalar norm. The empty norm is zero. An
/// unrepresentable final norm is a numeric-domain error.
pub fn norm(
    input: &NumericTensor,
    kind: ClipNorm,
    limits: TensorLimits,
) -> Result<f64, Diagnostic> {
    norm_with_budget(input, kind, &mut limits.budget())
}

pub(crate) fn norm_with_budget(
    input: &NumericTensor,
    kind: ClipNorm,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    charge(budget, input.len(), 6)?;
    let slice = Slice {
        start: 0,
        stride: 1,
        len: input.len(),
    };
    let (scale, factor) = components(input, slice, kind)?;
    Ok(finite_number(scale * factor, Span::default())?.get())
}

/// Clip all cells by a common scale to the supplied norm bound. If the
/// tensor already meets the bound this returns a shared immutable clone.
pub fn clip_norm(
    input: &NumericTensor,
    kind: ClipNorm,
    maximum: f64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    clip_norm_with_budget(input, kind, maximum, &mut limits.budget())
}

pub(crate) fn clip_norm_with_budget(
    input: &NumericTensor,
    kind: ClipNorm,
    maximum: f64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    validate_limit(maximum)?;
    charge(budget, input.len(), 6)?;
    let slice = Slice {
        start: 0,
        stride: 1,
        len: input.len(),
    };
    let (scale, factor) = components(input, slice, kind)?;
    if scale == 0.0 || maximum / scale >= factor {
        return Ok(input.clone());
    }

    charge(budget, input.len(), 8)?;
    let mut values = buffer(input.len(), budget, Span::default())?;
    for cell in input.cells() {
        values.push(finite_number(
            clipped_cell(cell.get(), maximum, scale, factor),
            Span::default(),
        )?);
    }
    finish(values, input.shape())
}

/// Independently clip each axis slice. Shapes are preserved, including
/// tensors containing zero extents. A scalar has no valid axis.
pub fn clip_norm_axis(
    input: &NumericTensor,
    axis: usize,
    kind: ClipNorm,
    maximum: f64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    clip_norm_axis_with_budget(input, axis, kind, maximum, &mut limits.budget())
}

pub(crate) fn clip_norm_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    kind: ClipNorm,
    maximum: f64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    validate_limit(maximum)?;
    if axis >= input.rank() {
        return Err(shape_error(
            "tensor norm clipping axis is outside the input rank",
        ));
    }
    if input.len() == 0 {
        return Ok(input.clone());
    }
    let extent = input.shape()[axis];
    let outer = count(&input.shape()[..axis])?;
    let inner = count(&input.shape()[axis + 1..])?;
    charge(budget, input.len(), 22)?;
    // Allocate lazily only when the first overflowing slice is found. Before
    // that point there is no change to any source cell.
    let mut values = None;
    for o in 0..outer {
        for i in 0..inner {
            let slice = Slice {
                start: o * extent * inner + i,
                stride: inner,
                len: extent,
            };
            let (scale, factor) = components(input, slice, kind)?;
            if scale == 0.0 || maximum / scale >= factor {
                continue;
            }
            if values.is_none() {
                let mut output = buffer(input.len(), budget, Span::default())?;
                output.extend_from_slice(input.cells());
                values = Some(output);
            }
            let output = values.as_mut().expect("initialized before clipping");
            for index in slice.indices() {
                output[index] = finite_number(
                    clipped_cell(input.cells()[index].get(), maximum, scale, factor),
                    Span::default(),
                )?;
            }
        }
    }
    match values {
        None => Ok(input.clone()),
        Some(output) => finish(output, input.shape()),
    }
}
