//! Differentiable linear and bilinear tensor resampling.
//!
//! The final axis is treated as 1-D width. For 2-D resize, the final two axes
//! are height and width while all leading axes are independent planes. Source
//! coordinates use either align-corners or half-pixel-center semantics.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, domain, length_error},
    value::{finite_number, NumericTensor, MAX_VECTOR_LENGTH},
};

use super::{finish, TensorLimits};

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

#[derive(Debug, Clone, Copy)]
struct Interpolation {
    low: usize,
    high: usize,
    high_weight: f64,
}

fn interpolation(input: usize, output: usize, index: usize, align_corners: bool) -> Interpolation {
    debug_assert!(input > 0 && output > 0 && index < output);
    if input == 1 || output == 1 {
        return Interpolation {
            low: 0,
            high: 0,
            high_weight: 0.0,
        };
    }
    let coordinate = if align_corners {
        index as f64 * (input - 1) as f64 / (output - 1) as f64
    } else {
        (((index as f64 + 0.5) * input as f64 / output as f64) - 0.5).clamp(0.0, (input - 1) as f64)
    };
    let low = coordinate.floor() as usize;
    let high = (low + 1).min(input - 1);
    Interpolation {
        low,
        high,
        high_weight: coordinate - low as f64,
    }
}

/// Preserve the existing rounding where the subtraction fits. For opposite
/// wide endpoints, halve the gap before subtraction, then use a fused
/// multiply-add measured from the nearer endpoint. No intermediate needs
/// the full overflowing gap, and weights zero/one return their endpoint.
fn convex_mix(low: f64, high: f64, high_weight: f64) -> f64 {
    let difference = high - low;
    if difference.is_finite() {
        return low + difference * high_weight;
    }
    let half_gap = high * 0.5 - low * 0.5;
    if high_weight <= 0.5 {
        half_gap.mul_add(high_weight * 2.0, low)
    } else {
        half_gap.mul_add((high_weight - 1.0) * 2.0, high)
    }
}

pub(crate) fn replaced_last(shape: &[usize], extent: usize) -> Result<Vec<usize>, Diagnostic> {
    if shape.is_empty() || extent > MAX_VECTOR_LENGTH {
        return Err(shape_error(
            "resampling requires a non-scalar tensor and bounded output axis",
        ));
    }
    let mut output = shape.to_vec();
    *output.last_mut().unwrap() = extent;
    crate::value::tensor_element_count(&output).ok_or_else(|| length_error(Span::default()))?;
    Ok(output)
}

pub(crate) fn replaced_last_two(
    shape: &[usize],
    height: usize,
    width: usize,
) -> Result<Vec<usize>, Diagnostic> {
    if shape.len() < 2 || height > MAX_VECTOR_LENGTH || width > MAX_VECTOR_LENGTH {
        return Err(shape_error(
            "bilinear resampling requires rank at least two",
        ));
    }
    let mut output = shape.to_vec();
    let rank = output.len();
    output[rank - 2] = height;
    output[rank - 1] = width;
    crate::value::tensor_element_count(&output).ok_or_else(|| length_error(Span::default()))?;
    Ok(output)
}

pub fn resize_linear(
    input: &NumericTensor,
    output_length: usize,
    align_corners: bool,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    resize_linear_with_budget(input, output_length, align_corners, &mut budget)
}

pub(crate) fn resize_linear_with_budget(
    input: &NumericTensor,
    output_length: usize,
    align_corners: bool,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let shape = replaced_last(input.shape(), output_length)?;
    let output_count = crate::value::tensor_element_count(&shape).unwrap();
    if output_count == 0 {
        return finish(Vec::new(), &shape);
    }
    let input_length = *input.shape().last().unwrap();
    let planes = crate::value::tensor_element_count(&input.shape()[..input.rank() - 1])
        .ok_or_else(|| length_error(Span::default()))?;
    if output_length != 0 && input_length == 0 && planes != 0 {
        return Err(domain(
            Span::default(),
            "cannot resize a nonempty output from an empty source axis",
        ));
    }
    budget.charge(output_count as u64 * 7, Span::default())?;
    let mut output = buffer(output_count, budget, Span::default())?;
    for plane in 0..planes {
        let base = plane * input_length;
        for index in 0..output_length {
            let p = interpolation(input_length, output_length, index, align_corners);
            let low = input.cells()[base + p.low].get();
            let high = input.cells()[base + p.high].get();
            let value = convex_mix(low, high, p.high_weight);
            output.push(finite_number(value, Span::default())?);
        }
    }
    finish(output, &shape)
}

pub fn resize_linear_backward(
    original_shape: &[usize],
    output_length: usize,
    align_corners: bool,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    resize_linear_backward_with_budget(
        original_shape,
        output_length,
        align_corners,
        upstream,
        &mut budget,
    )
}

pub(crate) fn resize_linear_backward_with_budget(
    original_shape: &[usize],
    output_length: usize,
    align_corners: bool,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let expected = replaced_last(original_shape, output_length)?;
    if upstream.shape() != expected.as_slice() {
        return Err(shape_error(
            "linear resize backward requires exact forward output shape",
        ));
    }
    if upstream.is_empty() {
        return empty_upstream_adjoint(original_shape, budget);
    }
    let input_length = *original_shape.last().unwrap();
    let planes = crate::value::tensor_element_count(&original_shape[..original_shape.len() - 1])
        .ok_or_else(|| length_error(Span::default()))?;
    if output_length != 0 && input_length == 0 && planes != 0 {
        return Err(domain(
            Span::default(),
            "cannot resize a nonempty output from an empty source axis",
        ));
    }
    let input_count = crate::value::tensor_element_count(original_shape)
        .ok_or_else(|| length_error(Span::default()))?;
    budget.charge(
        upstream.len() as u64 * 10 + input_count as u64,
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut output = buffer(input_count, budget, Span::default())?;
    output.resize(input_count, zero);
    for plane in 0..planes {
        let source_base = plane * output_length;
        let destination_base = plane * input_length;
        for index in 0..output_length {
            let p = interpolation(input_length, output_length, index, align_corners);
            let g = upstream.cells()[source_base + index].get();
            let low = g * (1.0 - p.high_weight);
            let high = g * p.high_weight;
            let low_index = destination_base + p.low;
            let high_index = destination_base + p.high;
            output[low_index] = finite_number(output[low_index].get() + low, Span::default())?;
            output[high_index] = finite_number(output[high_index].get() + high, Span::default())?;
        }
    }
    finish(output, original_shape)
}

/// With no seed values there is no interpolation geometry to enumerate;
/// only the actual output zeros are charged. Inactive planes may have an
/// otherwise oversized, unused prefix product.
fn empty_upstream_adjoint(
    shape: &[usize],
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let span = Span::default();
    let count = crate::value::tensor_element_count(shape).ok_or_else(|| length_error(span))?;
    budget.charge(count as u64, span)?;
    let mut cells = buffer(count, budget, span)?;
    cells.resize(count, finite_number(0.0, span)?);
    finish(cells, shape)
}

pub fn resize_bilinear(
    input: &NumericTensor,
    output_height: usize,
    output_width: usize,
    align_corners: bool,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    resize_bilinear_with_budget(
        input,
        output_height,
        output_width,
        align_corners,
        &mut budget,
    )
}

pub(crate) fn resize_bilinear_with_budget(
    input: &NumericTensor,
    output_height: usize,
    output_width: usize,
    align_corners: bool,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let shape = replaced_last_two(input.shape(), output_height, output_width)?;
    let output_count = crate::value::tensor_element_count(&shape).unwrap();
    if output_count == 0 {
        return finish(Vec::new(), &shape);
    }
    let rank = input.rank();
    let input_height = input.shape()[rank - 2];
    let input_width = input.shape()[rank - 1];
    let planes = crate::value::tensor_element_count(&input.shape()[..rank - 2])
        .ok_or_else(|| length_error(Span::default()))?;
    if output_height != 0
        && output_width != 0
        && (input_height == 0 || input_width == 0)
        && planes != 0
    {
        return Err(domain(
            Span::default(),
            "cannot bilinear-resize nonempty output from an empty spatial axis",
        ));
    }
    budget.charge(output_count as u64 * 16, Span::default())?;
    let mut output = buffer(output_count, budget, Span::default())?;
    let input_plane = input_height * input_width;
    for plane in 0..planes {
        let base = plane * input_plane;
        for y in 0..output_height {
            let py = interpolation(input_height, output_height, y, align_corners);
            for x in 0..output_width {
                let px = interpolation(input_width, output_width, x, align_corners);
                let top_left = input.cells()[base + py.low * input_width + px.low].get();
                let top_right = input.cells()[base + py.low * input_width + px.high].get();
                let bottom_left = input.cells()[base + py.high * input_width + px.low].get();
                let bottom_right = input.cells()[base + py.high * input_width + px.high].get();
                let top = convex_mix(top_left, top_right, px.high_weight);
                let bottom = convex_mix(bottom_left, bottom_right, px.high_weight);
                output.push(finite_number(
                    convex_mix(top, bottom, py.high_weight),
                    Span::default(),
                )?);
            }
        }
    }
    finish(output, &shape)
}

pub fn resize_bilinear_backward(
    original_shape: &[usize],
    output_height: usize,
    output_width: usize,
    align_corners: bool,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    resize_bilinear_backward_with_budget(
        original_shape,
        output_height,
        output_width,
        align_corners,
        upstream,
        &mut budget,
    )
}

pub(crate) fn resize_bilinear_backward_with_budget(
    original_shape: &[usize],
    output_height: usize,
    output_width: usize,
    align_corners: bool,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let expected = replaced_last_two(original_shape, output_height, output_width)?;
    if upstream.shape() != expected.as_slice() {
        return Err(shape_error(
            "bilinear resize backward requires exact forward output shape",
        ));
    }
    if upstream.is_empty() {
        return empty_upstream_adjoint(original_shape, budget);
    }
    let rank = original_shape.len();
    let input_height = original_shape[rank - 2];
    let input_width = original_shape[rank - 1];
    let planes = crate::value::tensor_element_count(&original_shape[..rank - 2])
        .ok_or_else(|| length_error(Span::default()))?;
    if output_height != 0
        && output_width != 0
        && (input_height == 0 || input_width == 0)
        && planes != 0
    {
        return Err(domain(
            Span::default(),
            "cannot bilinear-resize nonempty output from an empty spatial axis",
        ));
    }
    let input_count = crate::value::tensor_element_count(original_shape)
        .ok_or_else(|| length_error(Span::default()))?;
    budget.charge(
        upstream.len() as u64 * 24 + input_count as u64,
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut output = buffer(input_count, budget, Span::default())?;
    output.resize(input_count, zero);
    let input_plane = input_height * input_width;
    let output_plane = output_height * output_width;
    for plane in 0..planes {
        let destination_base = plane * input_plane;
        let source_base = plane * output_plane;
        for y in 0..output_height {
            let py = interpolation(input_height, output_height, y, align_corners);
            let wy = [1.0 - py.high_weight, py.high_weight];
            let ys = [py.low, py.high];
            for x in 0..output_width {
                let px = interpolation(input_width, output_width, x, align_corners);
                let wx = [1.0 - px.high_weight, px.high_weight];
                let xs = [px.low, px.high];
                let g = upstream.cells()[source_base + y * output_width + x].get();
                for yi in 0..2 {
                    for xi in 0..2 {
                        let destination = destination_base + ys[yi] * input_width + xs[xi];
                        let contribution = g * wy[yi] * wx[xi];
                        output[destination] = finite_number(
                            output[destination].get() + contribution,
                            Span::default(),
                        )?;
                    }
                }
            }
        }
    }
    finish(output, original_shape)
}
