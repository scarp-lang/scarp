//! Differentiable linear and bilinear tensor resampling.
//!
//! The final axis is treated as 1-D width. For 2-D resize, the final two axes
//! are height and width while all leading axes are independent planes. Source
//! coordinates use either align-corners or half-pixel-center semantics.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, domain, length_error},
    value::{finite_number, FiniteFloat, NumericTensor, MAX_VECTOR_LENGTH},
};

use super::{exact_sum::sum_with_overflow_fallback, finish, linear::exact_products, TensorLimits};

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

fn interpolate_value(low: f64, high: f64, weight: f64) -> f64 {
    let difference = high - low;
    if difference.is_finite() {
        // Retain the existing rounding for all ordinary interpolations.
        low + difference * weight
    } else {
        // An overflowing difference between finite endpoints implies opposite
        // signs. Each weighted term stays finite, and their sum cannot overflow.
        low * (1.0 - weight) + high * weight
    }
}

fn replaced_last(shape: &[usize], extent: usize) -> Result<Vec<usize>, Diagnostic> {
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

fn replaced_last_two(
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
    let input_length = *input.shape().last().unwrap();
    let planes = crate::value::tensor_element_count(&input.shape()[..input.rank() - 1])
        .ok_or_else(|| length_error(Span::default()))?;
    if output_length != 0 && input_length == 0 && planes != 0 {
        return Err(domain(
            Span::default(),
            "cannot resize a nonempty output from an empty source axis",
        ));
    }
    let output_count = crate::value::tensor_element_count(&shape).unwrap();
    budget.charge(output_count as u64 * 7, Span::default())?;
    let mut output = buffer(output_count, budget, Span::default())?;
    for plane in 0..planes {
        let base = plane * input_length;
        for index in 0..output_length {
            let p = interpolation(input_length, output_length, index, align_corners);
            let low = input.cells()[base + p.low].get();
            let high = input.cells()[base + p.high].get();
            let value = interpolate_value(low, high, p.high_weight);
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
    if upstream.is_empty() {
        return finish(output, original_shape);
    }
    for (source, destination) in upstream
        .cells()
        .chunks_exact(output_length)
        .zip(output.chunks_exact_mut(input_length))
    {
        if !scatter_linear_adjoint(source, destination, align_corners) {
            replay_linear_adjoint(source, destination, align_corners, budget)?;
        }
    }
    finish(output, original_shape)
}

// Preserve the existing accumulation order and rounding for normal inputs.
fn scatter_linear_adjoint(
    source: &[FiniteFloat],
    destination: &mut [FiniteFloat],
    align_corners: bool,
) -> bool {
    let width = destination.len();
    for (index, gradient) in source.iter().enumerate() {
        let p = interpolation(width, source.len(), index, align_corners);
        let g = gradient.get();
        for (cell, weight) in [(p.low, 1.0 - p.high_weight), (p.high, p.high_weight)] {
            let Some(value) = FiniteFloat::new(destination[cell].get() + g * weight) else {
                return false;
            };
            destination[cell] = value;
        }
    }
    true
}

fn first_matching_index(length: usize, mut predicate: impl FnMut(usize) -> bool) -> usize {
    let mut low = 0;
    let mut high = length;
    while low < high {
        let middle = low + (high - low) / 2;
        if predicate(middle) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    low
}

fn replay_linear_adjoint(
    source: &[FiniteFloat],
    destination: &mut [FiniteFloat],
    align_corners: bool,
    budget: &mut Budget,
) -> Result<(), Diagnostic> {
    let span = Span::default();
    let width = destination.len();
    // Monotonic adjacent neighbors bound every cell's contributing outputs to
    // one interval. Two binary searches per input cell and at most twice the
    // number of output cells keep the exceptional path bounded without a
    // gradient-sized temporary or a dense matrix.
    let search_steps = 2 * (u64::from(source.len().ilog2()) + 1);
    budget.charge(
        width as u64 * (8 * search_steps + 4) + 24 * source.len() as u64,
        span,
    )?;
    for (cell, destination) in destination.iter_mut().enumerate() {
        let range = axis_cover(width, source.len(), cell, align_corners);
        let terms = || {
            range.clone().map(|index| {
                let p = interpolation(width, source.len(), index, align_corners);
                (source[index].get(), stencil_weight(p, cell))
            })
        };
        let mut sum = Some(0.0_f64);
        for (gradient, weight) in terms() {
            let result = sum.expect("stop at first overflowing prefix") + gradient * weight;
            sum = result.is_finite().then_some(result);
            if sum.is_none() {
                break;
            }
        }
        let value = match sum {
            Some(value) => value,
            None => exact_products::bounded_dot_terms(terms(), range.len(), budget)?,
        };
        *destination = finite_number(value, span)?;
    }
    Ok(())
}

fn axis_cover(
    input: usize,
    output: usize,
    cell: usize,
    align_corners: bool,
) -> std::ops::Range<usize> {
    let position = |i| interpolation(input, output, i, align_corners);
    let start = first_matching_index(output, |i| position(i).high >= cell);
    let end = first_matching_index(output, |i| position(i).low > cell);
    start..end
}

fn stencil_weight(position: Interpolation, input_cell: usize) -> f64 {
    if input_cell == position.low {
        1.0 - position.high_weight
    } else {
        debug_assert_eq!(input_cell, position.high);
        position.high_weight
    }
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
    let output_count = crate::value::tensor_element_count(&shape).unwrap();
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
                let top = interpolate_value(top_left, top_right, px.high_weight);
                let bottom = interpolate_value(bottom_left, bottom_right, px.high_weight);
                output.push(finite_number(
                    interpolate_value(top, bottom, py.high_weight),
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
    if upstream.is_empty() {
        return finish(output, original_shape);
    }
    let input_plane = input_height * input_width;
    let output_plane = output_height * output_width;
    let geometry = BilinearAdjoint {
        input: [input_height, input_width],
        output: [output_height, output_width],
        align_corners,
    };
    for (source, destination) in upstream
        .cells()
        .chunks_exact(output_plane)
        .zip(output.chunks_exact_mut(input_plane))
    {
        if !geometry.scatter(source, destination) {
            geometry.replay(source, destination, budget)?;
        }
    }
    finish(output, original_shape)
}

struct BilinearAdjoint {
    input: [usize; 2],
    output: [usize; 2],
    align_corners: bool,
}

impl BilinearAdjoint {
    fn position(&self, axis: usize, index: usize) -> Interpolation {
        interpolation(
            self.input[axis],
            self.output[axis],
            index,
            self.align_corners,
        )
    }

    fn scatter(&self, source: &[FiniteFloat], destination: &mut [FiniteFloat]) -> bool {
        for (y, row) in source.chunks_exact(self.output[1]).enumerate() {
            let py = self.position(0, y);
            for (x, gradient) in row.iter().enumerate() {
                let px = self.position(1, x);
                for (iy, wy) in [(py.low, 1.0 - py.high_weight), (py.high, py.high_weight)] {
                    let vertical = gradient.get() * wy;
                    for (ix, wx) in [(px.low, 1.0 - px.high_weight), (px.high, px.high_weight)] {
                        let index = iy * self.input[1] + ix;
                        let Some(value) =
                            FiniteFloat::new(destination[index].get() + vertical * wx)
                        else {
                            return false;
                        };
                        destination[index] = value;
                    }
                }
            }
        }
        true
    }

    fn replay(
        &self,
        source: &[FiniteFloat],
        destination: &mut [FiniteFloat],
        budget: &mut Budget,
    ) -> Result<(), Diagnostic> {
        let span = Span::default();
        let coverage = |axis, cell| {
            axis_cover(
                self.input[axis],
                self.output[axis],
                cell,
                self.align_corners,
            )
        };
        let searches = 2 * (u64::from(self.output[0].ilog2() + self.output[1].ilog2()) + 2);
        // The Cartesian product of two monotone axis covers visits at
        // most four destinations per output sample. Charge every search,
        // walk and potential sum before retrying; no dense stencil table
        // or additional tensor payload is needed.
        budget.charge(
            destination.len() as u64 * (8 * searches + 6) + source.len() as u64 * 64,
            span,
        )?;
        for (index, destination) in destination.iter_mut().enumerate() {
            let (iy, ix) = (index / self.input[1], index % self.input[1]);
            let rows = coverage(0, iy);
            let columns = coverage(1, ix);
            let width = columns.len();
            let terms = || {
                (0..rows.len() * width).map(|offset| {
                    let y = rows.start + offset / width;
                    let x = columns.start + offset % width;
                    let wy = stencil_weight(self.position(0, y), iy);
                    let wx = stencil_weight(self.position(1, x), ix);
                    let gradient = source[y * self.output[1] + x].get();
                    (gradient * wy) * wx
                })
            };
            // Reproduce ordinary source-order arithmetic when it was
            // already finite. Otherwise sum the same finite stencil terms
            // without a transient overflow in their running accumulator.
            let ordinary = terms().try_fold(0.0, |sum, term| {
                let value = sum + term;
                value.is_finite().then_some(value)
            });
            *destination = match ordinary {
                Some(value) => finite_number(value, span)?,
                None => sum_with_overflow_fallback(terms(), budget, span)?,
            };
        }
        Ok(())
    }
}
