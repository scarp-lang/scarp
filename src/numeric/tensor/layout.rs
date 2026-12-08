//! Bounded tensor layout and indexing transforms with explicit reverse kernels.
//!
//! Operations work directly on row-major storage without transposing the input.
//! Reverse kernels preserve the original input shape and deterministically
//! accumulate repeated selections using bounded index metadata.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, length_error},
    value::{finite_number, NumericTensor, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
};

use super::{
    exact_sum::sum_with_overflow_fallback,
    finish,
    linear::exact_products::grouped_sum_or_mean,
    segment::{segment_counts, SegmentRows},
    TensorLimits,
};

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn count(shape: &[usize]) -> Result<usize, Diagnostic> {
    crate::value::tensor_element_count(shape).ok_or_else(|| length_error(Span::default()))
}

fn axis_extent(shape: &[usize], axis: usize) -> Result<usize, Diagnostic> {
    shape
        .get(axis)
        .copied()
        .ok_or_else(|| shape_error("tensor axis is outside the input rank"))
}

// A nonempty input or output proves the partial products are bounded.
fn axis_parts(shape: &[usize], axis: usize) -> (usize, usize) {
    (
        shape[..axis].iter().product(),
        shape[axis + 1..].iter().product(),
    )
}

fn replaced_shape(
    shape: &[usize],
    axis: usize,
    extent: usize,
) -> Result<[usize; MAX_TENSOR_RANK], Diagnostic> {
    if shape.len() > MAX_TENSOR_RANK || axis >= shape.len() || extent > MAX_VECTOR_LENGTH {
        return Err(shape_error(
            "tensor axis or replacement extent exceeds its bound",
        ));
    }
    let mut output = [0; MAX_TENSOR_RANK];
    output[..shape.len()].copy_from_slice(shape);
    output[axis] = extent;
    count(&output[..shape.len()])?;
    Ok(output)
}

/// Select axis positions in the given order, including repetitions.
/// A contiguous selection with no intervening outer slices is an immutable
/// view; a full ordered selection reuses the input at any axis.
pub fn take_axis(
    input: &NumericTensor,
    axis: usize,
    indices: &[usize],
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    take_axis_with_budget(input, axis, indices, &mut budget)
}

pub(crate) fn take_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    indices: &[usize],
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    if indices.len() > MAX_VECTOR_LENGTH {
        return Err(shape_error("tensor take index count exceeds its bound"));
    }
    let extent = axis_extent(input.shape(), axis)?;
    let first = indices.first().copied().unwrap_or(0);
    let mut contiguous = true;
    for (slot, &index) in indices.iter().enumerate() {
        if index >= extent {
            return Err(Diagnostic::new(
                DiagnosticKind::VectorIndex,
                Span::default(),
                format!("tensor take index {index} is outside axis length {extent}"),
            ));
        }
        contiguous &= index == first + slot;
    }
    let dimensions = replaced_shape(input.shape(), axis, indices.len())?;
    let shape = &dimensions[..input.rank()];
    let output_count = count(shape)?;
    let span = Span::default();
    if output_count == 0 {
        budget.charge(indices.len() as u64, span)?;
        return finish(Vec::new(), shape);
    }
    let (outer, inner) = axis_parts(input.shape(), axis);
    if contiguous {
        if indices.len() == extent {
            budget.charge(indices.len() as u64, span)?;
            return Ok(input.clone());
        }
        if outer == 1 {
            budget.charge(indices.len() as u64, span)?;
            let view = input
                .as_vector()
                .window(first * inner, output_count)
                .expect("validated contiguous gather range");
            return Ok(NumericTensor::from_vector(view, shape).expect("validated gather shape"));
        }
    }
    budget.charge(output_count as u64 * 2 + indices.len() as u64, span)?;
    let mut output = buffer(output_count, budget, span)?;
    for outer_index in 0..outer {
        let base = outer_index * extent * inner;
        for &selected in indices {
            let start = base + selected * inner;
            output.extend_from_slice(&input.cells()[start..start + inner]);
        }
    }
    finish(output, shape)
}

pub fn take_axis_backward(
    original_shape: &[usize],
    axis: usize,
    indices: &[usize],
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    take_axis_backward_with_budget(original_shape, axis, indices, upstream, &mut budget)
}

pub(crate) fn take_axis_backward_with_budget(
    original_shape: &[usize],
    axis: usize,
    indices: &[usize],
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let expected = replaced_shape(original_shape, axis, indices.len())?;
    if upstream.shape() != &expected[..original_shape.len()] {
        return Err(shape_error(
            "tensor take backward requires the exact forward output shape",
        ));
    }
    let original_count = count(original_shape)?;
    let extent = axis_extent(original_shape, axis)?;
    if let Some(&bad) = indices.iter().find(|&&index| index >= extent) {
        return Err(Diagnostic::new(
            DiagnosticKind::VectorIndex,
            Span::default(),
            format!("tensor take index {bad} is outside axis length {extent}"),
        ));
    }
    budget.charge(
        (upstream.len() as u64)
            .saturating_mul(4)
            .saturating_add(original_count as u64),
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut output = buffer(original_count, budget, Span::default())?;
    output.resize(original_count, zero);
    if upstream.is_empty() {
        return finish(output, original_shape);
    }
    let (outer, inner) = axis_parts(original_shape, axis);
    // Every source slot contributes to exactly one destination. Reuse the
    // stable segment partition instead of scanning all slots per destination.
    let counts = if indices.len() > 1 {
        segment_counts(indices, extent)?
    } else {
        Vec::new()
    };
    if counts.iter().all(|&members| members <= 1) {
        for outer_index in 0..outer {
            let destination_base = outer_index * extent * inner;
            let source_base = outer_index * indices.len() * inner;
            for (slot, &selected) in indices.iter().enumerate() {
                let destination = destination_base + selected * inner;
                let source = source_base + slot * inner;
                copy_scatter_row(
                    &mut output[destination..destination + inner],
                    &upstream.cells()[source..source + inner],
                );
            }
        }
        return finish(output, original_shape);
    }
    let groups = SegmentRows::from_counts(indices, &counts)?;
    for outer_index in 0..outer {
        let destination_base = outer_index * extent * inner;
        let source_base = outer_index * indices.len() * inner;
        for (selected, &members) in counts.iter().enumerate() {
            let destination = destination_base + selected * inner;
            if members == 0 {
                continue;
            }
            if members == 1 {
                let slot = groups.members(selected).next().expect("validated member");
                let source = source_base + slot * inner;
                copy_scatter_row(
                    &mut output[destination..destination + inner],
                    &upstream.cells()[source..source + inner],
                );
                continue;
            }
            for offset in 0..inner {
                let terms = || {
                    groups
                        .members(selected)
                        .map(|slot| upstream.cells()[source_base + slot * inner + offset].get())
                };
                // Try compensated summation first. If an intermediate sum
                // overflows, replay only this destination with exact bins.
                let sum = grouped_sum_or_mean(terms, members, false, Span::default(), budget)?;
                output[destination + offset] = finite_number(sum, Span::default())?;
            }
        }
    }
    finish(output, original_shape)
}

fn copy_scatter_row(
    destination: &mut [crate::value::FiniteFloat],
    source: &[crate::value::FiniteFloat],
) {
    // The legacy scatter starts from positive zero, so a single negative-zero
    // contribution is observable as positive zero rather than as a raw copy.
    for (destination, &source) in destination.iter_mut().zip(source) {
        if source.get() != 0.0 {
            *destination = source;
        }
    }
}

pub fn pad_axis(
    input: &NumericTensor,
    axis: usize,
    before: usize,
    after: usize,
    value: f64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    pad_axis_with_budget(input, axis, before, after, value, &mut budget)
}

pub(crate) fn pad_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    before: usize,
    after: usize,
    value: f64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let extent = axis_extent(input.shape(), axis)?;
    let padded = before
        .checked_add(extent)
        .and_then(|n| n.checked_add(after))
        .filter(|&n| n <= MAX_VECTOR_LENGTH)
        .ok_or_else(|| shape_error("padded tensor axis exceeds its bound"))?;
    let shape = replaced_shape(input.shape(), axis, padded)?;
    let output_count = count(&shape[..input.rank()])?;
    budget.charge(output_count as u64 * 2, Span::default())?;
    let fill = finite_number(value, Span::default())?;
    let mut output = buffer(output_count, budget, Span::default())?;
    if output_count == 0 {
        return finish(output, &shape[..input.rank()]);
    }
    let (outer, inner) = axis_parts(input.shape(), axis);
    for outer_index in 0..outer {
        output.resize(output.len() + before * inner, fill);
        let start = outer_index * extent * inner;
        output.extend_from_slice(&input.cells()[start..start + extent * inner]);
        output.resize(output.len() + after * inner, fill);
    }
    finish(output, &shape[..input.rank()])
}

pub fn pad_axis_backward(
    original_shape: &[usize],
    axis: usize,
    before: usize,
    after: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    pad_axis_backward_with_budget(original_shape, axis, before, after, upstream, &mut budget)
}

pub(crate) fn pad_axis_backward_with_budget(
    original_shape: &[usize],
    axis: usize,
    before: usize,
    after: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let extent = axis_extent(original_shape, axis)?;
    let padded = before
        .checked_add(extent)
        .and_then(|n| n.checked_add(after))
        .filter(|&n| n <= MAX_VECTOR_LENGTH)
        .ok_or_else(|| shape_error("padded tensor axis exceeds its bound"))?;
    let expected = replaced_shape(original_shape, axis, padded)?;
    if upstream.shape() != &expected[..original_shape.len()] {
        return Err(shape_error(
            "tensor pad backward requires the exact forward output shape",
        ));
    }
    let original_count = count(original_shape)?;
    budget.charge(original_count as u64 * 2, Span::default())?;
    let mut output = buffer(original_count, budget, Span::default())?;
    if original_count == 0 {
        return finish(output, original_shape);
    }
    let (outer, inner) = axis_parts(original_shape, axis);
    for outer_index in 0..outer {
        let source = outer_index * padded * inner + before * inner;
        output.extend_from_slice(&upstream.cells()[source..source + extent * inner]);
    }
    finish(output, original_shape)
}

pub fn repeat_axis(
    input: &NumericTensor,
    axis: usize,
    repeats: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    repeat_axis_with_budget(input, axis, repeats, &mut budget)
}

pub(crate) fn repeat_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    repeats: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let extent = axis_extent(input.shape(), axis)?;
    let repeated = extent
        .checked_mul(repeats)
        .filter(|&n| n <= MAX_VECTOR_LENGTH)
        .ok_or_else(|| shape_error("repeated tensor axis exceeds its bound"))?;
    let shape = replaced_shape(input.shape(), axis, repeated)?;
    let output_count = count(&shape[..input.rank()])?;
    budget.charge(output_count as u64 * 2, Span::default())?;
    let mut output = buffer(output_count, budget, Span::default())?;
    if output_count == 0 {
        return finish(output, &shape[..input.rank()]);
    }
    let (outer, inner) = axis_parts(input.shape(), axis);
    for outer_index in 0..outer {
        let outer_base = outer_index * extent * inner;
        for index in 0..extent {
            let start = outer_base + index * inner;
            for _ in 0..repeats {
                output.extend_from_slice(&input.cells()[start..start + inner]);
            }
        }
    }
    finish(output, &shape[..input.rank()])
}

pub fn repeat_axis_backward(
    original_shape: &[usize],
    axis: usize,
    repeats: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    repeat_axis_backward_with_budget(original_shape, axis, repeats, upstream, &mut budget)
}

pub(crate) fn repeat_axis_backward_with_budget(
    original_shape: &[usize],
    axis: usize,
    repeats: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let extent = axis_extent(original_shape, axis)?;
    let repeated = extent
        .checked_mul(repeats)
        .filter(|&n| n <= MAX_VECTOR_LENGTH)
        .ok_or_else(|| shape_error("repeated tensor axis exceeds its bound"))?;
    let expected = replaced_shape(original_shape, axis, repeated)?;
    if upstream.shape() != &expected[..original_shape.len()] {
        return Err(shape_error(
            "tensor repeat backward requires the exact forward output shape",
        ));
    }
    let original_count = count(original_shape)?;
    budget.charge(
        upstream.len() as u64 * 3 + original_count as u64,
        Span::default(),
    )?;
    let mut output = buffer(original_count, budget, Span::default())?;
    if original_count == 0 || repeats == 0 {
        output.resize(original_count, finite_number(0.0, Span::default())?);
        return finish(output, original_shape);
    }
    let (outer, inner) = axis_parts(original_shape, axis);
    for outer_index in 0..outer {
        for index in 0..extent {
            for inner_index in 0..inner {
                let terms = (0..repeats).map(|repeat| {
                    let source =
                        ((outer_index * repeated + index * repeats + repeat) * inner) + inner_index;
                    upstream.cells()[source].get()
                });
                output.push(sum_with_overflow_fallback(terms, budget, Span::default())?);
            }
        }
    }
    finish(output, original_shape)
}

fn diagonal_geometry(shape: &[usize], offset: i64) -> Result<(usize, usize, usize), Diagnostic> {
    if shape.len() > MAX_TENSOR_RANK {
        return Err(length_error(Span::default()));
    }
    if shape.len() < 2 {
        return Err(shape_error("tensor diagonal requires rank at least two"));
    }
    let rows = shape[shape.len() - 2];
    let columns = shape[shape.len() - 1];
    let (row_start, column_start) = if offset >= 0 {
        (0usize, usize::try_from(offset).unwrap_or(usize::MAX))
    } else {
        (
            usize::try_from(offset.unsigned_abs()).unwrap_or(usize::MAX),
            0usize,
        )
    };
    let length = rows
        .saturating_sub(row_start)
        .min(columns.saturating_sub(column_start));
    Ok((row_start, column_start, length))
}

fn diagonal_shape(shape: &[usize], length: usize) -> Result<[usize; MAX_TENSOR_RANK], Diagnostic> {
    let mut output = [0; MAX_TENSOR_RANK];
    let rank = shape.len();
    output[..rank - 2].copy_from_slice(&shape[..rank - 2]);
    output[rank - 2] = length;
    count(&output[..rank - 1])?;
    Ok(output)
}

pub fn diagonal(
    input: &NumericTensor,
    offset: i64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    diagonal_with_budget(input, offset, &mut budget)
}

pub(crate) fn diagonal_with_budget(
    input: &NumericTensor,
    offset: i64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (row_start, column_start, length) = diagonal_geometry(input.shape(), offset)?;
    let rank = input.rank();
    let shape = diagonal_shape(input.shape(), length)?;
    let output_count = count(&shape[..rank - 1])?;
    budget.charge(output_count as u64 * 3, Span::default())?;
    let mut output = buffer(output_count, budget, Span::default())?;
    if output_count == 0 {
        return finish(output, &shape[..rank - 1]);
    }
    let rows = input.shape()[rank - 2];
    let columns = input.shape()[rank - 1];
    let matrix = rows * columns;
    let batches = count(&input.shape()[..rank - 2])?;
    for batch in 0..batches {
        let base = batch * matrix;
        for index in 0..length {
            output.push(input.cells()[base + (row_start + index) * columns + column_start + index]);
        }
    }
    finish(output, &shape[..rank - 1])
}

pub fn diagonal_backward(
    original_shape: &[usize],
    offset: i64,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    diagonal_backward_with_budget(original_shape, offset, upstream, &mut budget)
}

pub(crate) fn diagonal_backward_with_budget(
    original_shape: &[usize],
    offset: i64,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (row_start, column_start, length) = diagonal_geometry(original_shape, offset)?;
    let expected = diagonal_shape(original_shape, length)?;
    if upstream.shape() != &expected[..original_shape.len() - 1] {
        return Err(shape_error(
            "tensor diagonal backward requires exact output shape",
        ));
    }
    let original_count = count(original_shape)?;
    budget.charge(
        original_count as u64 + upstream.len() as u64 * 2,
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut output = buffer(original_count, budget, Span::default())?;
    output.resize(original_count, zero);
    if upstream.is_empty() {
        return finish(output, original_shape);
    }
    let rank = original_shape.len();
    let rows = original_shape[rank - 2];
    let columns = original_shape[rank - 1];
    let matrix = rows * columns;
    let batches = count(&original_shape[..rank - 2])?;
    for batch in 0..batches {
        let base = batch * matrix;
        for index in 0..length {
            output[base + (row_start + index) * columns + column_start + index] =
                upstream.cells()[batch * length + index];
        }
    }
    finish(output, original_shape)
}

pub fn trace(
    input: &NumericTensor,
    offset: i64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    trace_with_budget(input, offset, &mut budget)
}

pub(crate) fn trace_with_budget(
    input: &NumericTensor,
    offset: i64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (row_start, column_start, length) = diagonal_geometry(input.shape(), offset)?;
    let rank = input.rank();
    let output_shape = &input.shape()[..rank - 2];
    let output_count = count(output_shape)?;
    budget.charge(
        output_count as u64 * (length as u64 * 3 + 1),
        Span::default(),
    )?;
    let mut output = buffer(output_count, budget, Span::default())?;
    if length == 0 || output_count == 0 {
        output.resize(output_count, finite_number(0.0, Span::default())?);
        return finish(output, output_shape);
    }
    let rows = input.shape()[rank - 2];
    let columns = input.shape()[rank - 1];
    let matrix = rows * columns;
    for batch in 0..output_count {
        let base = batch * matrix;
        let terms = (0..length).map(|index| {
            input.cells()[base + (row_start + index) * columns + column_start + index].get()
        });
        output.push(sum_with_overflow_fallback(terms, budget, Span::default())?);
    }
    finish(output, output_shape)
}

pub fn trace_backward(
    original_shape: &[usize],
    offset: i64,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    trace_backward_with_budget(original_shape, offset, upstream, &mut budget)
}

pub(crate) fn trace_backward_with_budget(
    original_shape: &[usize],
    offset: i64,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (row_start, column_start, length) = diagonal_geometry(original_shape, offset)?;
    let rank = original_shape.len();
    if upstream.shape() != &original_shape[..rank - 2] {
        return Err(shape_error(
            "tensor trace backward requires exact batch shape",
        ));
    }
    let original_count = count(original_shape)?;
    budget.charge(
        original_count as u64 + upstream.len() as u64 * length as u64,
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut output = buffer(original_count, budget, Span::default())?;
    output.resize(original_count, zero);
    if original_count == 0 || length == 0 {
        return finish(output, original_shape);
    }
    let rows = original_shape[rank - 2];
    let columns = original_shape[rank - 1];
    let matrix = rows * columns;
    for batch in 0..upstream.len() {
        let value = upstream.cells()[batch];
        let base = batch * matrix;
        for index in 0..length {
            output[base + (row_start + index) * columns + column_start + index] = value;
        }
    }
    finish(output, original_shape)
}
