//! Segment reductions over the first tensor axis.
//!
//! Each input row is assigned a checked segment id. Sum and mean accumulate all
//! rows in a segment; maximum uses the first row on exact ties. Empty segments
//! produce zeros for sum/mean and are rejected for maximum because no finite
//! identity value exists in Scarp's tensor domain.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain, length_error},
    value::{finite_number, NumericTensor, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
};

use super::{finish, TensorLimits};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentReduction {
    Sum,
    Mean,
    Maximum,
}

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn geometry(
    input: &NumericTensor,
    segment_ids: &[usize],
    segments: usize,
) -> Result<(usize, usize), Diagnostic> {
    if input.rank() == 0 {
        return Err(shape_error(
            "segment reduction requires a leading tensor axis",
        ));
    }
    let rows = input.shape()[0];
    if segment_ids.len() != rows {
        return Err(shape_error(
            "segment id count must match the leading tensor axis",
        ));
    }
    if segments > MAX_VECTOR_LENGTH {
        return Err(shape_error("segment count exceeds its bound"));
    }
    if let Some(&id) = segment_ids.iter().find(|&&id| id >= segments) {
        return Err(Diagnostic::new(
            DiagnosticKind::VectorIndex,
            Span::default(),
            format!("segment id {id} is outside segment count {segments}"),
        ));
    }
    let row_width = crate::value::tensor_element_count(&input.shape()[1..])
        .ok_or_else(|| length_error(Span::default()))?;
    Ok((rows, row_width))
}

fn segment_counts(segment_ids: &[usize], segments: usize) -> Result<Vec<usize>, Diagnostic> {
    // Segment counts are bounded metadata rather than numerical tensor payload.
    // Reserve fallibly so a host cannot turn a valid bounded request into an
    // allocation panic. The segment-count ceiling limits this buffer to 512 KiB
    // on 64-bit hosts.
    let mut counts = Vec::new();
    counts.try_reserve_exact(segments).map_err(|_| {
        Diagnostic::new(
            DiagnosticKind::VectorAllocation,
            Span::default(),
            "cannot reserve bounded segment metadata",
        )
    })?;
    counts.resize(segments, 0);
    for &id in segment_ids {
        counts[id] += 1;
    }
    Ok(counts)
}

fn output_shape(
    input: &NumericTensor,
    segments: usize,
) -> Result<[usize; MAX_TENSOR_RANK], Diagnostic> {
    let mut shape = [0; MAX_TENSOR_RANK];
    shape[..input.rank()].copy_from_slice(input.shape());
    shape[0] = segments;
    crate::value::tensor_element_count(&shape[..input.rank()])
        .ok_or_else(|| length_error(Span::default()))?;
    Ok(shape)
}

pub fn segment_reduce(
    operation: SegmentReduction,
    input: &NumericTensor,
    segment_ids: &[usize],
    segments: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    segment_reduce_with_budget(operation, input, segment_ids, segments, &mut budget)
}

pub(crate) fn segment_reduce_with_budget(
    operation: SegmentReduction,
    input: &NumericTensor,
    segment_ids: &[usize],
    segments: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (rows, row_width) = geometry(input, segment_ids, segments)?;
    let shape = output_shape(input, segments)?;
    let output_count = segments
        .checked_mul(row_width)
        .ok_or_else(|| length_error(Span::default()))?;
    let counts = segment_counts(segment_ids, segments)?;
    if operation == SegmentReduction::Maximum && counts.contains(&0) {
        return Err(domain(
            Span::default(),
            "segment maximum requires every output segment to contain at least one row",
        ));
    }
    budget.charge(
        input.len() as u64 * 4 + output_count as u64 * 2 + rows as u64,
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut output = buffer(output_count, budget, Span::default())?;
    match operation {
        SegmentReduction::Sum | SegmentReduction::Mean => {
            output.resize(output_count, zero);
            for segment in 0..segments {
                for cell in 0..row_width {
                    let terms = (0..rows)
                        .filter(|&row| segment_ids[row] == segment)
                        .map(|row| Ok(input.cells()[row * row_width + cell].get()));
                    let mut value = compensated(terms, Span::default())?;
                    if operation == SegmentReduction::Mean && counts[segment] != 0 {
                        value /= counts[segment] as f64;
                    }
                    output[segment * row_width + cell] = finite_number(value, Span::default())?;
                }
            }
        }
        SegmentReduction::Maximum => {
            for segment in 0..segments {
                let first_row = (0..rows)
                    .find(|&row| segment_ids[row] == segment)
                    .expect("validated nonempty segment");
                for cell in 0..row_width {
                    let mut best = input.cells()[first_row * row_width + cell].get();
                    for (row, &id) in segment_ids.iter().enumerate().skip(first_row + 1) {
                        if id == segment {
                            best = best.max(input.cells()[row * row_width + cell].get());
                        }
                    }
                    output.push(finite_number(best, Span::default())?);
                }
            }
        }
    }
    finish(output, &shape[..input.rank()])
}

pub fn segment_reduce_backward(
    operation: SegmentReduction,
    input: &NumericTensor,
    segment_ids: &[usize],
    segments: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    segment_reduce_backward_with_budget(
        operation,
        input,
        segment_ids,
        segments,
        upstream,
        &mut budget,
    )
}

pub(crate) fn segment_reduce_backward_with_budget(
    operation: SegmentReduction,
    input: &NumericTensor,
    segment_ids: &[usize],
    segments: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (rows, row_width) = geometry(input, segment_ids, segments)?;
    let expected = output_shape(input, segments)?;
    if upstream.shape() != &expected[..input.rank()] {
        return Err(shape_error(
            "segment backward requires exact forward output shape",
        ));
    }
    let counts = segment_counts(segment_ids, segments)?;
    if operation == SegmentReduction::Maximum && counts.contains(&0) {
        return Err(domain(
            Span::default(),
            "segment maximum requires every output segment to contain at least one row",
        ));
    }
    budget.charge(
        input.len() as u64 * 6 + upstream.len() as u64 * 2,
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut output = buffer(input.len(), budget, Span::default())?;
    output.resize(input.len(), zero);
    match operation {
        SegmentReduction::Sum | SegmentReduction::Mean => {
            for row in 0..rows {
                let segment = segment_ids[row];
                let factor = if operation == SegmentReduction::Mean && counts[segment] != 0 {
                    1.0 / counts[segment] as f64
                } else {
                    1.0
                };
                for cell in 0..row_width {
                    output[row * row_width + cell] = finite_number(
                        upstream.cells()[segment * row_width + cell].get() * factor,
                        Span::default(),
                    )?;
                }
            }
        }
        SegmentReduction::Maximum => {
            for segment in 0..segments {
                let first_row = (0..rows)
                    .find(|&row| segment_ids[row] == segment)
                    .expect("validated nonempty segment");
                for cell in 0..row_width {
                    let mut selected = first_row;
                    let mut best = input.cells()[first_row * row_width + cell].get();
                    for (row, &id) in segment_ids.iter().enumerate().skip(first_row + 1) {
                        if id == segment {
                            let value = input.cells()[row * row_width + cell].get();
                            if value > best {
                                best = value;
                                selected = row;
                            }
                        }
                    }
                    output[selected * row_width + cell] =
                        upstream.cells()[segment * row_width + cell];
                }
            }
        }
    }
    finish(output, input.shape())
}
