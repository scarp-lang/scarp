//! Segment reductions over the first tensor axis.
//!
//! Each input row is assigned a checked segment id. Sum and mean accumulate all
//! rows in a segment; maximum uses the first row on exact ties. Empty segments
//! produce zeros for sum/mean and are rejected for maximum because no finite
//! identity value exists in Scarp's tensor domain.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, domain, length_error},
    value::{finite_number, NumericTensor, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
};

use super::{finish, linear::exact_products, TensorLimits};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentReduction {
    Sum,
    Mean,
    Maximum,
}

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn validate_inputs(
    input: &NumericTensor,
    segment_ids: &[usize],
    segments: usize,
) -> Result<usize, Diagnostic> {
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
    Ok(rows)
}

fn segment_metadata(length: usize) -> Result<Vec<usize>, Diagnostic> {
    let mut metadata = Vec::new();
    metadata.try_reserve_exact(length).map_err(|_| {
        Diagnostic::new(
            DiagnosticKind::VectorAllocation,
            Span::default(),
            "cannot reserve bounded segment metadata",
        )
    })?;
    metadata.resize(length, 0);
    Ok(metadata)
}

pub(super) fn segment_counts(
    segment_ids: &[usize],
    segments: usize,
) -> Result<Vec<usize>, Diagnostic> {
    let mut counts = segment_metadata(segments)?;
    for &id in segment_ids {
        counts[id] += 1;
    }
    Ok(counts)
}

/// Stable counting partition: each segment visits only its own rows.
///
/// Offsets and row indices are integer metadata, not tensor payload. Both
/// dimensions are independently bounded by the existing tensor shape limits.
pub(super) struct SegmentRows {
    offsets: Vec<usize>,
    rows: Vec<usize>,
    single_segment_rows: usize,
}

impl SegmentRows {
    pub(super) fn from_counts(segment_ids: &[usize], counts: &[usize]) -> Result<Self, Diagnostic> {
        if counts.len() == 1 {
            return Ok(Self {
                offsets: Vec::new(),
                rows: Vec::new(),
                single_segment_rows: segment_ids.len(),
            });
        }
        let mut offsets = segment_metadata(counts.len() + 1)?;
        let mut rows = segment_metadata(segment_ids.len())?;
        let mut end = 0;
        for (offset, count) in offsets.iter_mut().zip(counts) {
            end += count;
            *offset = end;
        }
        // Writing from the end preserves source order while turning each
        // segment's end cursor into its start offset without a cursor buffer.
        for (row, &id) in segment_ids.iter().enumerate().rev() {
            offsets[id] -= 1;
            rows[offsets[id]] = row;
        }
        offsets[counts.len()] = segment_ids.len();
        Ok(Self {
            offsets,
            rows,
            single_segment_rows: 0,
        })
    }

    pub(super) fn members(&self, segment: usize) -> impl Iterator<Item = usize> + Clone + '_ {
        let indexed = if self.offsets.is_empty() {
            debug_assert_eq!(segment, 0);
            &[]
        } else {
            &self.rows[self.offsets[segment]..self.offsets[segment + 1]]
        };
        (0..self.single_segment_rows).chain(indexed.iter().copied())
    }
}

fn output_shape(
    input: &NumericTensor,
    segments: usize,
) -> Result<([usize; MAX_TENSOR_RANK], usize), Diagnostic> {
    let mut shape = [0; MAX_TENSOR_RANK];
    shape[..input.rank()].copy_from_slice(input.shape());
    shape[0] = segments;
    let count = crate::value::tensor_element_count(&shape[..input.rank()])
        .ok_or_else(|| length_error(Span::default()))?;
    Ok((shape, count))
}

fn maximum_counts(segment_ids: &[usize], segments: usize) -> Result<Vec<usize>, Diagnostic> {
    let empty_segment = || {
        domain(
            Span::default(),
            "segment maximum requires every output segment to contain at least one row",
        )
    };
    if segment_ids.len() < segments {
        return Err(empty_segment());
    }
    let counts = segment_counts(segment_ids, segments)?;
    if counts.contains(&0) {
        return Err(empty_segment());
    }
    Ok(counts)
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
    let rows = validate_inputs(input, segment_ids, segments)?;
    let (shape, output_count) = output_shape(input, segments)?;
    // Maximum's domain depends on row membership even if each row is
    // empty. Sum and mean do not need membership data for empty outputs.
    let counts = if operation == SegmentReduction::Maximum {
        Some(maximum_counts(segment_ids, segments)?)
    } else {
        None
    };
    budget.charge(
        input.len() as u64 * 4 + output_count as u64 * 2 + rows as u64,
        Span::default(),
    )?;
    let mut output = buffer(output_count, budget, Span::default())?;
    if output_count == 0 {
        return finish(output, &shape[..input.rank()]);
    }
    let zero = finite_number(0.0, Span::default())?;
    if rows == 0 {
        output.resize(output_count, zero);
        return finish(output, &shape[..input.rank()]);
    }
    // The validated nonempty output proves both factors are bounded and
    // nonzero. A valid zero-segment tensor did not need a row width.
    let row_width = output_count / segments;
    let counts = match counts {
        Some(counts) => counts,
        None => segment_counts(segment_ids, segments)?,
    };
    let groups = SegmentRows::from_counts(segment_ids, &counts)?;
    match operation {
        SegmentReduction::Sum | SegmentReduction::Mean => {
            output.resize(output_count, zero);
            for segment in 0..segments {
                for cell in 0..row_width {
                    let terms = || {
                        groups
                            .members(segment)
                            .map(|row| input.cells()[row * row_width + cell].get())
                    };
                    let value = exact_products::grouped_sum_or_mean(
                        terms,
                        counts[segment],
                        operation == SegmentReduction::Mean,
                        Span::default(),
                        budget,
                    )?;
                    output[segment * row_width + cell] = finite_number(value, Span::default())?;
                }
            }
        }
        SegmentReduction::Maximum => {
            for segment in 0..segments {
                let mut remaining = groups.members(segment);
                let first_row = remaining.next().expect("validated nonempty segment");
                for cell in 0..row_width {
                    let mut best = input.cells()[first_row * row_width + cell].get();
                    for row in remaining.clone() {
                        best = best.max(input.cells()[row * row_width + cell].get());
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
    let rows = validate_inputs(input, segment_ids, segments)?;
    let (expected, _) = output_shape(input, segments)?;
    if upstream.shape() != &expected[..input.rank()] {
        return Err(shape_error(
            "segment backward requires exact forward output shape",
        ));
    }
    let max_counts = if operation == SegmentReduction::Maximum {
        Some(maximum_counts(segment_ids, segments)?)
    } else {
        None
    };
    budget.charge(
        input.len() as u64 * 6 + upstream.len() as u64 * 2,
        Span::default(),
    )?;
    let mut output = buffer(input.len(), budget, Span::default())?;
    if input.is_empty() {
        return finish(output, input.shape());
    }
    let row_width = input.len() / rows;
    let upstream_row = |segment: usize| {
        let start = segment * row_width;
        &upstream.cells()[start..start + row_width]
    };
    match operation {
        SegmentReduction::Sum => {
            for &segment in segment_ids {
                output.extend_from_slice(upstream_row(segment));
            }
        }
        SegmentReduction::Mean => {
            let counts = segment_counts(segment_ids, segments)?;
            for &segment in segment_ids {
                // A visited segment has at least one member and the bounded
                // population is exactly representable as a binary64 integer.
                // Divide directly to avoid a rounded reciprocal and a second
                // rounding, particularly for large or subnormal gradients.
                let population = counts[segment] as f64;
                for upstream in upstream_row(segment) {
                    output.push(finite_number(upstream.get() / population, Span::default())?);
                }
            }
        }
        SegmentReduction::Maximum => {
            output.resize(input.len(), finite_number(0.0, Span::default())?);
            let counts = max_counts.expect("validated maximum segment membership");
            let groups = SegmentRows::from_counts(segment_ids, &counts)?;
            for segment in 0..segments {
                let mut remaining = groups.members(segment);
                let first_row = remaining.next().expect("validated nonempty segment");
                for cell in 0..row_width {
                    let mut selected = first_row;
                    let mut best = input.cells()[first_row * row_width + cell].get();
                    for row in remaining.clone() {
                        let value = input.cells()[row * row_width + cell].get();
                        if value > best {
                            best = value;
                            selected = row;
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
