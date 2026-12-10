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

use super::{embedding::LookupIndices, finish, TensorLimits};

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
    segment_ids: LookupIndices<'_>,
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
    for row in 0..rows {
        if segment_ids
            .checked_at(row)
            .map_or(true, |id| id >= segments)
        {
            let id = segment_ids.display_index(row);
            return Err(Diagnostic::new(
                DiagnosticKind::VectorIndex,
                Span::default(),
                format!("segment id {id} is outside segment count {segments}"),
            ));
        }
    }
    let row_width = crate::value::tensor_element_count(&input.shape()[1..])
        .ok_or_else(|| length_error(Span::default()))?;
    Ok((rows, row_width))
}

fn segment_counts(
    segment_ids: LookupIndices<'_>,
    segments: usize,
) -> Result<Vec<usize>, Diagnostic> {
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
    for row in 0..segment_ids.len() {
        counts[segment_ids.at(row)] += 1;
    }
    Ok(counts)
}

/// Stable row groups built in linear time. The converted end counters
/// become starts as reverse iteration fills each group; visiting the
/// resulting slices retains the original ascending input-row order.
struct RowGroups {
    starts: Vec<usize>,
    rows: Vec<usize>,
}

impl RowGroups {
    fn new(mut counts: Vec<usize>, ids: LookupIndices<'_>) -> Result<Self, Diagnostic> {
        let mut previous_end = 0;
        for count in &mut counts {
            previous_end += *count;
            *count = previous_end;
        }
        debug_assert_eq!(previous_end, ids.len());
        let mut rows = Vec::new();
        rows.try_reserve_exact(ids.len()).map_err(|_| {
            Diagnostic::new(
                DiagnosticKind::VectorAllocation,
                Span::default(),
                "cannot reserve bounded segment row metadata",
            )
        })?;
        rows.resize(ids.len(), 0);
        for row in (0..ids.len()).rev() {
            let id = ids.at(row);
            counts[id] -= 1;
            rows[counts[id]] = row;
        }
        Ok(Self {
            starts: counts,
            rows,
        })
    }

    fn for_segment(&self, index: usize) -> &[usize] {
        let start = self.starts[index];
        let end = self
            .starts
            .get(index + 1)
            .copied()
            .unwrap_or(self.rows.len());
        &self.rows[start..end]
    }
}

pub(crate) fn output_shape(
    axes: &[usize],
    segments: usize,
) -> Result<[usize; MAX_TENSOR_RANK], Diagnostic> {
    if axes.is_empty() || axes.len() > MAX_TENSOR_RANK {
        return Err(shape_error(
            "segment reduction requires a bounded leading tensor axis",
        ));
    }
    let mut shape = [0; MAX_TENSOR_RANK];
    shape[..axes.len()].copy_from_slice(axes);
    shape[0] = segments;
    crate::value::tensor_element_count(&shape[..axes.len()])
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
    segment_reduce_with_budget(
        operation,
        input,
        LookupIndices::Host(segment_ids),
        segments,
        &mut budget,
    )
}

pub(crate) fn segment_reduce_with_budget(
    operation: SegmentReduction,
    input: &NumericTensor,
    segment_ids: LookupIndices<'_>,
    segments: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (rows, row_width) = geometry(input, segment_ids, segments)?;
    let shape = output_shape(input.shape(), segments)?;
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
    // With no output cells there are no row reductions or row indices to
    // construct. The validation and existing work charge have already run.
    if output_count == 0 {
        return finish(output, &shape[..input.rank()]);
    }
    let groups = RowGroups::new(counts, segment_ids)?;
    match operation {
        SegmentReduction::Sum | SegmentReduction::Mean => {
            output.resize(output_count, zero);
            for segment in 0..segments {
                let members = groups.for_segment(segment);
                for cell in 0..row_width {
                    let terms = members
                        .iter()
                        .map(|&row| Ok(input.cells()[row * row_width + cell].get()));
                    let mut value = compensated(terms, Span::default())?;
                    if operation == SegmentReduction::Mean && !members.is_empty() {
                        value /= members.len() as f64;
                    }
                    output[segment * row_width + cell] = finite_number(value, Span::default())?;
                }
            }
        }
        SegmentReduction::Maximum => {
            for segment in 0..segments {
                let (&first_row, more) = groups
                    .for_segment(segment)
                    .split_first()
                    .expect("validated nonempty segment");
                for cell in 0..row_width {
                    let mut best = input.cells()[first_row * row_width + cell].get();
                    for &row in more {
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
        LookupIndices::Host(segment_ids),
        segments,
        upstream,
        &mut budget,
    )
}

pub(crate) fn segment_reduce_backward_with_budget(
    operation: SegmentReduction,
    input: &NumericTensor,
    segment_ids: LookupIndices<'_>,
    segments: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (rows, row_width) = geometry(input, segment_ids, segments)?;
    let expected = output_shape(input.shape(), segments)?;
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
    if row_width == 0 {
        return finish(output, input.shape());
    }
    match operation {
        SegmentReduction::Sum | SegmentReduction::Mean => {
            for row in 0..rows {
                let segment = segment_ids.at(row);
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
            let groups = RowGroups::new(counts, segment_ids)?;
            for segment in 0..segments {
                let (&first_row, more) = groups
                    .for_segment(segment)
                    .split_first()
                    .expect("validated nonempty segment");
                for cell in 0..row_width {
                    let mut selected = first_row;
                    let mut best = input.cells()[first_row * row_width + cell].get();
                    for &row in more {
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
