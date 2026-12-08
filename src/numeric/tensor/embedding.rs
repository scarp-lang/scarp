//! Bounded embedding-table lookup and embedding-bag reductions.
//!
//! The first tensor axis is the vocabulary axis. All remaining axes form one
//! immutable embedding row. Backward kernels scatter-add repeated selections in
//! deterministic index order and never allocate a vocabulary-sized index map.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, length_error},
    value::{finite_number, FiniteFloat, NumericTensor, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
};

use super::{
    finish,
    linear::exact_products,
    segment::{segment_counts, SegmentRows},
    TensorLimits,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingBagMode {
    Sum,
    Mean,
}

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn row_geometry(table: &NumericTensor) -> Result<(usize, usize), Diagnostic> {
    if table.rank() == 0 {
        return Err(shape_error("embedding table requires a vocabulary axis"));
    }
    let vocabulary = table.shape()[0];
    let row = crate::value::tensor_element_count(&table.shape()[1..])
        .ok_or_else(|| length_error(Span::default()))?;
    Ok((vocabulary, row))
}

fn validate_indices(indices: &[usize], vocabulary: usize) -> Result<(), Diagnostic> {
    if indices.len() > MAX_VECTOR_LENGTH {
        return Err(shape_error("embedding index count exceeds its bound"));
    }
    if let Some(&index) = indices.iter().find(|&&index| index >= vocabulary) {
        return Err(Diagnostic::new(
            DiagnosticKind::VectorIndex,
            Span::default(),
            format!("embedding index {index} is outside vocabulary size {vocabulary}"),
        ));
    }
    Ok(())
}

fn lookup_shape(
    table: &NumericTensor,
    count: usize,
) -> Result<[usize; MAX_TENSOR_RANK], Diagnostic> {
    let mut shape = [0; MAX_TENSOR_RANK];
    shape[0] = count;
    shape[1..table.rank()].copy_from_slice(&table.shape()[1..]);
    crate::value::tensor_element_count(&shape[..table.rank()])
        .ok_or_else(|| length_error(Span::default()))?;
    Ok(shape)
}

pub fn embedding_lookup(
    table: &NumericTensor,
    indices: &[usize],
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    embedding_lookup_with_budget(table, indices, &mut budget)
}

pub(crate) fn embedding_lookup_with_budget(
    table: &NumericTensor,
    indices: &[usize],
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (vocabulary, row) = row_geometry(table)?;
    validate_indices(indices, vocabulary)?;
    let shape = lookup_shape(table, indices.len())?;
    let count = indices
        .len()
        .checked_mul(row)
        .ok_or_else(|| length_error(Span::default()))?;
    budget.charge(count as u64 * 2 + indices.len() as u64, Span::default())?;
    let mut output = buffer(count, budget, Span::default())?;
    for &index in indices {
        let start = index * row;
        output.extend_from_slice(&table.cells()[start..start + row]);
    }
    finish(output, &shape[..table.rank()])
}

// An exceptional scatter restarts in destination order using stable groups
// of source occurrences. This keeps ordinary per-cell accumulation order,
// needs no second tensor, and avoids rescanning all selections for each row.
fn replay_embedding_scatter(
    indices: &[usize],
    vocabulary: usize,
    row_width: usize,
    output: &mut [FiniteFloat],
    budget: &mut Budget,
    lookup_steps: u64,
    contribution: impl Fn(usize, usize) -> (f64, f64),
) -> Result<(), Diagnostic> {
    let span = Span::default();
    budget.charge(
        3 * vocabulary as u64
            + 4 * indices.len() as u64
            + output.len() as u64
            + (4 + lookup_steps) * indices.len() as u64 * row_width as u64,
        span,
    )?;
    let counts = segment_counts(indices, vocabulary)?;
    let groups = SegmentRows::from_counts(indices, &counts)?;
    for (index, &members) in counts.iter().enumerate() {
        for cell in 0..row_width {
            let pairs = || {
                groups
                    .members(index)
                    .map(|selection| contribution(selection, cell))
            };
            let ordinary = pairs().try_fold(0.0, |sum, (g, weight)| {
                finite_number(sum + g * weight, span).map(FiniteFloat::get)
            });
            let result = match ordinary {
                Ok(sum) => sum,
                Err(_) => {
                    // Exact replay also uses the original rounded bag weight
                    // when this is a mean, rather than summing already
                    // rounded products in an exceptional contraction.
                    budget.charge(lookup_steps * members as u64, span)?;
                    exact_products::bounded_dot_terms(pairs(), members, budget)?
                }
            };
            output[index * row_width + cell] = finite_number(result, span)?;
        }
    }
    Ok(())
}

pub fn embedding_lookup_backward(
    table_shape: &[usize],
    indices: &[usize],
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    embedding_lookup_backward_with_budget(table_shape, indices, upstream, &mut budget)
}

pub(crate) fn embedding_lookup_backward_with_budget(
    table_shape: &[usize],
    indices: &[usize],
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    if table_shape.is_empty() || table_shape.len() > MAX_TENSOR_RANK {
        return Err(shape_error(
            "embedding table requires a bounded vocabulary axis",
        ));
    }
    let vocabulary = table_shape[0];
    let row = crate::value::tensor_element_count(&table_shape[1..])
        .ok_or_else(|| length_error(Span::default()))?;
    validate_indices(indices, vocabulary)?;
    let mut expected = [0; MAX_TENSOR_RANK];
    if table_shape.len() > MAX_TENSOR_RANK {
        return Err(length_error(Span::default()));
    }
    expected[0] = indices.len();
    expected[1..table_shape.len()].copy_from_slice(&table_shape[1..]);
    if upstream.shape() != &expected[..table_shape.len()] {
        return Err(shape_error(
            "embedding lookup backward requires exact lookup output shape",
        ));
    }
    let table_count = crate::value::tensor_element_count(table_shape)
        .ok_or_else(|| length_error(Span::default()))?;
    budget.charge(
        upstream.len() as u64 * 4 + table_count as u64,
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut output = buffer(table_count, budget, Span::default())?;
    output.resize(table_count, zero);
    let mut retry = false;
    'scatter: for (selection, &index) in indices.iter().enumerate() {
        for offset in 0..row {
            let destination = index * row + offset;
            let source = selection * row + offset;
            let sum = output[destination].get() + upstream.cells()[source].get();
            match finite_number(sum, Span::default()) {
                Ok(cell) => output[destination] = cell,
                Err(_) => {
                    retry = true;
                    break 'scatter;
                }
            }
        }
    }
    if retry {
        replay_embedding_scatter(
            indices,
            vocabulary,
            row,
            &mut output,
            budget,
            0,
            |selection, cell| (upstream.cells()[selection * row + cell].get(), 1.0),
        )?;
    }
    finish(output, table_shape)
}

fn validate_offsets(offsets: &[usize], index_count: usize) -> Result<(), Diagnostic> {
    if offsets.len() < 2 || offsets[0] != 0 || *offsets.last().unwrap() != index_count {
        return Err(shape_error(
            "embedding bag offsets must start at zero and end at the index count",
        ));
    }
    if offsets.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(shape_error("embedding bag offsets must be nondecreasing"));
    }
    Ok(())
}

fn bag_shape(table: &NumericTensor, bags: usize) -> Result<[usize; MAX_TENSOR_RANK], Diagnostic> {
    lookup_shape(table, bags)
}

fn bag_mean<I: ExactSizeIterator<Item = f64>>(
    values: impl Fn() -> I,
    members: usize,
    span: Span,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    if members == 0 {
        return Ok(0.0);
    }
    let divisor = members as f64;
    if let Ok(sum) = compensated(values().map(Ok), span) {
        return Ok(sum / divisor);
    }

    // A constant bag's exact mean is its member value, even when its
    // unscaled sum overflows. Keep that common retry allocation-free and
    // retain the previous retry charge. All other overflowing means must
    // divide after exact accumulation: independently rounded quotients
    // can shift the final answer by one ULP even for one sign.
    budget.charge(members as u64 * 4, span)?;
    let mut terms = values();
    let first = terms.next().expect("nonempty bag has at least one term");
    if terms.all(|term| term == first) {
        return Ok(first);
    }
    exact_products::mean_terms(values(), budget)
}

pub fn embedding_bag(
    table: &NumericTensor,
    indices: &[usize],
    offsets: &[usize],
    mode: EmbeddingBagMode,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    embedding_bag_with_budget(table, indices, offsets, mode, &mut budget)
}

pub(crate) fn embedding_bag_with_budget(
    table: &NumericTensor,
    indices: &[usize],
    offsets: &[usize],
    mode: EmbeddingBagMode,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (vocabulary, row) = row_geometry(table)?;
    validate_indices(indices, vocabulary)?;
    validate_offsets(offsets, indices.len())?;
    let bags = offsets.len() - 1;
    let shape = bag_shape(table, bags)?;
    let count = bags
        .checked_mul(row)
        .ok_or_else(|| length_error(Span::default()))?;
    budget.charge(
        indices.len() as u64 * (row as u64 * 3 + 1) + count as u64,
        Span::default(),
    )?;
    let mut output = buffer(count, budget, Span::default())?;
    let span = Span::default();
    for bag in 0..bags {
        let range = offsets[bag]..offsets[bag + 1];
        let members = range.len();
        for cell in 0..row {
            let terms = || {
                range
                    .clone()
                    .map(|selection| table.cells()[indices[selection] * row + cell].get())
            };
            let value = match mode {
                EmbeddingBagMode::Mean => bag_mean(terms, members, span, budget)?,
                EmbeddingBagMode::Sum => {
                    exact_products::grouped_sum_or_mean(terms, members, false, span, budget)?
                }
            };
            output.push(finite_number(value, span)?);
        }
    }
    finish(output, &shape[..table.rank()])
}

fn has_single_embedding_destination(indices: &[usize]) -> bool {
    indices
        .split_first()
        .is_some_and(|(first, rest)| rest.iter().all(|index| index == first))
}

fn single_destination_bags(
    indices: &[usize],
    offsets: &[usize],
    budget: &mut Budget,
) -> Result<Vec<bool>, Diagnostic> {
    let bags = offsets.len() - 1;
    budget.charge(indices.len() as u64 + bags as u64, Span::default())?;
    let mut result = Vec::new();
    result.try_reserve_exact(bags).map_err(|_| {
        Diagnostic::new(
            DiagnosticKind::VectorAllocation,
            Span::default(),
            "cannot reserve bounded embedding bag routing metadata",
        )
    })?;
    result.extend(
        offsets
            .windows(2)
            .map(|range| has_single_embedding_destination(&indices[range[0]..range[1]])),
    );
    Ok(result)
}

pub fn embedding_bag_backward(
    table_shape: &[usize],
    indices: &[usize],
    offsets: &[usize],
    mode: EmbeddingBagMode,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    embedding_bag_backward_with_budget(table_shape, indices, offsets, mode, upstream, &mut budget)
}

pub(crate) fn embedding_bag_backward_with_budget(
    table_shape: &[usize],
    indices: &[usize],
    offsets: &[usize],
    mode: EmbeddingBagMode,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    if table_shape.is_empty() || table_shape.len() > MAX_TENSOR_RANK {
        return Err(shape_error(
            "embedding table requires a bounded vocabulary axis",
        ));
    }
    let vocabulary = table_shape[0];
    let row = crate::value::tensor_element_count(&table_shape[1..])
        .ok_or_else(|| length_error(Span::default()))?;
    validate_indices(indices, vocabulary)?;
    validate_offsets(offsets, indices.len())?;
    let bags = offsets.len() - 1;
    let mut expected = [0; MAX_TENSOR_RANK];
    expected[0] = bags;
    expected[1..table_shape.len()].copy_from_slice(&table_shape[1..]);
    if upstream.shape() != &expected[..table_shape.len()] {
        return Err(shape_error(
            "embedding bag backward requires exact bag output shape",
        ));
    }
    let table_count = crate::value::tensor_element_count(table_shape)
        .ok_or_else(|| length_error(Span::default()))?;
    budget.charge(
        indices.len() as u64 * (row as u64 * 4 + 1) + table_count as u64,
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut output = buffer(table_count, budget, Span::default())?;
    output.resize(table_count, zero);
    if output.is_empty() {
        return finish(output, table_shape);
    }
    if mode == EmbeddingBagMode::Mean {
        budget.charge(indices.len() as u64, Span::default())?;
    }
    let mut retry = false;
    'scatter: for bag in 0..bags {
        let positions = &indices[offsets[bag]..offsets[bag + 1]];
        let (positions, factor) = if mode == EmbeddingBagMode::Mean && !positions.is_empty() {
            if has_single_embedding_destination(positions) {
                // Mean lookup of only one row is the identity on that row.
                // Routing once avoids rounding tiny cotangents to zero or
                // accumulating multiple rounded fractions of the same cell.
                (&positions[..1], 1.0)
            } else {
                (positions, 1.0 / positions.len() as f64)
            }
        } else {
            (positions, 1.0)
        };
        for &index in positions {
            for cell in 0..row {
                let destination = index * row + cell;
                let contribution = upstream.cells()[bag * row + cell].get() * factor;
                let sum = output[destination].get() + contribution;
                match finite_number(sum, Span::default()) {
                    Ok(cell) => output[destination] = cell,
                    Err(_) => {
                        retry = true;
                        break 'scatter;
                    }
                }
            }
        }
    }
    if retry {
        // The position belongs to the last preceding offset; partition
        // point skips all zero-length bags at the same offset.
        let lookup_steps = u64::from(offsets.len().ilog2()) + 2;
        let single_destinations = if mode == EmbeddingBagMode::Mean {
            // Cache the classification only on the exceptional path so
            // each source occurrence has constant-time routing after lookup.
            single_destination_bags(indices, offsets, budget)?
        } else {
            Vec::new()
        };
        replay_embedding_scatter(
            indices,
            vocabulary,
            row,
            &mut output,
            budget,
            lookup_steps,
            |selection, cell| {
                let bag = offsets.partition_point(|&offset| offset <= selection) - 1;
                let members = offsets[bag + 1] - offsets[bag];
                let factor = if mode == EmbeddingBagMode::Mean {
                    if single_destinations[bag] {
                        f64::from(u8::from(selection == offsets[bag]))
                    } else {
                        1.0 / members as f64
                    }
                } else {
                    1.0
                };
                (upstream.cells()[bag * row + cell].get(), factor)
            },
        )?;
    }
    finish(output, table_shape)
}
