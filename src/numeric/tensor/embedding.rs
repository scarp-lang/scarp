//! Bounded embedding-table lookup and embedding-bag reductions.
//!
//! The first tensor axis is the vocabulary axis. All remaining axes form one
//! immutable embedding row. Backward kernels scatter-add repeated selections in
//! deterministic index order and never allocate a vocabulary-sized index map.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, length_error},
    value::{finite_number, NumericTensor, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
};

use super::{finish, TensorLimits};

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
    for (selection, &index) in indices.iter().enumerate() {
        for offset in 0..row {
            let destination = index * row + offset;
            let source = selection * row + offset;
            output[destination] = finite_number(
                output[destination].get() + upstream.cells()[source].get(),
                Span::default(),
            )?;
        }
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

fn bag_cell_mean<I: Iterator<Item = f64>>(
    values: impl Fn() -> I,
    members: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<f64, Diagnostic> {
    if members == 0 {
        return Ok(0.0);
    }
    let divisor = members as f64;
    if let Ok(sum) = compensated(values().map(Ok), span) {
        // Preserve the previous rounding and small subnormal contributions
        // whenever the unscaled accumulator succeeds.
        return Ok(sum / divisor);
    }
    budget.charge(members as u64 * 4, span)?;
    if let Ok(mean) = compensated(values().map(|value| Ok(value / divisor)), span) {
        return Ok(mean);
    }

    // Near the upper binary64 limit, rounding each divided term can
    // still push a partial sum beyond the range. Normalized terms are
    // bounded; clamp only possible roundoff outside the exact mean range.
    budget.charge(members as u64 * 5, span)?;
    let scale = values().map(f64::abs).fold(0.0, f64::max);
    debug_assert!(scale > 0.0);
    let normalized_sum = compensated(values().map(|value| Ok(value / scale)), span)?;
    Ok((normalized_sum / divisor).clamp(-1.0, 1.0) * scale)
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
                EmbeddingBagMode::Mean => bag_cell_mean(terms, members, budget, span)?,
                EmbeddingBagMode::Sum => compensated(terms().map(Ok), span)?,
            };
            output.push(finite_number(value, span)?);
        }
    }
    finish(output, &shape[..table.rank()])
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
    for bag in 0..bags {
        let start = offsets[bag];
        let end = offsets[bag + 1];
        let members = end - start;
        let factor = if mode == EmbeddingBagMode::Mean && members != 0 {
            1.0 / members as f64
        } else {
            1.0
        };
        for &index in &indices[start..end] {
            for cell in 0..row {
                let destination = index * row + cell;
                let contribution = upstream.cells()[bag * row + cell].get() * factor;
                output[destination] =
                    finite_number(output[destination].get() + contribution, Span::default())?;
            }
        }
    }
    finish(output, table_shape)
}
