//! Bounded embedding-table lookup and embedding-bag reductions.
//!
//! The first tensor axis is the vocabulary axis. All remaining axes form one
//! immutable embedding row. Backward kernels scatter-add repeated selections in
//! deterministic index order and never allocate a vocabulary-sized index map.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, length_error},
    value::{finite_number, NumericTensor, Value, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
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

pub(crate) fn lookup_shape(
    table: &[usize],
    count: usize,
) -> Result<[usize; MAX_TENSOR_RANK], Diagnostic> {
    if table.is_empty() || table.len() > MAX_TENSOR_RANK {
        return Err(shape_error(
            "embedding table requires a bounded vocabulary axis",
        ));
    }
    let mut shape = [0; MAX_TENSOR_RANK];
    shape[0] = count;
    shape[1..table.len()].copy_from_slice(&table[1..]);
    crate::value::tensor_element_count(&shape[..table.len()])
        .ok_or_else(|| length_error(Span::default()))?;
    Ok(shape)
}

/// Source arrays retain their exact static extent and may be read directly;
/// the invocation does not copy labels into an auxiliary host vector.
#[derive(Clone, Copy)]
pub(crate) enum LookupIndices<'a> {
    Host(&'a [usize]),
    Source(&'a [Value]),
}

impl LookupIndices<'_> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Host(indices) => indices.len(),
            Self::Source(indices) => indices.len(),
        }
    }

    fn validate(self, vocabulary: usize) -> Result<(), Diagnostic> {
        if self.len() > MAX_VECTOR_LENGTH {
            return Err(shape_error("embedding index count exceeds its bound"));
        }
        match self {
            Self::Host(indices) => validate_indices(indices, vocabulary),
            Self::Source(indices) => {
                for value in indices {
                    let index = value.as_integer().expect("typed embedding indices");
                    if usize::try_from(index).map_or(true, |index| index >= vocabulary) {
                        return Err(Diagnostic::new(
                            DiagnosticKind::VectorIndex,
                            Span::default(),
                            format!(
                                "embedding index {index} is outside vocabulary size {vocabulary}"
                            ),
                        ));
                    }
                }
                Ok(())
            }
        }
    }

    /// Indices have already been validated against one vocabulary.
    fn contiguous_start(self) -> Option<usize> {
        if self.len() == 0 {
            return None;
        }
        let first = self.at(0);
        (1..self.len())
            .all(|offset| self.at(offset) == first + offset)
            .then_some(first)
    }

    pub(super) fn checked_at(self, offset: usize) -> Option<usize> {
        match self {
            Self::Host(indices) => Some(indices[offset]),
            Self::Source(indices) => usize::try_from(
                indices[offset]
                    .as_integer()
                    .expect("typed embedding indices"),
            )
            .ok(),
        }
    }

    pub(super) fn at(self, offset: usize) -> usize {
        self.checked_at(offset).expect("validated embedding index")
    }
    pub(super) fn display_index(self, offset: usize) -> String {
        match self {
            Self::Host(indices) => indices[offset].to_string(),
            Self::Source(indices) => indices[offset]
                .as_integer()
                .expect("typed indices")
                .to_string(),
        }
    }
}

pub fn embedding_lookup(
    table: &NumericTensor,
    indices: &[usize],
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    embedding_lookup_with_budget(table, LookupIndices::Host(indices), &mut budget)
}

pub(crate) fn embedding_lookup_with_budget(
    table: &NumericTensor,
    indices: LookupIndices<'_>,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let Some(&vocabulary) = table.shape().first() else {
        return Err(shape_error("embedding table requires a vocabulary axis"));
    };
    indices.validate(vocabulary)?;
    let shape = lookup_shape(table.shape(), indices.len())?;
    let shape = &shape[..table.rank()];
    let count = crate::value::tensor_element_count(shape).expect("validated lookup shape");
    budget.charge(count as u64 * 2 + indices.len() as u64, Span::default())?;
    if count == 0 {
        return finish(Vec::new(), shape);
    }
    let row = count / indices.len();
    // Copy small slices rather than retaining a large table transitively.
    // Avoid overflow in the density comparison even for host-created Vecs.
    if count >= table.as_vector().backing_capacity().div_ceil(4) {
        if let Some(first) = indices.contiguous_start() {
            let visible = table
                .as_vector()
                .window(first * row, count)
                .expect("validated embedding interval");
            return Ok(NumericTensor::from_vector(visible, shape)
                .expect("validated embedding lookup shape"));
        }
    }
    let mut output = buffer(count, budget, Span::default())?;
    for offset in 0..indices.len() {
        let start = indices.at(offset) * row;
        output.extend_from_slice(&table.cells()[start..start + row]);
    }
    finish(output, shape)
}

pub fn embedding_lookup_backward(
    table_shape: &[usize],
    indices: &[usize],
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    embedding_lookup_backward_with_budget(
        table_shape,
        LookupIndices::Host(indices),
        upstream,
        &mut budget,
    )
}

pub(crate) fn embedding_lookup_backward_with_budget(
    table_shape: &[usize],
    indices: LookupIndices<'_>,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let Some(&vocabulary) = table_shape.first() else {
        return Err(shape_error("embedding table requires a vocabulary axis"));
    };
    indices.validate(vocabulary)?;
    let expected = lookup_shape(table_shape, indices.len())?;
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
    if !upstream.is_empty() {
        let row = upstream.len() / indices.len();
        for selection in 0..indices.len() {
            let index = indices.at(selection);
            for offset in 0..row {
                let destination = index * row + offset;
                let source = selection * row + offset;
                output[destination] = finite_number(
                    output[destination].get() + upstream.cells()[source].get(),
                    Span::default(),
                )?;
            }
        }
    }
    finish(output, table_shape)
}

fn validate_offsets(offsets: LookupIndices<'_>, index_count: usize) -> Result<(), Diagnostic> {
    if offsets.len() < 2
        || offsets.checked_at(0) != Some(0)
        || offsets.checked_at(offsets.len() - 1) != Some(index_count)
    {
        return Err(shape_error(
            "embedding bag offsets must start at zero and end at the index count",
        ));
    }
    let mut previous = 0;
    for index in 1..offsets.len() {
        let Some(current) = offsets.checked_at(index) else {
            return Err(shape_error("embedding bag offsets must be nonnegative"));
        };
        if current < previous {
            return Err(shape_error("embedding bag offsets must be nondecreasing"));
        }
        previous = current;
    }
    Ok(())
}

fn bag_shape(table: &NumericTensor, bags: usize) -> Result<[usize; MAX_TENSOR_RANK], Diagnostic> {
    lookup_shape(table.shape(), bags)
}

pub fn embedding_bag(
    table: &NumericTensor,
    indices: &[usize],
    offsets: &[usize],
    mode: EmbeddingBagMode,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    embedding_bag_with_budget(
        table,
        LookupIndices::Host(indices),
        LookupIndices::Host(offsets),
        mode,
        &mut budget,
    )
}

pub(crate) fn embedding_bag_with_budget(
    table: &NumericTensor,
    indices: LookupIndices<'_>,
    offsets: LookupIndices<'_>,
    mode: EmbeddingBagMode,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (vocabulary, row) = row_geometry(table)?;
    indices.validate(vocabulary)?;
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
    for bag in 0..bags {
        let range = offsets.at(bag)..offsets.at(bag + 1);
        let members = range.len();
        for cell in 0..row {
            let terms = range
                .clone()
                .map(|selection| Ok(table.cells()[indices.at(selection) * row + cell].get()));
            let mut value = compensated(terms, Span::default())?;
            if mode == EmbeddingBagMode::Mean && members != 0 {
                value /= members as f64;
            }
            output.push(finite_number(value, Span::default())?);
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
    embedding_bag_backward_with_budget(
        table_shape,
        LookupIndices::Host(indices),
        LookupIndices::Host(offsets),
        mode,
        upstream,
        &mut budget,
    )
}

pub(crate) fn embedding_bag_backward_with_budget(
    table_shape: &[usize],
    indices: LookupIndices<'_>,
    offsets: LookupIndices<'_>,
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
    indices.validate(vocabulary)?;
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
        let start = offsets.at(bag);
        let end = offsets.at(bag + 1);
        let members = end - start;
        let factor = if mode == EmbeddingBagMode::Mean && members != 0 {
            1.0 / members as f64
        } else {
            1.0
        };
        for selection in start..end {
            let index = indices.at(selection);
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
