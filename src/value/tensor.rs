//! Bounded, immutable row-major tensor storage for Rust hosts.
//!
//! Numerical cells reuse the finite vector representation.

use super::{FiniteFloat, NumericTile, NumericVector, MAX_VECTOR_LENGTH};

/// Maximum number of axes in an experimental numerical tensor.
pub const MAX_TENSOR_RANK: usize = 8;

/// An immutable finite tensor with an explicit, bounded shape.
///
/// Rank zero denotes one scalar. An axis of length zero denotes an empty
/// tensor; its other dimensions remain observable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumericTensor {
    cells: NumericVector,
    dimensions: [usize; MAX_TENSOR_RANK],
    rank: usize,
}

/// Validate every axis, even for empty tensors, before computing the count.
pub(crate) fn element_count(shape: &[usize]) -> Option<usize> {
    if shape.len() > MAX_TENSOR_RANK || shape.iter().any(|&n| n > MAX_VECTOR_LENGTH) {
        return None;
    }
    if shape.contains(&0) {
        return Some(0);
    }
    shape.iter().try_fold(1usize, |count, &axis| {
        count.checked_mul(axis).filter(|&n| n <= MAX_VECTOR_LENGTH)
    })
}

impl NumericTensor {
    /// Construct from finite binary64 values in row-major order.
    pub fn new(values: &[f64], shape: &[usize]) -> Option<Self> {
        if element_count(shape)? != values.len() {
            return None;
        }
        Self::from_vector(NumericVector::new(values)?, shape)
    }

    /// Reuse an existing vector without copying its elements.
    pub fn from_vector(cells: NumericVector, shape: &[usize]) -> Option<Self> {
        if element_count(shape)? != cells.len() {
            return None;
        }
        let mut dimensions = [0; MAX_TENSOR_RANK];
        dimensions[..shape.len()].copy_from_slice(shape);
        Some(Self {
            cells,
            dimensions,
            rank: shape.len(),
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.dimensions[..self.rank]
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    pub fn as_vector(&self) -> &NumericVector {
        &self.cells
    }

    pub fn cells(&self) -> &[FiniteFloat] {
        self.cells.as_slice()
    }

    /// Return a row-major offset, rejecting incorrect rank and coordinates.
    pub fn offset(&self, coordinates: &[usize]) -> Option<usize> {
        if coordinates.len() != self.rank || self.is_empty() {
            return None;
        }
        coordinates
            .iter()
            .zip(self.shape())
            .try_fold(0usize, |offset, (&index, &axis)| {
                if index >= axis {
                    return None;
                }
                offset.checked_mul(axis)?.checked_add(index)
            })
    }

    pub fn get(&self, coordinates: &[usize]) -> Option<FiniteFloat> {
        self.cells().get(self.offset(coordinates)?).copied()
    }

    /// Change shape without copying; the total number of cells must agree.
    pub fn reshape(&self, shape: &[usize]) -> Option<Self> {
        Self::from_vector(self.cells.clone(), shape)
    }

    /// Select one leading-axis slice. Nonempty slices share vector storage;
    /// empty slices use the vector's canonical empty allocation.
    pub fn slice_first(&self, index: usize) -> Option<Self> {
        let (&first, remaining) = self.shape().split_first()?;
        if index >= first {
            return None;
        }
        let count = element_count(remaining)?;
        let start = index.checked_mul(count)?;
        Self::from_vector(self.cells.window(start, count)?, remaining)
    }

    /// Convert a matrix to a rank-two tensor without copying its elements.
    pub fn from_tile(tile: &NumericTile) -> Self {
        Self::from_vector(tile.as_vector().clone(), &[tile.height(), tile.width()])
            .expect("validated tile shape")
    }

    /// Convert only rank-two tensors to the existing checked matrix type.
    pub fn as_tile(&self) -> Option<NumericTile> {
        if self.rank != 2 {
            return None;
        }
        NumericTile::from_vector(self.cells.clone(), self.dimensions[0], self.dimensions[1])
    }

    // The caller has validated that axes is a full permutation. Reordering
    // only unit axes cannot change any visible row-major cell positions.
    pub(crate) fn permutation_reuses_storage(&self, axes: &[usize]) -> bool {
        let non_unit = || {
            axes.iter()
                .copied()
                .filter(|&input| self.dimensions[input] != 1)
        };
        self.is_empty()
            || non_unit()
                .zip(non_unit().skip(1))
                .all(|(left, right)| left < right)
    }

    /// Rearrange axes; output axis `i` corresponds to input axis `axes[i]`.
    ///
    /// The work is bounded by rank * element count. Permutations that do not
    /// move cells share storage; others allocate at most MAX_VECTOR_LENGTH
    /// cells. This host API is not metered, unlike the source wrapper.
    pub fn permute(&self, axes: &[usize]) -> Option<Self> {
        if axes.len() != self.rank {
            return None;
        }
        let mut seen = [false; MAX_TENSOR_RANK];
        let mut shape = [0; MAX_TENSOR_RANK];
        for (output, &input) in axes.iter().enumerate() {
            if input >= self.rank || seen[input] {
                return None;
            }
            seen[input] = true;
            shape[output] = self.dimensions[input];
        }
        let shape = &shape[..self.rank];
        if self.permutation_reuses_storage(axes) {
            return self.reshape(shape);
        }

        let mut cells = Vec::new();
        cells.try_reserve_exact(self.len()).ok()?;
        // Unchanged trailing axes remain contiguous in the original buffer.
        // Jump between those blocks with a mixed-radix cursor so a nontrivial
        // permutation performs no per-cell divisions or checked offsets.
        let suffix = axes
            .iter()
            .rev()
            .copied()
            .zip((0..self.rank).rev())
            .take_while(|(input, output)| input == output)
            .count();
        let prefix = self.rank - suffix;
        let block = shape[prefix..].iter().product::<usize>();
        let mut input_strides = [0; MAX_TENSOR_RANK];
        let mut stride = 1;
        for axis in (0..self.rank).rev() {
            input_strides[axis] = stride;
            stride *= self.dimensions[axis];
        }

        let mut coordinates = [0; MAX_TENSOR_RANK];
        let mut offset = 0;
        while cells.len() < self.len() {
            cells.extend_from_slice(&self.cells()[offset..offset + block]);
            for axis in (0..prefix).rev() {
                let stride = input_strides[axes[axis]];
                if coordinates[axis] + 1 < shape[axis] {
                    coordinates[axis] += 1;
                    offset += stride;
                    break;
                }
                offset -= coordinates[axis] * stride;
                coordinates[axis] = 0;
            }
        }
        Self::from_vector(NumericVector::from_finite(cells)?, shape)
    }
}

/// A source tensor snapshot. Cloning a value shares its shape and payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorValue(std::sync::Arc<SourceTensor>);

#[derive(Debug, PartialEq, Eq)]
struct SourceTensor {
    tensor: NumericTensor,
    kind: super::SourceType,
}

impl TensorValue {
    pub fn new(tensor: NumericTensor) -> Self {
        let kind = super::SourceType::tensor(tensor.shape()).expect("checked tensor shape");
        Self(std::sync::Arc::new(SourceTensor { tensor, kind }))
    }

    pub fn tensor(&self) -> &NumericTensor {
        &self.0.tensor
    }

    pub fn kind(&self) -> &super::SourceType {
        &self.0.kind
    }

    pub(crate) fn work(&self) -> u64 {
        16 + 8 * self.tensor().rank() as u64 + 32 * self.tensor().len() as u64
    }

    pub(crate) fn capture_bytes(&self) -> usize {
        16 + 8 * self.tensor().rank() + 8 * self.tensor().len()
    }
}

impl std::fmt::Display for TensorValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ", self.kind())?;
        std::fmt::Display::fmt(self.tensor().as_vector(), f)
    }
}

#[cfg(test)]
mod source_tests {
    use super::*;

    #[test]
    fn retire_source_tensor_while_only_its_visible_slice_survives() {
        let tensor = NumericTensor::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let value = TensorValue::new(tensor);
        let outer = std::sync::Arc::downgrade(&value.0);
        let original = std::sync::Arc::downgrade(&value.tensor().as_vector().storage);
        let row = TensorValue::new(value.tensor().slice_first(1).unwrap());
        drop(value);
        assert!(outer.upgrade().is_none());
        assert!(original.upgrade().is_some());
        assert_eq!(row.tensor().as_vector().to_string(), "[3.0, 4.0]");
        drop(row);
        assert!(original.upgrade().is_none());
    }
}
