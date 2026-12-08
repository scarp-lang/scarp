//! Differentiable tensor shape transforms with bounded materialization.
//!
//! The operations in this module preserve Scarp's immutable tensor model. They
//! allocate only their final output, validate shape arithmetic before charging
//! payload, and expose explicit reverse-mode kernels so source autodiff can use
//! them without constructing dense Jacobians.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, length_error},
    value::{finite_number, NumericTensor, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
};

use super::{exact_sum::sum_with_overflow_fallback, finish, TensorLimits};

fn shape_error(message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn checked_shape(shape: &[usize]) -> Result<usize, Diagnostic> {
    crate::value::tensor_element_count(shape).ok_or_else(|| length_error(Span::default()))
}

fn checked_axis(shape: &[usize], axis: usize) -> Result<(), Diagnostic> {
    if axis >= shape.len() {
        Err(shape_error(
            "tensor shape transform axis is outside the input rank",
        ))
    } else {
        Ok(())
    }
}

fn product(shape: &[usize]) -> usize {
    shape.iter().copied().product()
}

fn charge_work(budget: &mut Budget, count: usize, per_cell: u64) -> Result<(), Diagnostic> {
    let work = (count as u64).checked_mul(per_cell).ok_or_else(|| {
        Diagnostic::new(
            DiagnosticKind::ExecutionLimit,
            Span::default(),
            "tensor shape-transform work overflow",
        )
    })?;
    budget.charge(work, Span::default())
}

/// Derive the shape produced by padding one axis.
///
/// The axis length is increased by `before + after`. Every axis and the total
/// cell count remain subject to the normal bounded tensor limits.
pub(crate) fn pad_axis_shape(
    input: &[usize],
    axis: usize,
    before: usize,
    after: usize,
    output: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    checked_axis(input, axis)?;
    output[..input.len()].copy_from_slice(input);
    let extent = input[axis]
        .checked_add(before)
        .and_then(|n| n.checked_add(after))
        .filter(|&n| n <= MAX_VECTOR_LENGTH)
        .ok_or_else(|| shape_error("tensor padded axis exceeds its bounded extent"))?;
    output[axis] = extent;
    checked_shape(&output[..input.len()])?;
    Ok(input.len())
}

/// Pad one axis with a finite scalar value.
///
/// Positive `before` cells are inserted before the visible input interval and
/// positive `after` cells after it. The original tensor is never modified.
pub fn pad_axis(
    input: &NumericTensor,
    axis: usize,
    before: usize,
    after: usize,
    value: f64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    pad_axis_with_budget(input, axis, before, after, value, &mut limits.budget())
}

pub(crate) fn pad_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    before: usize,
    after: usize,
    value: f64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = pad_axis_shape(input.shape(), axis, before, after, &mut shape)?;
    let shape = &shape[..rank];
    let count = checked_shape(shape)?;
    let span = Span::default();
    let fill = finite_number(value, span)?;

    if before == 0 && after == 0 {
        budget.charge(1, span)?;
        return Ok(input.clone());
    }

    charge_work(budget, count, 2)?;
    let mut output = buffer(count, budget, span)?;
    if count == 0 {
        return finish(output, shape);
    }

    let inner = product(&input.shape()[axis + 1..]);
    let outer = product(&input.shape()[..axis]);
    let source_block = input.shape()[axis] * inner;
    let before_block = before * inner;
    let after_block = after * inner;
    for group in 0..outer {
        output.resize(output.len() + before_block, fill);
        let start = group * source_block;
        output.extend_from_slice(&input.cells()[start..start + source_block]);
        output.resize(output.len() + after_block, fill);
    }
    finish(output, shape)
}

/// Reverse one `pad_axis` operation by selecting exactly the original interval.
///
/// The fill value has no gradient because it is a scalar configuration input,
/// not a tensor parameter in this kernel. The returned tensor matches
/// `original_shape` exactly. A single contiguous nonempty crop shares the
/// upstream storage; a split crop materializes the retained blocks.
pub fn pad_axis_backward(
    original_shape: &[usize],
    axis: usize,
    before: usize,
    after: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    pad_axis_backward_with_budget(
        original_shape,
        axis,
        before,
        after,
        upstream,
        &mut limits.budget(),
    )
}

pub(crate) fn pad_axis_backward_with_budget(
    original_shape: &[usize],
    axis: usize,
    before: usize,
    after: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    checked_shape(original_shape)?;
    let mut expected = [0; MAX_TENSOR_RANK];
    let rank = pad_axis_shape(original_shape, axis, before, after, &mut expected)?;
    if upstream.shape() != &expected[..rank] {
        return Err(shape_error(
            "tensor pad backward requires the exact padded output shape",
        ));
    }
    let count = checked_shape(original_shape)?;
    let span = Span::default();
    if before == 0 && after == 0 {
        budget.charge(1, span)?;
        return Ok(upstream.clone());
    }
    if count == 0 {
        return finish(Vec::new(), original_shape);
    }

    // The output shape is nonempty, so its prefix and suffix products
    // are bounded. One prefix block gives one contiguous visible crop.
    let inner = product(&original_shape[axis + 1..]);
    let outer = product(&original_shape[..axis]);
    let offset = before * inner;
    if outer == 1 {
        budget.charge(1, span)?;
        let view = upstream
            .as_vector()
            .window(offset, count)
            .expect("validated contiguous pad gradient");
        return Ok(
            NumericTensor::from_vector(view, original_shape).expect("validated pad gradient shape")
        );
    }
    charge_work(budget, count, 2)?;
    let mut output = buffer(count, budget, span)?;
    let source_axis = expected[axis];
    let source_block = source_axis * inner;
    let copied_block = original_shape[axis] * inner;
    for group in 0..outer {
        let start = group * source_block + offset;
        output.extend_from_slice(&upstream.cells()[start..start + copied_block]);
    }
    finish(output, original_shape)
}

/// Derive the shape produced by repeating each slice on one axis.
pub(crate) fn repeat_axis_shape(
    input: &[usize],
    axis: usize,
    repeats: usize,
    output: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    checked_axis(input, axis)?;
    output[..input.len()].copy_from_slice(input);
    let extent = input[axis]
        .checked_mul(repeats)
        .filter(|&n| n <= MAX_VECTOR_LENGTH)
        .ok_or_else(|| shape_error("tensor repeated axis exceeds its bounded extent"))?;
    output[axis] = extent;
    checked_shape(&output[..input.len()])?;
    Ok(input.len())
}

/// Repeat each input slice `repeats` times along one axis.
///
/// For a vector `[a, b]`, `repeat_axis(..., 0, 3)` produces
/// `[a, a, a, b, b, b]`. A repeat count of zero yields an empty target axis.
pub fn repeat_axis(
    input: &NumericTensor,
    axis: usize,
    repeats: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    repeat_axis_with_budget(input, axis, repeats, &mut limits.budget())
}

pub(crate) fn repeat_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    repeats: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = repeat_axis_shape(input.shape(), axis, repeats, &mut shape)?;
    let shape = &shape[..rank];
    let count = checked_shape(shape)?;
    let span = Span::default();

    if repeats == 1 {
        budget.charge(1, span)?;
        return Ok(input.clone());
    }

    charge_work(budget, count, 2)?;
    let mut output = buffer(count, budget, span)?;
    if count == 0 {
        return finish(output, shape);
    }

    let inner = product(&input.shape()[axis + 1..]);
    if input.len() == 1 {
        output.resize(count, input.cells()[0]);
    } else if inner == 1 {
        for &value in input.cells() {
            output.resize(output.len() + repeats, value);
        }
    } else {
        for slice in input.cells().chunks_exact(inner) {
            for _ in 0..repeats {
                output.extend_from_slice(slice);
            }
        }
    }
    finish(output, shape)
}

/// Sum the cotangents of repeated slices back into the original axis.
pub fn repeat_axis_backward(
    original_shape: &[usize],
    axis: usize,
    repeats: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    repeat_axis_backward_with_budget(
        original_shape,
        axis,
        repeats,
        upstream,
        &mut limits.budget(),
    )
}

pub(crate) fn repeat_axis_backward_with_budget(
    original_shape: &[usize],
    axis: usize,
    repeats: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    checked_shape(original_shape)?;
    let mut expected = [0; MAX_TENSOR_RANK];
    let rank = repeat_axis_shape(original_shape, axis, repeats, &mut expected)?;
    if upstream.shape() != &expected[..rank] {
        return Err(shape_error(
            "tensor repeat backward requires the exact repeated output shape",
        ));
    }
    let count = checked_shape(original_shape)?;
    let span = Span::default();
    if repeats == 1 {
        budget.charge(1, span)?;
        return Ok(upstream.clone());
    }
    if repeats == 0 {
        // The forward output is independent of every original cell. Materialize
        // an explicit zero gradient matching the input shape.
        charge_work(budget, count, 1)?;
        let mut output = buffer(count, budget, span)?;
        output.resize(count, finite_number(0.0, span)?);
        return finish(output, original_shape);
    }

    // Each returned cell accumulates exactly `repeats` cotangent cells.
    let per_cell = (repeats as u64).checked_add(2).ok_or_else(|| {
        Diagnostic::new(
            DiagnosticKind::ExecutionLimit,
            span,
            "tensor repeat backward work overflow",
        )
    })?;
    charge_work(budget, count, per_cell)?;
    let mut output = buffer(count, budget, span)?;
    if count == 0 {
        return finish(output, original_shape);
    }

    let inner = product(&original_shape[axis + 1..]);
    let outer = product(&original_shape[..axis]);
    let extent = original_shape[axis];
    let repeated_extent = extent * repeats;
    let repeated_block = repeated_extent * inner;
    for group in 0..outer {
        let group_start = group * repeated_block;
        for index in 0..extent {
            for inner_index in 0..inner {
                let terms = (0..repeats).map(|copy| {
                    let repeated = index * repeats + copy;
                    let offset = group_start + repeated * inner + inner_index;
                    upstream.cells()[offset].get()
                });
                output.push(sum_with_overflow_fallback(terms, budget, span)?);
            }
        }
    }
    finish(output, original_shape)
}

fn normalize_shift(shift: i64, extent: usize) -> usize {
    if extent == 0 {
        return 0;
    }
    shift.rem_euclid(extent as i64) as usize
}

fn roll_axis_by_normalized_with_budget(
    input: &NumericTensor,
    axis: usize,
    shift: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    checked_axis(input.shape(), axis)?;
    let extent = input.shape()[axis];
    let span = Span::default();
    if input.is_empty() || extent <= 1 || shift == 0 {
        budget.charge(1, span)?;
        return Ok(input.clone());
    }
    charge_work(budget, input.len(), 2)?;
    let mut output = buffer(input.len(), budget, span)?;
    let inner = product(&input.shape()[axis + 1..]);
    let block = extent * inner;
    // Each outer slab consists of whole axis slices. Rotate it as two
    // contiguous ranges instead of finding the source for every slice.
    let split = (extent - shift) * inner;
    for slab in input.cells().chunks_exact(block) {
        let (before, after) = slab.split_at(split);
        output.extend_from_slice(after);
        output.extend_from_slice(before);
    }
    finish(output, input.shape())
}

/// Cyclically roll one axis. Positive shifts move values toward larger indices.
pub fn roll_axis(
    input: &NumericTensor,
    axis: usize,
    shift: i64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    roll_axis_with_budget(input, axis, shift, &mut limits.budget())
}

pub(crate) fn roll_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    shift: i64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    checked_axis(input.shape(), axis)?;
    let normalized = normalize_shift(shift, input.shape()[axis]);
    roll_axis_by_normalized_with_budget(input, axis, normalized, budget)
}

/// Reverse a roll by applying its modular inverse shift.
pub fn roll_axis_backward(
    original_shape: &[usize],
    axis: usize,
    shift: i64,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    roll_axis_backward_with_budget(original_shape, axis, shift, upstream, &mut limits.budget())
}

pub(crate) fn roll_axis_backward_with_budget(
    original_shape: &[usize],
    axis: usize,
    shift: i64,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    checked_shape(original_shape)?;
    checked_axis(original_shape, axis)?;
    if upstream.shape() != original_shape {
        return Err(shape_error(
            "tensor roll backward requires the exact original tensor shape",
        ));
    }
    let extent = original_shape[axis];
    let forward = normalize_shift(shift, extent);
    let inverse = if forward == 0 { 0 } else { extent - forward };
    roll_axis_by_normalized_with_budget(upstream, axis, inverse, budget)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: TensorLimits = TensorLimits {
        max_steps: 1_000_000,
        max_vector_bytes: 1_000_000,
    };

    fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
        NumericTensor::new(values, shape).unwrap()
    }

    #[test]
    fn vector_padding_and_backward_are_exact() {
        let input = t(&[1.0, 2.0, 3.0], &[3]);
        let padded = pad_axis(&input, 0, 2, 1, -1.0, LIMITS).unwrap();
        assert_eq!(padded, t(&[-1.0, -1.0, 1.0, 2.0, 3.0, -1.0], &[6]));
        let upstream = t(&[10.0, 20.0, 1.0, 2.0, 3.0, 30.0], &[6]);
        assert_eq!(
            pad_axis_backward(&[3], 0, 2, 1, &upstream, LIMITS).unwrap(),
            t(&[1.0, 2.0, 3.0], &[3])
        );
    }

    #[test]
    fn repeat_backward_accumulates_duplicate_cotangents() {
        let input = t(&[1.0, 2.0], &[2]);
        assert_eq!(
            repeat_axis(&input, 0, 3, LIMITS).unwrap(),
            t(&[1.0, 1.0, 1.0, 2.0, 2.0, 2.0], &[6])
        );
        let upstream = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]);
        assert_eq!(
            repeat_axis_backward(&[2], 0, 3, &upstream, LIMITS).unwrap(),
            t(&[6.0, 15.0], &[2])
        );
    }

    #[test]
    fn roll_is_inverted_without_negating_i64_min() {
        let input = t(&[1.0, 2.0, 3.0, 4.0], &[4]);
        let rolled = roll_axis(&input, 0, i64::MIN, LIMITS).unwrap();
        let restored = roll_axis_backward(&[4], 0, i64::MIN, &rolled, LIMITS).unwrap();
        assert_eq!(restored, input);
    }
}
