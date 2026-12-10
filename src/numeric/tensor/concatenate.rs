use super::{buffer, charge, finish, shape_error, TensorLimits};
use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
    value::{tensor_element_count, NumericTensor, MAX_TENSOR_RANK},
};

pub(crate) fn concatenate_shape(
    left: &[usize],
    right: &[usize],
    axis: usize,
    output: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    if left.len() != right.len() {
        return Err(shape_error("tensor concatenation requires equal ranks"));
    }
    if left.len() > MAX_TENSOR_RANK {
        return Err(shape_error("tensor concatenation exceeds the rank limit"));
    }
    if axis >= left.len() {
        return Err(shape_error(
            "tensor concatenation axis is outside the input rank",
        ));
    }
    if left
        .iter()
        .zip(right)
        .enumerate()
        .any(|(index, (a, b))| index != axis && a != b)
    {
        return Err(shape_error(
            "tensor concatenation requires matching non-join axes",
        ));
    }
    output[..left.len()].copy_from_slice(left);
    output[axis] = left[axis]
        .checked_add(right[axis])
        .ok_or_else(|| shape_error("concatenated tensor axis overflows"))?;
    tensor_element_count(&output[..left.len()])
        .ok_or_else(|| shape_error("concatenated tensor exceeds axis or cell limits"))
}

/// Join equal-rank row-major tensors along one axis. If both inputs
/// contribute cells, the kernel charges one work unit per copied cell
/// and materializes the output. Empty inputs can reuse the other buffer.
pub fn concatenate(
    left: &NumericTensor,
    right: &NumericTensor,
    axis: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    concatenate_with_budget(left, right, axis, &mut limits.budget())
}

pub(crate) fn concatenate_with_budget(
    left: &NumericTensor,
    right: &NumericTensor,
    axis: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let mut dimensions = [0; MAX_TENSOR_RANK];
    let cells = concatenate_shape(left.shape(), right.shape(), axis, &mut dimensions)?;
    let shape = &dimensions[..left.rank()];
    if left.is_empty() || right.is_empty() {
        let input = if left.is_empty() { right } else { left };
        return Ok(input.reshape(shape).expect("validated concatenation shape"));
    }

    let (left_block, right_block) = blocks(left.shape(), right.shape(), axis);
    charge(budget, cells, 1)?;
    let mut output = buffer(cells, budget, Span::default())?;
    for (a, b) in left
        .cells()
        .chunks_exact(left_block)
        .zip(right.cells().chunks_exact(right_block))
    {
        output.extend_from_slice(a);
        output.extend_from_slice(b);
    }
    finish(output, shape)
}

/// Split the upstream gradient into the shapes of the forward operands.
/// Contiguous parts are immutable views. Other splits charge one work unit
/// and one element of output payload per copied cell.
pub fn concatenate_backward(
    left_shape: &[usize],
    right_shape: &[usize],
    axis: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    concatenate_backward_with_budget(
        left_shape,
        right_shape,
        axis,
        upstream,
        &mut limits.budget(),
    )
}

pub(crate) fn concatenate_backward_with_budget(
    left_shape: &[usize],
    right_shape: &[usize],
    axis: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let mut dimensions = [0; MAX_TENSOR_RANK];
    let cells = concatenate_shape(left_shape, right_shape, axis, &mut dimensions)?;
    if &dimensions[..left_shape.len()] != upstream.shape() {
        return Err(shape_error(
            "tensor concatenation gradient shape does not match the output",
        ));
    }
    let left_count = tensor_element_count(left_shape).expect("validated left extent");
    let right_count = cells - left_count;
    if left_count == 0 || right_count == 0 || left_shape[..axis].iter().all(|&size| size == 1) {
        return Ok((
            window(upstream, 0, left_count, left_shape),
            window(upstream, left_count, right_count, right_shape),
        ));
    }

    let (left_block, right_block) = blocks(left_shape, right_shape, axis);
    charge(budget, cells, 1)?;
    let mut left = buffer(left_count, budget, Span::default())?;
    let mut right = buffer(right_count, budget, Span::default())?;
    for row in upstream.cells().chunks_exact(left_block + right_block) {
        let (a, b) = row.split_at(left_block);
        left.extend_from_slice(a);
        right.extend_from_slice(b);
    }
    Ok((finish(left, left_shape)?, finish(right, right_shape)?))
}

fn blocks(left: &[usize], right: &[usize], axis: usize) -> (usize, usize) {
    // Only called when the validated output is nonempty. The product of
    // any suffix is then bounded by the total number of output elements.
    let stride: usize = left[axis + 1..].iter().product();
    (left[axis] * stride, right[axis] * stride)
}

fn window(tensor: &NumericTensor, start: usize, len: usize, shape: &[usize]) -> NumericTensor {
    let cells = tensor
        .as_vector()
        .window(start, len)
        .expect("validated gradient range");
    NumericTensor::from_vector(cells, shape).expect("validated gradient shape")
}

pub(crate) fn stack_shape(
    left: &[usize],
    right: &[usize],
    axis: usize,
    output: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    if left != right {
        return Err(shape_error(
            "stacked tensors must have the same input shape",
        ));
    }
    if left.len() >= MAX_TENSOR_RANK || axis > left.len() {
        return Err(shape_error(
            "stacked tensor axis or resulting rank is out of bounds",
        ));
    }
    output[..axis].copy_from_slice(&left[..axis]);
    output[axis] = 2;
    output[axis + 1..left.len() + 1].copy_from_slice(&left[axis..]);
    let rank = left.len() + 1;
    tensor_element_count(&output[..rank])
        .ok_or_else(|| shape_error("stacked tensor exceeds axis or cell limits"))?;
    Ok(rank)
}

/// Insert a new axis with two entries, one for each input. Unlike
/// concatenation, stacking grows the rank, and can stack scalar tensors.
pub fn stack_pair(
    left: &NumericTensor,
    right: &NumericTensor,
    axis: usize,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    stack_pair_with_budget(left, right, axis, &mut limits.budget())
}

pub(crate) fn stack_pair_with_budget(
    left: &NumericTensor,
    right: &NumericTensor,
    axis: usize,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let mut dimensions = [0; MAX_TENSOR_RANK];
    let rank = stack_shape(left.shape(), right.shape(), axis, &mut dimensions)?;
    dimensions[axis] = 1;
    let expanded = &dimensions[..rank];
    let left = left
        .reshape(expanded)
        .expect("validated singleton insertion");
    let right = right
        .reshape(expanded)
        .expect("validated singleton insertion");
    concatenate_with_budget(&left, &right, axis, budget)
}

/// Split the derivative across the inserted axis and remove that axis
/// from both returned tensors. Any contiguous split remains a view.
pub fn stack_pair_backward(
    original: &[usize],
    axis: usize,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    stack_pair_backward_with_budget(original, axis, upstream, &mut limits.budget())
}

pub(crate) fn stack_pair_backward_with_budget(
    original: &[usize],
    axis: usize,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let mut dimensions = [0; MAX_TENSOR_RANK];
    let rank = stack_shape(original, original, axis, &mut dimensions)?;
    if upstream.shape() != &dimensions[..rank] {
        return Err(shape_error(
            "stack gradient must have the exact forward output shape",
        ));
    }
    dimensions[axis] = 1;
    let expanded = &dimensions[..rank];
    let (left, right) =
        concatenate_backward_with_budget(expanded, expanded, axis, upstream, budget)?;
    Ok((
        left.reshape(original).expect("validated singleton removal"),
        right
            .reshape(original)
            .expect("validated singleton removal"),
    ))
}
