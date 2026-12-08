//! Explicitly budgeted host tensor arithmetic.
//!
//! Host calls and source evaluation share the same budgeted kernels.

mod advanced_math;
pub mod attention;
mod axis;
pub mod classification;
mod concatenate;
mod convolution;
pub mod embedding;
mod exact_sum;
pub mod layout;
pub mod linear;
mod loss;
pub mod normalization;
pub mod pairwise;
pub mod reduction_ext;
pub mod resample;
pub mod segment;
mod shape_ops;
mod variance;

pub use axis::{
    cumulative_sum_axis, cumulative_sum_axis_backward, log_softmax_axis, log_softmax_axis_backward,
    logsumexp_axis, logsumexp_axis_backward, mean_axis, mean_axis_backward, normalize_axis,
    normalize_axis_backward, permute_axes, permute_axes_backward, reverse_axis, rms_axis,
    rms_axis_backward, slice_axis, slice_axis_backward, softmax_axis, softmax_axis_backward,
    variance_axis, variance_axis_backward,
};
pub(crate) use axis::{
    cumulative_sum_axis_backward_with_budget, cumulative_sum_axis_with_budget,
    log_softmax_axis_backward_with_budget, log_softmax_axis_with_budget,
    logsumexp_axis_backward_with_budget, logsumexp_axis_with_budget,
    mean_axis_backward_with_budget, mean_axis_with_budget, normalize_axis_backward_with_budget,
    normalize_axis_with_budget, permute_axes_backward_with_budget, permute_axes_with_budget,
    permute_shape, reverse_axis_backward_with_budget, reverse_axis_with_budget,
    rms_axis_backward_with_budget, rms_axis_with_budget, slice_axis_backward_with_budget,
    slice_axis_with_budget, slice_shape, softmax_axis_backward_with_budget,
    softmax_axis_with_budget, variance_axis_backward_with_budget, variance_axis_with_budget,
};

pub use advanced_math::{math_unary, math_unary_backward, TensorMathUnary};
pub(crate) use advanced_math::{math_unary_backward_with_budget, math_unary_with_budget};
pub use concatenate::{concatenate, concatenate_backward};
pub(crate) use concatenate::{
    concatenate_backward_with_budget, concatenate_shape, concatenate_with_budget,
};
pub use convolution::{
    avg_pool1d, avg_pool1d_backward, avg_pool2d, avg_pool2d_backward, conv1d, conv1d_backward,
    conv2d, conv2d_backward, conv_transpose1d, max_pool1d, max_pool1d_backward, max_pool2d,
    max_pool2d_backward,
};
pub(crate) use convolution::{
    avg_pool1d_backward_with_budget, avg_pool1d_with_budget, avg_pool2d_backward_with_budget,
    avg_pool2d_with_budget, conv1d_backward_with_budget, conv1d_shape, conv1d_with_budget,
    conv2d_backward_with_budget, conv2d_shape, conv2d_with_budget, conv_transpose1d_with_budget,
    max_pool1d_backward_with_budget, max_pool1d_with_budget, max_pool2d_backward_with_budget,
    max_pool2d_with_budget,
};
pub use loss::{loss_binary, loss_binary_backward, TensorLoss};
pub(crate) use loss::{loss_binary_backward_with_budget, loss_binary_with_budget};
pub use shape_ops::{
    pad_axis, pad_axis_backward, repeat_axis, repeat_axis_backward, roll_axis, roll_axis_backward,
};
pub(crate) use shape_ops::{
    pad_axis_backward_with_budget, pad_axis_shape, pad_axis_with_budget,
    repeat_axis_backward_with_budget, repeat_axis_shape, repeat_axis_with_budget,
    roll_axis_backward_with_budget, roll_axis_with_budget,
};

use super::{buffer, compensated, domain, length_error};
use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    value::{finite_number, NumericTensor, NumericVector, MAX_TENSOR_RANK, MAX_VECTOR_LENGTH},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorBinary {
    Add,
    Subtract,
    Multiply,
    Divide,
}

/// Work and logical output-buffer limits for a single host call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorLimits {
    pub max_steps: u64,
    pub max_vector_bytes: usize,
}

impl TensorLimits {
    fn budget(self) -> Budget {
        Budget::new(self.max_steps).with_vector_bytes(self.max_vector_bytes)
    }
}

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn count(shape: &[usize]) -> Result<usize, Diagnostic> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |n, &d| {
            n.checked_mul(d).filter(|&v| v <= MAX_VECTOR_LENGTH)
        })
        .ok_or_else(|| length_error(Span::default()))
}

/// Right-aligned broadcasting: equal axes or a singleton can combine.
/// In particular, zero and one combine to zero, not one.
fn broadcast(left: &[usize], right: &[usize], output: &mut [usize]) -> Result<(), Diagnostic> {
    let rank = output.len();
    for (axis, extent) in output.iter_mut().enumerate() {
        let l = axis.checked_sub(rank - left.len()).map_or(1, |i| left[i]);
        let r = axis.checked_sub(rank - right.len()).map_or(1, |i| right[i]);
        *extent = match (l, r) {
            (a, b) if a == b => a,
            (1, b) => b,
            (a, 1) => a,
            _ => return Err(shape_error("incompatible tensor broadcast dimensions")),
        };
    }
    Ok(())
}

pub(crate) fn broadcast_shape(
    left: &[usize],
    right: &[usize],
    output: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    let rank = left.len().max(right.len());
    broadcast(left, right, &mut output[..rank])?;
    Ok(rank)
}

fn decode(mut flat: usize, shape: &[usize], coordinates: &mut [usize]) {
    for (axis, &extent) in shape.iter().enumerate().rev() {
        coordinates[axis] = flat % extent;
        flat /= extent;
    }
}

/// The input shape is a suffix of the output rank; singleton axes select zero.
fn projected_offset(shape: &[usize], coordinates: &[usize]) -> usize {
    let suffix = &coordinates[coordinates.len() - shape.len()..];
    shape.iter().zip(suffix).fold(0, |offset, (&axis, &index)| {
        offset * axis + if axis == 1 { 0 } else { index }
    })
}

pub(crate) fn finish(
    values: Vec<crate::value::FiniteFloat>,
    shape: &[usize],
) -> Result<NumericTensor, Diagnostic> {
    NumericVector::from_finite(values)
        .and_then(|v| NumericTensor::from_vector(v, shape))
        .ok_or_else(|| length_error(Span::default()))
}

fn charge(budget: &mut Budget, output_count: usize, per_cell: u64) -> Result<(), Diagnostic> {
    let span = Span::default();
    let work = (output_count as u64).checked_mul(per_cell).ok_or_else(|| {
        Diagnostic::new(DiagnosticKind::ExecutionLimit, span, "tensor work overflow")
    })?;
    budget.charge(work, span)
}

/// Apply finite elementwise arithmetic with right-aligned broadcasting.
/// Work charges one unit per output plus coordinate projection for both inputs.
pub fn binary(
    operation: TensorBinary,
    left: &NumericTensor,
    right: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    binary_with_budget(operation, left, right, &mut limits.budget())
}

pub(crate) fn binary_with_budget(
    operation: TensorBinary,
    left: &NumericTensor,
    right: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = broadcast_shape(left.shape(), right.shape(), &mut shape)?;
    let shape = &shape[..rank];
    let count = count(shape)?;
    let span = Span::default();
    charge(
        budget,
        count,
        (1 + rank + left.rank() + right.rank()) as u64,
    )?;
    let mut output = buffer(count, budget, span)?;
    let mut coordinates = [0; MAX_TENSOR_RANK];
    let coordinates = &mut coordinates[..rank];
    for flat in 0..count {
        decode(flat, shape, coordinates);
        let a = left.cells()[projected_offset(left.shape(), coordinates)].get();
        let b = right.cells()[projected_offset(right.shape(), coordinates)].get();
        let value = match operation {
            TensorBinary::Add => a + b,
            TensorBinary::Subtract => a - b,
            TensorBinary::Multiply => a * b,
            TensorBinary::Divide => {
                if b == 0.0 {
                    return Err(domain(span, "tensor division by zero"));
                }
                a / b
            }
        };
        output.push(finite_number(value, span)?);
    }
    finish(output, shape)
}

pub(crate) fn matmul_shape(
    left: &[usize],
    right: &[usize],
    shape: &mut [usize; MAX_TENSOR_RANK],
) -> Result<usize, Diagnostic> {
    if left.len() < 2 || right.len() < 2 {
        return Err(shape_error("tensor matmul requires rank at least two"));
    }
    let lrank = left.len() - 2;
    let rrank = right.len() - 2;
    let batch_rank = lrank.max(rrank);
    if left[lrank + 1] != right[rrank] {
        return Err(shape_error("tensor matmul inner dimensions must match"));
    }
    broadcast(&left[..lrank], &right[..rrank], &mut shape[..batch_rank])?;
    shape[batch_rank] = left[lrank];
    shape[batch_rank + 1] = right[rrank + 1];
    Ok(batch_rank + 2)
}

/// Rank-two or batched matrix multiplication, broadcasting leading axes.
/// The final two axes are matrix rows and columns. Rank-one promotion is
/// deliberately excluded. Zero inner dimensions produce explicit zeros.
pub fn matmul(
    left: &NumericTensor,
    right: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    matmul_with_budget(left, right, &mut limits.budget())
}

pub(crate) fn matmul_with_budget(
    left: &NumericTensor,
    right: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = matmul_shape(left.shape(), right.shape(), &mut shape)?;
    let shape = &shape[..rank];
    let lrank = left.rank() - 2;
    let rrank = right.rank() - 2;
    let batch_rank = rank - 2;
    let lshape = left.shape();
    let rshape = right.shape();
    let rows = shape[batch_rank];
    let inner = lshape[lrank + 1];
    let columns = shape[batch_rank + 1];
    let count = count(shape)?;
    let span = Span::default();
    let per_cell = (1 + batch_rank + lrank + rrank) as u64 + 2 * inner as u64;
    charge(budget, count, per_cell)?;
    let mut output = buffer(count, budget, span)?;
    if count == 0 {
        return finish(output, shape);
    }
    let mut coordinates = [0; MAX_TENSOR_RANK];
    let coordinates = &mut coordinates[..batch_rank];
    let matrix_cells = rows * columns;
    for flat in 0..count {
        let batch = flat / matrix_cells;
        let row = (flat % matrix_cells) / columns;
        let column = flat % columns;
        if inner == 0 {
            output.push(finite_number(0.0, span)?);
            continue;
        }
        decode(batch, &shape[..batch_rank], coordinates);
        let lbase = projected_offset(&lshape[..lrank], coordinates) * rows * inner;
        let rbase = projected_offset(&rshape[..rrank], coordinates) * inner * columns;
        let inputs = || {
            (0..inner).map(|k| {
                let a = left.cells()[lbase + row * inner + k].get();
                let b = right.cells()[rbase + k * columns + column].get();
                (a, b)
            })
        };
        let terms =
            inputs().map(|(a, b)| finite_number(a * b, span).map(crate::value::FiniteFloat::get));
        let cell = match compensated(terms, span) {
            Ok(value) => value,
            // An overflowing product or partial sum need not imply an
            // overflowing final dot. Replay only this exceptional cell.
            Err(_) => linear::exact_products::dot_terms(inputs(), budget)?,
        };
        output.push(finite_number(cell, span)?);
    }
    finish(output, shape)
}

/// Exchange the final two axes using the checked tensor storage permutation.
pub(crate) fn transpose_with_budget(
    input: &NumericTensor,
    budget: &mut Budget,
    span: Span,
) -> Result<NumericTensor, Diagnostic> {
    let rank = input.rank();
    if rank < 2 {
        return Err(shape_error("tensor transpose requires at least two axes"));
    }
    let mut axes: [usize; MAX_TENSOR_RANK] = std::array::from_fn(|i| i);
    axes.swap(rank - 2, rank - 1);
    budget.charge(input.len() as u64 * (1 + 2 * rank as u64), span)?;
    if !input.permutation_reuses_storage(&axes[..rank]) {
        budget.charge_vector_allocation(input.len() * std::mem::size_of::<f64>(), span)?;
    }
    input.permute(&axes[..rank]).ok_or_else(|| {
        Diagnostic::new(
            DiagnosticKind::VectorAllocation,
            span,
            "cannot reserve tensor transpose",
        )
    })
}

/// Sum broadcasted axes back to a compatible, right-aligned target shape.
///
/// This is the reverse of broadcasting a target-shaped value to the input
/// shape. Missing leading axes and singleton target axes are summed, including
/// an empty reduced axis (whose sum is zero). It is useful for accumulating
/// gradients for shared bias and other broadcast parameters.
pub fn sum_to_shape(
    input: &NumericTensor,
    target: &[usize],
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    sum_to_shape_with_budget(input, target, &mut limits.budget())
}

pub(crate) fn sum_to_shape_with_budget(
    input: &NumericTensor,
    target: &[usize],
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let rank = input.rank();
    if target.len() > rank || target.iter().any(|&n| n > MAX_VECTOR_LENGTH) {
        return Err(shape_error(
            "tensor reduction target rank or axis exceeds its bound",
        ));
    }
    let source = input.shape();
    let leading = rank - target.len();
    let mut reduced_axes = [0; MAX_TENSOR_RANK];
    let mut reduced_shape = [0; MAX_TENSOR_RANK];
    let mut reduced_rank = 0;
    for (axis, &extent) in source.iter().enumerate() {
        let dest = axis.checked_sub(leading).map_or(1, |i| target[i]);
        if dest != extent && dest != 1 {
            return Err(shape_error(
                "tensor reduction target cannot broadcast to input",
            ));
        }
        if axis < leading || dest != extent {
            reduced_axes[reduced_rank] = axis;
            reduced_shape[reduced_rank] = extent;
            reduced_rank += 1;
        }
    }
    let output_count = count(target)?;
    let span = Span::default();
    // Charge even explicit zeros and coordinate decoding. Input and output
    // counts are independently bounded; all work is prepaid before allocation.
    let per_output = (1 + rank + target.len()) as u64;
    let per_term = (1 + rank + reduced_rank) as u64;
    charge(budget, output_count, per_output)?;
    charge(budget, input.len(), per_term)?;
    let mut output = buffer(output_count, budget, span)?;
    if output_count == 0 {
        return finish(output, target);
    }
    if input.is_empty() {
        output.resize(output_count, finite_number(0.0, span)?);
        return finish(output, target);
    }

    // Both counts are nonzero and the target is broadcast-compatible, so
    // every output receives exactly this many input terms.
    let terms_per_output = input.len() / output_count;
    let reduced_shape = &reduced_shape[..reduced_rank];
    for flat in 0..output_count {
        let mut fixed = [0; MAX_TENSOR_RANK];
        decode(flat, target, &mut fixed[leading..rank]);
        let values = || {
            let mut source_coordinates = fixed;
            let mut reduced_coordinates = [0; MAX_TENSOR_RANK];
            (0..terms_per_output).map(move |term| {
                // Own the scratch arrays so a fresh replay never depends on
                // how far the ordinary compensated scan progressed.
                decode(
                    term,
                    reduced_shape,
                    &mut reduced_coordinates[..reduced_rank],
                );
                for (i, &axis) in reduced_axes[..reduced_rank].iter().enumerate() {
                    source_coordinates[axis] = reduced_coordinates[i];
                }
                let offset = source
                    .iter()
                    .zip(&source_coordinates)
                    .fold(0usize, |offset, (&extent, &index)| offset * extent + index);
                input.cells()[offset].get()
            })
        };
        let total = match compensated(values().map(Ok), span) {
            Ok(total) => total,
            Err(_) => linear::exact_products::dot_terms(values().map(|term| (term, 1.0)), budget)?,
        };
        output.push(finite_number(total, span)?);
    }
    finish(output, target)
}

/// Sum one zero-based axis. Preserve it as a singleton when keep_dims is true.
pub fn sum_axis(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    sum_axis_with_budget(input, axis, keep_dims, &mut limits.budget())
}

pub(crate) fn sum_axis_with_budget(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    if axis >= input.rank() {
        return Err(shape_error(
            "tensor reduction axis is outside the input rank",
        ));
    }
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = input.rank();
    shape[..rank].copy_from_slice(input.shape());
    shape[axis] = 1;
    let result = sum_to_shape_with_budget(input, &shape[..rank], budget)?;
    if keep_dims {
        return Ok(result);
    }
    shape.copy_within(axis + 1..rank, axis);
    result
        .reshape(&shape[..rank - 1])
        .ok_or_else(|| length_error(Span::default()))
}

/// Fixed-size plan for the batch coordinates that broadcast to one input
/// batch. Non-singleton input axes are fixed; missing and singleton axes vary.
struct BatchGradientPlan<'a> {
    batch: &'a [usize],
    own: &'a [usize],
    varying_axes: [usize; MAX_TENSOR_RANK],
    varying_shape: [usize; MAX_TENSOR_RANK],
    varying_rank: usize,
    repeats: usize,
}

impl<'a> BatchGradientPlan<'a> {
    // Called only for nonempty forward output and nonempty input gradients.
    fn new(batch: &'a [usize], own: &'a [usize]) -> Self {
        let mut plan = Self {
            batch,
            own,
            varying_axes: [0; MAX_TENSOR_RANK],
            varying_shape: [0; MAX_TENSOR_RANK],
            varying_rank: 0,
            repeats: 1,
        };
        let leading = batch.len() - own.len();
        for (axis, &extent) in batch.iter().enumerate() {
            let own_extent = axis.checked_sub(leading).map_or(1, |i| own[i]);
            if own_extent == 1 && extent != 1 {
                plan.varying_axes[plan.varying_rank] = axis;
                plan.varying_shape[plan.varying_rank] = extent;
                plan.varying_rank += 1;
                // Nonempty forward output bounds the whole batch product.
                plan.repeats *= extent;
            }
        }
        plan
    }

    fn fixed_coordinates(&self, flat: usize, coordinates: &mut [usize]) {
        coordinates.fill(0);
        let leading = self.batch.len() - self.own.len();
        decode(flat, self.own, &mut coordinates[leading..]);
    }

    fn select_batch(&self, mut index: usize, coordinates: &mut [usize]) -> usize {
        for i in (0..self.varying_rank).rev() {
            let extent = self.varying_shape[i];
            coordinates[self.varying_axes[i]] = index % extent;
            index /= extent;
        }
        self.batch
            .iter()
            .zip(coordinates.iter())
            .fold(0, |flat, (&extent, &coordinate)| flat * extent + coordinate)
    }
}

struct MatmulGradient<'a> {
    left: &'a NumericTensor,
    right: &'a NumericTensor,
    upstream: &'a NumericTensor,
    batch: &'a [usize],
    rows: usize,
    inner: usize,
    columns: usize,
}

impl MatmulGradient<'_> {
    fn accumulate(
        &self,
        for_left: bool,
        output: &mut Vec<crate::value::FiniteFloat>,
        budget: &mut Budget,
    ) -> Result<(), Diagnostic> {
        let span = Span::default();
        let own = if for_left { self.left } else { self.right };
        if own.is_empty() {
            return Ok(());
        }
        if self.upstream.is_empty() {
            output.resize(own.len(), finite_number(0.0, span)?);
            return Ok(());
        }
        let (other, own_matrix, other_matrix, reduction) = if for_left {
            (
                self.right,
                self.rows * self.inner,
                self.inner * self.columns,
                self.columns,
            )
        } else {
            (
                self.left,
                self.inner * self.columns,
                self.rows * self.inner,
                self.rows,
            )
        };

        let own_batch = &own.shape()[..own.rank() - 2];
        let other_batch = &other.shape()[..other.rank() - 2];
        let plan = BatchGradientPlan::new(self.batch, own_batch);
        let mut coordinates = [0; MAX_TENSOR_RANK];
        let coordinates = &mut coordinates[..self.batch.len()];
        let output_matrix = self.rows * self.columns;
        for flat in 0..own.len() {
            plan.fixed_coordinates(flat / own_matrix, coordinates);
            let (row, k, column) = if for_left {
                ((flat % own_matrix) / self.inner, flat % self.inner, 0)
            } else {
                (0, (flat % own_matrix) / self.columns, flat % self.columns)
            };
            // Enumerate only matching broadcast batches, and visit their
            // reduction dimension in increasing order. No transpose or
            // broadcast-sized temporary is materialized.
            let count = plan.repeats * reduction;
            let pair = |term: usize, coordinates: &mut [usize]| {
                let batch = plan.select_batch(term / reduction, coordinates);
                let axis = term % reduction;
                let other_base = projected_offset(other_batch, coordinates) * other_matrix;
                let upstream_base = batch * output_matrix;
                let (g, value) = if for_left {
                    (
                        self.upstream.cells()[upstream_base + row * self.columns + axis],
                        other.cells()[other_base + k * self.columns + axis],
                    )
                } else {
                    (
                        self.upstream.cells()[upstream_base + axis * self.columns + column],
                        other.cells()[other_base + axis * self.inner + k],
                    )
                };
                (g.get(), value.get())
            };
            let ordinary = compensated(
                (0..count).map(|term| {
                    let (g, value) = pair(term, coordinates);
                    finite_number(g * value, span).map(crate::value::FiniteFloat::get)
                }),
                span,
            );
            let gradient = match ordinary {
                Ok(value) => value,
                Err(_) => {
                    // Reset the fixed coordinates and replay the identical
                    // broadcast slice; the existing exact accumulator adds
                    // no tensor storage and prepays its bounded work.
                    plan.fixed_coordinates(flat / own_matrix, coordinates);
                    linear::exact_products::dot_terms(
                        (0..count).map(|term| pair(term, coordinates)),
                        budget,
                    )?
                }
            };
            output.push(finite_number(gradient, span)?);
        }
        Ok(())
    }
}

/// Explicit vector-Jacobian product for batched matrix multiplication.
///
/// Returns gradients matching the original left and right shapes, summing
/// repeated batch contributions directly into each input cell. The upstream
/// shape must exactly match the forward output, not merely broadcast to it.
/// Both returned buffers share one work/payload budget. No partial result
/// escapes if either gradient fails.
///
/// Work is input cell count times (1 + input rank), for each input separately,
/// plus two times the forward multiply-accumulate term count times
/// (4 + 4 * broadcast batch rank). This base work is prepaid; an exceptional
/// contraction that overflows intermediates additionally prepays exact replay.
pub fn matmul_backward(
    left: &NumericTensor,
    right: &NumericTensor,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    matmul_backward_with_budget(left, right, upstream, &mut limits.budget())
}

pub(crate) fn matmul_backward_with_budget(
    left: &NumericTensor,
    right: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = matmul_shape(left.shape(), right.shape(), &mut shape)?;
    let shape = &shape[..rank];
    let forward_count = count(shape)?;
    if upstream.shape() != shape {
        return Err(shape_error(
            "tensor matmul backward requires the exact forward output shape",
        ));
    }
    let batch_rank = rank - 2;
    let inner = left.shape()[left.rank() - 1];
    let span = Span::default();
    charge(budget, left.len(), (1 + left.rank()) as u64)?;
    charge(budget, right.len(), (1 + right.rank()) as u64)?;
    let terms = forward_count as u64 * inner as u64;
    budget.charge(2 * terms * (4 + 4 * batch_rank as u64), span)?;
    let mut left_output = buffer(left.len(), budget, span)?;
    let mut right_output = buffer(right.len(), budget, span)?;
    let gradient = MatmulGradient {
        left,
        right,
        upstream,
        batch: &shape[..batch_rank],
        rows: shape[batch_rank],
        inner,
        columns: shape[batch_rank + 1],
    };
    gradient.accumulate(true, &mut left_output, budget)?;
    gradient.accumulate(false, &mut right_output, budget)?;
    Ok((
        finish(left_output, left.shape())?,
        finish(right_output, right.shape())?,
    ))
}

/// A broadcast elementwise operation's reverse pass. Each operand gradient
/// is accumulated directly in its original shape.
struct BinaryGradient<'a> {
    operation: TensorBinary,
    left: &'a NumericTensor,
    right: &'a NumericTensor,
    upstream: &'a NumericTensor,
}

// A division adjoint is -g*a/b². Keep the established multiplication
// when both divided intermediates are normal, but transfer a premature
// subnormal division into a weighted product when the other is normal.
fn division_right_gradient(g: f64, a: f64, b: f64, left: f64, quotient: f64) -> f64 {
    if !left.is_normal() && quotient.is_normal() {
        variance::exponent_product_ratio([-g, quotient, b.signum()], b.abs())
    } else if left.is_normal() && !quotient.is_normal() {
        variance::exponent_product_ratio([-a, left, b.signum()], b.abs())
    } else {
        -left * quotient
    }
}

impl BinaryGradient<'_> {
    fn accumulate(
        &self,
        for_left: bool,
        output: &mut Vec<crate::value::FiniteFloat>,
        budget: &mut Budget,
    ) -> Result<(), Diagnostic> {
        let span = Span::default();
        let own = if for_left { self.left } else { self.right };
        if own.is_empty() {
            return Ok(());
        }
        if self.upstream.is_empty() {
            output.resize(own.len(), finite_number(0.0, span)?);
            return Ok(());
        }

        let shape = self.upstream.shape();
        let plan = BatchGradientPlan::new(shape, own.shape());
        let mut coordinates = [0; MAX_TENSOR_RANK];
        let coordinates = &mut coordinates[..shape.len()];
        for index in 0..own.len() {
            plan.fixed_coordinates(index, coordinates);
            let operands = |term: usize, coordinates: &mut [usize]| {
                let flat = plan.select_batch(term, coordinates);
                let g = self.upstream.cells()[flat].get();
                let a = self.left.cells()[projected_offset(self.left.shape(), coordinates)].get();
                let b = self.right.cells()[projected_offset(self.right.shape(), coordinates)].get();
                (g, a, b)
            };
            let terms = (0..plan.repeats).map(|term| {
                let (g, a, b) = operands(term, coordinates);
                let value = match self.operation {
                    TensorBinary::Add => g,
                    TensorBinary::Subtract if for_left => g,
                    TensorBinary::Subtract => -g,
                    TensorBinary::Multiply if for_left => g * b,
                    TensorBinary::Multiply => g * a,
                    TensorBinary::Divide => {
                        if b == 0.0 {
                            return Err(domain(span, "tensor division backward by zero"));
                        }
                        let left = finite_number(g / b, span)?.get();
                        if for_left {
                            left
                        } else {
                            let quotient = finite_number(a / b, span)?.get();
                            division_right_gradient(g, a, b, left, quotient)
                        }
                    }
                };
                finite_number(value, span).map(crate::value::FiniteFloat::get)
            });
            let value = match compensated(terms, span) {
                Ok(value) => value,
                Err(error) if self.operation == TensorBinary::Divide => return Err(error),
                Err(_) => {
                    // These adjoints are exact sums of finite products.
                    // Division has a different domain and is not replayed.
                    plan.fixed_coordinates(index, coordinates);
                    let pairs = (0..plan.repeats).map(|term| {
                        let (g, a, b) = operands(term, coordinates);
                        let factor = match self.operation {
                            TensorBinary::Add => 1.0,
                            TensorBinary::Subtract if for_left => 1.0,
                            TensorBinary::Subtract => -1.0,
                            TensorBinary::Multiply if for_left => b,
                            TensorBinary::Multiply => a,
                            TensorBinary::Divide => unreachable!("division is not replayed"),
                        };
                        (g, factor)
                    });
                    linear::exact_products::dot_terms(pairs, budget)?
                }
            };
            output.push(finite_number(value, span)?);
        }
        Ok(())
    }
}

/// Reverse-mode gradients of a broadcast binary operation.
///
/// Upstream must have exactly the broadcast result shape. The returned
/// gradients retain the original input shapes; no expanded operand or
/// expanded gradient is allocated. Contributions use compensated summation
/// in deterministic row-major order.
///
/// Work is A*(1+rA) + B*(1+rB) + 2*C*(6+4*R), with A/B the input
/// lengths, rA/rB the input ranks, C the broadcast output length and R
/// the broadcast output rank. Both output buffers use one shared budget.
pub fn binary_backward(
    operation: TensorBinary,
    left: &NumericTensor,
    right: &NumericTensor,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    binary_backward_with_budget(operation, left, right, upstream, &mut limits.budget())
}

pub(crate) fn binary_backward_with_budget(
    operation: TensorBinary,
    left: &NumericTensor,
    right: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let mut shape = [0; MAX_TENSOR_RANK];
    let rank = broadcast_shape(left.shape(), right.shape(), &mut shape)?;
    let shape = &shape[..rank];
    let output_count = count(shape)?;
    if upstream.shape() != shape {
        return Err(shape_error(
            "tensor binary backward requires the exact broadcast output shape",
        ));
    }
    let span = Span::default();
    charge(budget, left.len(), (1 + left.rank()) as u64)?;
    charge(budget, right.len(), (1 + right.rank()) as u64)?;
    charge(budget, output_count, 2 * (6 + 4 * rank as u64))?;
    let mut left_output = buffer(left.len(), budget, span)?;
    let mut right_output = buffer(right.len(), budget, span)?;
    let gradient = BinaryGradient {
        operation,
        left,
        right,
        upstream,
    };
    gradient.accumulate(true, &mut left_output, budget)?;
    gradient.accumulate(false, &mut right_output, budget)?;
    Ok((
        finish(left_output, left.shape())?,
        finish(right_output, right.shape())?,
    ))
}

/// Elementwise finite tensor operations. Shape is preserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorUnary {
    Negate,
    Square,
    Exp,
    Log,
    Relu,
    Sigmoid,
    Tanh,
    Softplus,
}

fn tensor_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn unary_cell(
    operation: TensorUnary,
    x: f64,
    span: Span,
) -> Result<crate::value::FiniteFloat, Diagnostic> {
    let result = match operation {
        TensorUnary::Negate => -x,
        TensorUnary::Square => x * x,
        TensorUnary::Exp => x.exp(),
        TensorUnary::Log => {
            if x <= 0.0 {
                return Err(domain(span, "tensor log requires positive input"));
            }
            x.ln()
        }
        TensorUnary::Relu => x.max(0.0),
        TensorUnary::Sigmoid => tensor_sigmoid(x),
        TensorUnary::Tanh => x.tanh(),
        TensorUnary::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
    };
    finite_number(result, span)
}

/// Shape-preserving unary forward evaluation, with finite output checks.
pub fn unary(
    operation: TensorUnary,
    input: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    unary_with_budget(operation, input, &mut limits.budget())
}

pub(crate) fn unary_with_budget(
    operation: TensorUnary,
    input: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let span = Span::default();
    charge(budget, input.len(), 8)?;
    let mut result = buffer(input.len(), budget, span)?;
    for x in input.cells() {
        result.push(unary_cell(operation, x.get(), span)?);
    }
    finish(result, input.shape())
}

/// Shape-preserving unary VJP. Validates the original forward cell even
/// for a zero cotangent; no separate forward buffer is materialized.
pub fn unary_backward(
    operation: TensorUnary,
    input: &NumericTensor,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    unary_backward_with_budget(operation, input, upstream, &mut limits.budget())
}

pub(crate) fn unary_backward_with_budget(
    operation: TensorUnary,
    input: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    if input.shape() != upstream.shape() {
        return Err(shape_error("tensor unary backward requires equal shapes"));
    }
    let span = Span::default();
    charge(budget, input.len(), 16)?;
    let mut result = buffer(input.len(), budget, span)?;
    for (x, g) in input.cells().iter().zip(upstream.cells()) {
        let x = x.get();
        let g = g.get();
        let forward = unary_cell(operation, x, span)?.get();
        let value = if g == 0.0 {
            0.0
        } else {
            match operation {
                TensorUnary::Negate => -g,
                TensorUnary::Square => finite_number(g * x, span)?.get() * 2.0,
                TensorUnary::Exp => g * forward,
                TensorUnary::Log => g / x,
                TensorUnary::Relu => {
                    if x > 0.0 {
                        g
                    } else {
                        0.0
                    }
                }
                TensorUnary::Sigmoid => {
                    let e = (-x.abs()).exp();
                    let denom = 1.0 + e;
                    g * (e / (denom * denom))
                }
                TensorUnary::Tanh => {
                    let exponent = -2.0 * x.abs();
                    let denom = 1.0 + exponent.exp();
                    g * ((exponent + 2.0 * std::f64::consts::LN_2).exp() / (denom * denom))
                }
                TensorUnary::Softplus => g * tensor_sigmoid(x),
            }
        };
        result.push(finite_number(value, span)?);
    }
    finish(result, input.shape())
}

fn checked_shape(shape: &[usize]) -> Result<usize, Diagnostic> {
    if shape.len() > MAX_TENSOR_RANK || shape.iter().any(|&n| n > MAX_VECTOR_LENGTH) {
        return Err(shape_error("tensor target rank or axis exceeds its bound"));
    }
    count(shape)
}

/// Explicitly broadcast an input to a requested shape, allocating only the
/// final cells. This is also the reverse of a matching sum_to_shape call.
pub fn broadcast_to(
    input: &NumericTensor,
    target: &[usize],
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    broadcast_to_with_budget(input, target, &mut limits.budget())
}

pub(crate) fn broadcast_to_with_budget(
    input: &NumericTensor,
    target: &[usize],
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let output_count = checked_shape(target)?;
    let rank = target.len();
    if input.rank() > rank {
        return Err(shape_error("tensor broadcast cannot remove leading axes"));
    }
    let mut shape = [0; MAX_TENSOR_RANK];
    broadcast(input.shape(), target, &mut shape[..rank])?;
    if &shape[..rank] != target {
        return Err(shape_error(
            "tensor cannot broadcast to the requested shape",
        ));
    }
    let span = Span::default();
    charge(budget, output_count, (1 + rank + input.rank()) as u64)?;
    if output_count == input.len() {
        // In a validated broadcast, equal cell counts can only add leading
        // unit axes (or reshape an empty tensor without exposing any cells).
        return Ok(input.reshape(target).expect("validated broadcast view"));
    }
    let mut output = buffer(output_count, budget, span)?;
    if output_count == 0 {
        return finish(output, target);
    }
    if input.len() == 1 {
        output.resize(output_count, input.cells()[0]);
        return finish(output, target);
    }
    let source = input.shape();
    // Equal trailing axes form a contiguous row-major block. Use a mixed-radix
    // cursor only for the remaining axes, assigning zero stride to expanded
    // or implicit dimensions.
    let suffix = source
        .iter()
        .rev()
        .zip(target.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    // A final-axis expansion broadcasts each scalar across an entire
    // output row. Visit it once per row, rather than advancing a zero-stride
    // coordinate for every copy.
    let fill_width = if source.last() == Some(&1) {
        target[rank - 1]
    } else {
        1
    };
    let prefix = if fill_width > 1 {
        rank - 1
    } else {
        rank - suffix
    };
    let block = if fill_width > 1 {
        1
    } else {
        target[prefix..].iter().product::<usize>()
    };
    let leading = rank - source.len();
    let mut strides = [0; MAX_TENSOR_RANK];
    let mut stride = block;
    for axis in (leading..prefix).rev() {
        let extent = source[axis - leading];
        if extent != 1 {
            strides[axis] = stride;
            stride *= extent;
        }
    }
    let mut coordinates = [0; MAX_TENSOR_RANK];
    let mut offset = 0;
    while output.len() < output_count {
        if fill_width > 1 {
            output.resize(output.len() + fill_width, input.cells()[offset]);
        } else {
            output.extend_from_slice(&input.cells()[offset..offset + block]);
        }
        for axis in (0..prefix).rev() {
            if coordinates[axis] + 1 < target[axis] {
                coordinates[axis] += 1;
                offset += strides[axis];
                break;
            }
            offset -= coordinates[axis] * strides[axis];
            coordinates[axis] = 0;
        }
    }
    finish(output, target)
}

/// Reverse one sum_axis operation. The upstream shape must exactly match
/// the forward reduction. Dropped axes are restored as singleton views.
pub fn sum_axis_backward(
    original_shape: &[usize],
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    sum_axis_backward_with_budget(
        original_shape,
        axis,
        keep_dims,
        upstream,
        &mut limits.budget(),
    )
}

pub(crate) fn sum_axis_backward_with_budget(
    original_shape: &[usize],
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    checked_shape(original_shape)?;
    if axis >= original_shape.len() {
        return Err(shape_error(
            "tensor reduction axis is outside the input rank",
        ));
    }
    let rank = original_shape.len();
    let mut retained = [0; MAX_TENSOR_RANK];
    retained[..rank].copy_from_slice(original_shape);
    retained[axis] = 1;
    let retained = &retained[..rank];
    let expanded = if keep_dims {
        if upstream.shape() != retained {
            return Err(shape_error("tensor retained-axis gradient shape mismatch"));
        }
        upstream.clone()
    } else {
        let mut removed = [0; MAX_TENSOR_RANK];
        removed[..axis].copy_from_slice(&original_shape[..axis]);
        removed[axis..rank - 1].copy_from_slice(&original_shape[axis + 1..]);
        if upstream.shape() != &removed[..rank - 1] {
            return Err(shape_error("tensor dropped-axis gradient shape mismatch"));
        }
        upstream
            .reshape(retained)
            .ok_or_else(|| length_error(Span::default()))?
    };
    broadcast_to_with_budget(&expanded, original_shape, budget)
}
