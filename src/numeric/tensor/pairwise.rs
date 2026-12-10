//! Pairwise row metrics for rank-two tensors with explicit two-sided VJPs.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain},
    value::{finite_number, FiniteFloat, NumericTensor},
};

use super::{finish, TensorLimits};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairwiseMetric {
    SquaredEuclidean,
    Euclidean,
    CosineSimilarity,
}

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

pub(crate) fn geometry(
    left: &[usize],
    right: &[usize],
) -> Result<(usize, usize, usize, usize), Diagnostic> {
    let ([rows_left, left_width], [rows_right, right_width]) = (left, right) else {
        return Err(shape_error(
            "pairwise metrics require rank-two tensors with equal feature width",
        ));
    };
    if left_width != right_width {
        return Err(shape_error(
            "pairwise metrics require rank-two tensors with equal feature width",
        ));
    }
    let count = crate::value::tensor_element_count(&[*rows_left, *rows_right])
        .ok_or_else(|| shape_error("pairwise output exceeds tensor bounds"))?;
    Ok((*rows_left, *rows_right, *left_width, count))
}

fn distance_components(
    left: &NumericTensor,
    right: &NumericTensor,
    left_row: usize,
    right_row: usize,
    width: usize,
) -> Result<(f64, f64), Diagnostic> {
    let differences = || {
        (0..width).map(|column| {
            finite_number(
                left.cells()[left_row * width + column].get()
                    - right.cells()[right_row * width + column].get(),
                Span::default(),
            )
            .map(FiniteFloat::get)
        })
    };
    let mut scale = 0.0_f64;
    for difference in differences() {
        scale = scale.max(difference?.abs());
    }
    if scale == 0.0 {
        return Ok((0.0, 0.0));
    }
    let squares = differences().map(|difference| {
        let normalized = difference? / scale;
        Ok(normalized * normalized)
    });
    Ok((scale, compensated(squares, Span::default())?))
}

fn cosine_components(
    tensor: &NumericTensor,
    row: usize,
    width: usize,
) -> Result<(f64, f64), Diagnostic> {
    let scale = (0..width)
        .map(|column| tensor.cells()[row * width + column].get().abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Err(domain(
            Span::default(),
            "cosine similarity requires nonzero row vectors",
        ));
    }
    let squares = (0..width).map(|column| {
        let value = tensor.cells()[row * width + column].get() / scale;
        Ok(value * value)
    });
    Ok((scale, compensated(squares, Span::default())?.sqrt()))
}

fn pair_value(
    metric: PairwiseMetric,
    left: &NumericTensor,
    right: &NumericTensor,
    left_row: usize,
    right_row: usize,
    width: usize,
) -> Result<f64, Diagnostic> {
    match metric {
        PairwiseMetric::SquaredEuclidean | PairwiseMetric::Euclidean => {
            let (scale, sum) = distance_components(left, right, left_row, right_row, width)?;
            if scale == 0.0 {
                return Ok(0.0);
            }
            let norm = finite_number(scale * sum.sqrt(), Span::default())?.get();
            if metric == PairwiseMetric::Euclidean {
                Ok(norm)
            } else {
                finite_number(norm * norm, Span::default()).map(FiniteFloat::get)
            }
        }
        PairwiseMetric::CosineSimilarity => {
            let (left_scale, left_norm) = cosine_components(left, left_row, width)?;
            let (right_scale, right_norm) = cosine_components(right, right_row, width)?;
            let terms = (0..width).map(|column| {
                Ok((left.cells()[left_row * width + column].get() / left_scale)
                    * (right.cells()[right_row * width + column].get() / right_scale))
            });
            let dot = compensated(terms, Span::default())?;
            finite_number(dot / (left_norm * right_norm), Span::default()).map(FiniteFloat::get)
        }
    }
}

pub fn pairwise(
    metric: PairwiseMetric,
    left: &NumericTensor,
    right: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    pairwise_with_budget(metric, left, right, &mut budget)
}

pub(crate) fn pairwise_with_budget(
    metric: PairwiseMetric,
    left: &NumericTensor,
    right: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (rows_left, rows_right, width, count) = geometry(left.shape(), right.shape())?;
    budget.charge(count as u64 * (width as u64 * 8 + 8), Span::default())?;
    let mut output = buffer(count, budget, Span::default())?;
    for left_row in 0..rows_left {
        for right_row in 0..rows_right {
            output.push(finite_number(
                pair_value(metric, left, right, left_row, right_row, width)?,
                Span::default(),
            )?);
        }
    }
    finish(output, &[rows_left, rows_right])
}

pub fn pairwise_backward(
    metric: PairwiseMetric,
    left: &NumericTensor,
    right: &NumericTensor,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let mut budget = limits.budget();
    pairwise_backward_with_budget(metric, left, right, upstream, &mut budget)
}

pub(crate) fn pairwise_backward_with_budget(
    metric: PairwiseMetric,
    left: &NumericTensor,
    right: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let (rows_left, rows_right, width, _) = geometry(left.shape(), right.shape())?;
    if upstream.shape() != [rows_left, rows_right] {
        return Err(shape_error(
            "pairwise backward requires exact forward output shape",
        ));
    }
    budget.charge(
        upstream.len() as u64 * (width as u64 * 14 + 12) + (left.len() + right.len()) as u64,
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut grad_left = buffer(left.len(), budget, Span::default())?;
    let mut grad_right = buffer(right.len(), budget, Span::default())?;
    grad_left.resize(left.len(), zero);
    grad_right.resize(right.len(), zero);
    for left_row in 0..rows_left {
        for right_row in 0..rows_right {
            let g = upstream.cells()[left_row * rows_right + right_row].get();
            if g == 0.0 {
                continue;
            }
            match metric {
                PairwiseMetric::SquaredEuclidean => {
                    for column in 0..width {
                        let li = left_row * width + column;
                        let ri = right_row * width + column;
                        let difference = finite_number(
                            left.cells()[li].get() - right.cells()[ri].get(),
                            Span::default(),
                        )?
                        .get();
                        let contribution =
                            finite_number(2.0 * g * difference, Span::default())?.get();
                        grad_left[li] =
                            finite_number(grad_left[li].get() + contribution, Span::default())?;
                        grad_right[ri] =
                            finite_number(grad_right[ri].get() - contribution, Span::default())?;
                    }
                }
                PairwiseMetric::Euclidean => {
                    let (scale, sum) =
                        distance_components(left, right, left_row, right_row, width)?;
                    if scale == 0.0 {
                        continue;
                    }
                    let normalized_norm = sum.sqrt();
                    for column in 0..width {
                        let li = left_row * width + column;
                        let ri = right_row * width + column;
                        let direction = ((left.cells()[li].get() - right.cells()[ri].get())
                            / scale)
                            / normalized_norm;
                        let contribution = finite_number(g * direction, Span::default())?.get();
                        grad_left[li] =
                            finite_number(grad_left[li].get() + contribution, Span::default())?;
                        grad_right[ri] =
                            finite_number(grad_right[ri].get() - contribution, Span::default())?;
                    }
                }
                PairwiseMetric::CosineSimilarity => {
                    let (ls, ln) = cosine_components(left, left_row, width)?;
                    let (rs, rn) = cosine_components(right, right_row, width)?;
                    let cosine = pair_value(metric, left, right, left_row, right_row, width)?;
                    for column in 0..width {
                        let li = left_row * width + column;
                        let ri = right_row * width + column;
                        let a = left.cells()[li].get() / ls;
                        let b = right.cells()[ri].get() / rs;
                        let da = (1.0 / ls) * (b / (ln * rn) - cosine * a / (ln * ln));
                        let db = (1.0 / rs) * (a / (ln * rn) - cosine * b / (rn * rn));
                        grad_left[li] = finite_number(
                            grad_left[li].get() + finite_number(g * da, Span::default())?.get(),
                            Span::default(),
                        )?;
                        grad_right[ri] = finite_number(
                            grad_right[ri].get() + finite_number(g * db, Span::default())?.get(),
                            Span::default(),
                        )?;
                    }
                }
            }
        }
    }
    Ok((
        finish(grad_left, left.shape())?,
        finish(grad_right, right.shape())?,
    ))
}
