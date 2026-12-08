//! Pairwise row metrics for rank-two tensors with explicit two-sided VJPs.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain},
    value::{finite_number, FiniteFloat, NumericTensor},
};

use super::{finish, linear::exact_products, variance::exponent_product_ratio, TensorLimits};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairwiseMetric {
    SquaredEuclidean,
    Euclidean,
    CosineSimilarity,
}

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn geometry(
    left: &NumericTensor,
    right: &NumericTensor,
) -> Result<(usize, usize, usize), Diagnostic> {
    if left.rank() != 2 || right.rank() != 2 || left.shape()[1] != right.shape()[1] {
        return Err(shape_error(
            "pairwise metrics require rank-two tensors with equal feature width",
        ));
    }
    Ok((left.shape()[0], right.shape()[0], left.shape()[1]))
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

// Backward Euclidean distance needs only a direction. An unrepresentable
// forward distance does not make that direction, or its adjoint, invalid.
fn backward_distance_components(
    left: &NumericTensor,
    right: &NumericTensor,
    left_row: usize,
    right_row: usize,
    width: usize,
) -> Result<(f64, f64, bool), Diagnostic> {
    match distance_components(left, right, left_row, right_row, width) {
        Ok((scale, sum)) => return Ok((scale, sum, false)),
        Err(error) if error.kind == DiagnosticKind::NonFiniteNumber => {}
        Err(error) => return Err(error),
    }
    // At least one raw difference is out of range. Its half is finite and
    // nonzero; every other component is bounded by the same scaled maximum.
    let half_differences = || {
        (0..width).map(|column| {
            left.cells()[left_row * width + column].get() * 0.5
                - right.cells()[right_row * width + column].get() * 0.5
        })
    };
    let scale = half_differences().map(f64::abs).fold(0.0, f64::max);
    let squares = half_differences().map(|value| {
        let normalized = value / scale;
        Ok(normalized * normalized)
    });
    Ok((scale, compensated(squares, Span::default())?, true))
}

fn weighted_euclidean_direction(
    left: f64,
    right: f64,
    scale: f64,
    norm: f64,
    half_scale: bool,
    upstream: f64,
) -> f64 {
    let difference = left - right;
    if !difference.is_finite() {
        let half_difference = left * 0.5 - right * 0.5;
        return upstream * ((half_difference / scale) / norm);
    }
    if difference == 0.0 {
        return 0.0;
    }
    let factor = if half_scale { 0.5 } else { 1.0 };
    let normalization = (difference / scale) * factor;
    let direction = normalization / norm;
    if direction.is_normal() && normalization.is_normal() {
        upstream * direction
    } else {
        // Carry the small raw component and the upstream exponent together;
        // rounding a direction before weighting can erase a finite result.
        exponent_product_ratio([upstream, difference, factor, norm.recip()], scale)
    }
}

/// A borrowed, already checked view of one cosine row. Forward similarity
/// and its adjoint use exactly the same dot normalization.
struct CosineRow<'a> {
    cells: &'a [FiniteFloat],
    scale: f64,
    norm: f64,
}

impl<'a> CosineRow<'a> {
    fn new(tensor: &'a NumericTensor, row: usize, width: usize) -> Result<Self, Diagnostic> {
        let cells = &tensor.cells()[row * width..(row + 1) * width];
        let scale = cells
            .iter()
            .map(|cell| cell.get().abs())
            .fold(0.0, f64::max);
        if scale == 0.0 {
            return Err(domain(
                Span::default(),
                "cosine similarity requires nonzero row vectors",
            ));
        }
        let squares = cells.iter().map(|cell| {
            let value = cell.get() / scale;
            Ok(value * value)
        });
        let norm = compensated(squares, Span::default())?.sqrt();
        Ok(Self { cells, scale, norm })
    }

    fn normalized(&self) -> impl Iterator<Item = f64> + '_ {
        self.cells.iter().map(|cell| cell.get() / self.scale)
    }

    fn similarity(&self, other: &Self) -> Result<f64, Diagnostic> {
        let terms = self
            .normalized()
            .zip(other.normalized())
            .map(|(left, right)| Ok(left * right));
        let dot = compensated(terms, Span::default())?;
        finite_number(dot / (self.norm * other.norm), Span::default()).map(FiniteFloat::get)
    }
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
            let left = CosineRow::new(left, left_row, width)?;
            let right = CosineRow::new(right, right_row, width)?;
            left.similarity(&right)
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
    let (rows_left, rows_right, width) = geometry(left, right)?;
    let count = rows_left
        .checked_mul(rows_right)
        .ok_or_else(|| shape_error("pairwise output exceeds tensor bounds"))?;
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

/// Evaluate 2 * upstream * (left - right) without requiring either the
/// doubled upstream or the unweighted subtraction to be representable.
pub(super) fn squared_distance_contribution(left: f64, right: f64, upstream: f64) -> f64 {
    let difference = left - right;
    let twice_upstream = 2.0 * upstream;
    if !difference.is_finite() {
        // Subtraction can overflow only for oppositely signed large
        // operands. Halving cannot lose a subnormal bit in that case.
        let half_difference = left * 0.5 - right * 0.5;
        (2.0 * twice_upstream) * half_difference
    } else if !twice_upstream.is_finite() {
        // With |upstream| > MAX/2, even a smallest nonzero difference
        // times upstream cannot be subnormal. Doubling the product here
        // therefore cannot amplify an intermediate underflow.
        (upstream * difference) * 2.0
    } else {
        twice_upstream * difference
    }
}

// Preserve the established calculation for normal intermediates, but defer
// the row-scale division when the unweighted derivative exceeds binary64
// or falls into the subnormal range before applying the upstream weight.
fn weighted_cosine_direction(direction: f64, scale: f64, upstream: f64) -> f64 {
    if direction == 0.0 {
        return 0.0;
    }
    let reciprocal = scale.recip();
    let derivative = reciprocal * direction;
    if reciprocal.is_normal() && derivative.is_normal() {
        upstream * derivative
    } else {
        exponent_product_ratio([upstream, direction], scale)
    }
}

fn scatter_squared_adjoint(
    left: &NumericTensor,
    right: &NumericTensor,
    upstream: &NumericTensor,
    grad_left: &mut [FiniteFloat],
    grad_right: &mut [FiniteFloat],
) -> bool {
    let width = left.shape()[1];
    let rows_right = right.shape()[0];
    for left_row in 0..left.shape()[0] {
        for right_row in 0..rows_right {
            let g = upstream.cells()[left_row * rows_right + right_row].get();
            if g == 0.0 {
                continue;
            }
            for column in 0..width {
                let li = left_row * width + column;
                let ri = right_row * width + column;
                let term = squared_distance_contribution(
                    left.cells()[li].get(),
                    right.cells()[ri].get(),
                    g,
                );
                let updated = (
                    FiniteFloat::new(grad_left[li].get() + term),
                    FiniteFloat::new(grad_right[ri].get() - term),
                );
                let (Some(a), Some(b)) = updated else {
                    return false;
                };
                grad_left[li] = a;
                grad_right[ri] = b;
            }
        }
    }
    true
}

fn replay_squared_side(
    own: &NumericTensor,
    other: &NumericTensor,
    upstream: &NumericTensor,
    transposed: bool,
    output: &mut [FiniteFloat],
    budget: &mut Budget,
) -> Result<(), Diagnostic> {
    let span = Span::default();
    let (rows, width) = (own.shape()[0], own.shape()[1]);
    let others = other.shape()[0];
    budget.charge(upstream.len() as u64 * (width as u64 * 8 + 4), span)?;
    for (index, cell) in output.iter_mut().enumerate() {
        let (row, column) = (index / width, index % width);
        let x = own.cells()[index].get();
        let inputs = || {
            (0..others).filter_map(|other_row| {
                let weight_index = if transposed {
                    other_row * rows + row
                } else {
                    row * others + other_row
                };
                let weight = upstream.cells()[weight_index].get();
                (weight != 0.0).then(|| (weight, other.cells()[other_row * width + column].get()))
            })
        };
        let ordinary = inputs().try_fold(0.0, |sum, (g, y)| {
            FiniteFloat::new(sum + squared_distance_contribution(x, y, g)).map(FiniteFloat::get)
        });
        let value = match ordinary {
            Some(value) => value,
            None => {
                // Expand 2*g*(x-y) into two original finite products
                // rather than materializing an overflowing difference or
                // summing already-rounded products after cancellation.
                let pairs = inputs().flat_map(|(g, y)| [(g, x), (-g, y)]);
                exact_products::doubled_dot_terms(pairs, 2 * others, budget)?
            }
        };
        *cell = finite_number(value, span)?;
    }
    Ok(())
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
    let (rows_left, rows_right, width) = geometry(left, right)?;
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
    if metric == PairwiseMetric::SquaredEuclidean {
        if !scatter_squared_adjoint(left, right, upstream, &mut grad_left, &mut grad_right) {
            replay_squared_side(left, right, upstream, false, &mut grad_left, budget)?;
            replay_squared_side(right, left, upstream, true, &mut grad_right, budget)?;
        }
        return Ok((
            finish(grad_left, left.shape())?,
            finish(grad_right, right.shape())?,
        ));
    }
    for left_row in 0..rows_left {
        for right_row in 0..rows_right {
            let g = upstream.cells()[left_row * rows_right + right_row].get();
            if g == 0.0 {
                continue;
            }
            match metric {
                PairwiseMetric::SquaredEuclidean => {
                    unreachable!("squared distance uses its bounded replay path");
                }
                PairwiseMetric::Euclidean => {
                    let (scale, sum, half_scale) =
                        backward_distance_components(left, right, left_row, right_row, width)?;
                    if scale == 0.0 {
                        continue;
                    }
                    let normalized_norm = sum.sqrt();
                    for column in 0..width {
                        let li = left_row * width + column;
                        let ri = right_row * width + column;
                        let contribution = finite_number(
                            weighted_euclidean_direction(
                                left.cells()[li].get(),
                                right.cells()[ri].get(),
                                scale,
                                normalized_norm,
                                half_scale,
                                g,
                            ),
                            Span::default(),
                        )?
                        .get();
                        grad_left[li] =
                            finite_number(grad_left[li].get() + contribution, Span::default())?;
                        grad_right[ri] =
                            finite_number(grad_right[ri].get() - contribution, Span::default())?;
                    }
                }
                PairwiseMetric::CosineSimilarity => {
                    let left_row_view = CosineRow::new(left, left_row, width)?;
                    let right_row_view = CosineRow::new(right, right_row, width)?;
                    let cosine = left_row_view.similarity(&right_row_view)?;
                    let ln = left_row_view.norm;
                    let rn = right_row_view.norm;
                    for (column, (a, b)) in left_row_view
                        .normalized()
                        .zip(right_row_view.normalized())
                        .enumerate()
                    {
                        let li = left_row * width + column;
                        let ri = right_row * width + column;
                        let da = b / (ln * rn) - cosine * a / (ln * ln);
                        let db = a / (ln * rn) - cosine * b / (rn * rn);
                        let left = weighted_cosine_direction(da, left_row_view.scale, g);
                        let right = weighted_cosine_direction(db, right_row_view.scale, g);
                        grad_left[li] = finite_number(
                            grad_left[li].get() + finite_number(left, Span::default())?.get(),
                            Span::default(),
                        )?;
                        grad_right[ri] = finite_number(
                            grad_right[ri].get() + finite_number(right, Span::default())?.get(),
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
