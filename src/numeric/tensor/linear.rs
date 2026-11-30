//! Bounded dense linear algebra for finite rank-two tensors.
//!
//! The implementation uses deterministic partial pivoting and explicitly
//! budgeted scratch buffers. It is intended for small/medium checked matrices,
//! not as a replacement for a tuned BLAS/LAPACK backend.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, domain, length_error},
    value::{finite_number, FiniteFloat, NumericTensor, MAX_VECTOR_LENGTH},
};

use super::{finish, TensorLimits};

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn square_size(matrix: &NumericTensor) -> Result<usize, Diagnostic> {
    if matrix.rank() != 2 || matrix.shape()[0] != matrix.shape()[1] {
        return Err(shape_error(
            "matrix operation requires a square rank-two tensor",
        ));
    }
    Ok(matrix.shape()[0])
}

fn rhs_shape(rhs: &NumericTensor, n: usize) -> Result<(usize, bool), Diagnostic> {
    match rhs.shape() {
        [rows] if *rows == n => Ok((1, true)),
        [rows, columns] if *rows == n => Ok((*columns, false)),
        _ => Err(shape_error(
            "matrix solve right-hand side must be [n] or [n, columns]",
        )),
    }
}

fn finite(value: f64) -> Result<f64, Diagnostic> {
    finite_number(value, Span::default()).map(FiniteFloat::get)
}

fn work_for_solve(n: usize, columns: usize) -> Result<u64, Diagnostic> {
    let n = n as u128;
    let columns = columns as u128;
    let elimination = n
        .checked_mul(n)
        .and_then(|x| x.checked_mul(n + columns + 4))
        .ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::ExecutionLimit,
                Span::default(),
                "matrix solve work overflow",
            )
        })?;
    let back = n.checked_mul(n + columns + 2).ok_or_else(|| {
        Diagnostic::new(
            DiagnosticKind::ExecutionLimit,
            Span::default(),
            "matrix solve work overflow",
        )
    })?;
    u64::try_from(elimination + back).map_err(|_| {
        Diagnostic::new(
            DiagnosticKind::ExecutionLimit,
            Span::default(),
            "matrix solve work exceeds execution counter range",
        )
    })
}

fn copy_f64(values: &[FiniteFloat], budget: &mut Budget) -> Result<Vec<f64>, Diagnostic> {
    let mut output = buffer(values.len(), budget, Span::default())?;
    output.extend(values.iter().map(|value| value.get()));
    Ok(output)
}

fn pivot_row(a: &[f64], n: usize, column: usize) -> usize {
    let mut selected = column;
    let mut magnitude = a[column * n + column].abs();
    for row in column + 1..n {
        let candidate = a[row * n + column].abs();
        if candidate > magnitude {
            magnitude = candidate;
            selected = row;
        }
    }
    selected
}

fn swap_rows(values: &mut [f64], width: usize, left: usize, right: usize) {
    if left == right {
        return;
    }
    for column in 0..width {
        values.swap(left * width + column, right * width + column);
    }
}

fn solve_scratch(
    a: &mut [f64],
    rhs: &mut [f64],
    n: usize,
    columns: usize,
) -> Result<(), Diagnostic> {
    if n == 0 {
        return Ok(());
    }
    for k in 0..n {
        let pivot = pivot_row(a, n, k);
        if a[pivot * n + k] == 0.0 {
            return Err(domain(Span::default(), "matrix is singular"));
        }
        swap_rows(a, n, k, pivot);
        swap_rows(rhs, columns, k, pivot);
        let diagonal = a[k * n + k];
        for row in k + 1..n {
            let factor = finite(a[row * n + k] / diagonal)?;
            a[row * n + k] = 0.0;
            for column in k + 1..n {
                let product = finite(factor * a[k * n + column])?;
                a[row * n + column] = finite(a[row * n + column] - product)?;
            }
            for column in 0..columns {
                let product = finite(factor * rhs[k * columns + column])?;
                rhs[row * columns + column] = finite(rhs[row * columns + column] - product)?;
            }
        }
    }
    for row in (0..n).rev() {
        let diagonal = a[row * n + row];
        if diagonal == 0.0 {
            return Err(domain(Span::default(), "matrix is singular"));
        }
        for column in 0..columns {
            let mut value = rhs[row * columns + column];
            for k in row + 1..n {
                value = finite(value - finite(a[row * n + k] * rhs[k * columns + column])?)?;
            }
            rhs[row * columns + column] = finite(value / diagonal)?;
        }
    }
    Ok(())
}

pub fn matrix_solve(
    matrix: &NumericTensor,
    rhs: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    matrix_solve_with_budget(matrix, rhs, &mut budget)
}

pub(crate) fn matrix_solve_with_budget(
    matrix: &NumericTensor,
    rhs: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let n = square_size(matrix)?;
    let (columns, vector) = rhs_shape(rhs, n)?;
    budget.charge(work_for_solve(n, columns)?, Span::default())?;
    let mut a = copy_f64(matrix.cells(), budget)?;
    let mut solution = copy_f64(rhs.cells(), budget)?;
    solve_scratch(&mut a, &mut solution, n, columns)?;
    let mut output = buffer(solution.len(), budget, Span::default())?;
    for value in solution {
        output.push(finite_number(value, Span::default())?);
    }
    let shape = if vector { vec![n] } else { vec![n, columns] };
    finish(output, &shape)
}

pub fn matrix_determinant(matrix: &NumericTensor, limits: TensorLimits) -> Result<f64, Diagnostic> {
    let mut budget = limits.budget();
    matrix_determinant_with_budget(matrix, &mut budget)
}

pub(crate) fn matrix_determinant_with_budget(
    matrix: &NumericTensor,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    let n = square_size(matrix)?;
    if n == 0 {
        budget.charge(1, Span::default())?;
        return Ok(1.0);
    }
    budget.charge(
        (n as u64)
            .saturating_mul(n as u64)
            .saturating_mul(n as u64 + 4),
        Span::default(),
    )?;
    let mut a = copy_f64(matrix.cells(), budget)?;
    let mut sign = 1.0;
    let mut determinant = 1.0;
    for k in 0..n {
        let pivot = pivot_row(&a, n, k);
        if a[pivot * n + k] == 0.0 {
            return Ok(0.0);
        }
        if pivot != k {
            swap_rows(&mut a, n, k, pivot);
            sign = -sign;
        }
        let diagonal = a[k * n + k];
        determinant = finite(determinant * diagonal)?;
        for row in k + 1..n {
            let factor = finite(a[row * n + k] / diagonal)?;
            a[row * n + k] = 0.0;
            for column in k + 1..n {
                a[row * n + column] =
                    finite(a[row * n + column] - finite(factor * a[k * n + column])?)?;
            }
        }
    }
    finite(sign * determinant)
}

pub fn matrix_inverse(
    matrix: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    matrix_inverse_with_budget(matrix, &mut budget)
}

pub(crate) fn matrix_inverse_with_budget(
    matrix: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let n = square_size(matrix)?;
    budget.charge(work_for_solve(n, n)?, Span::default())?;
    let mut a = copy_f64(matrix.cells(), budget)?;
    let cells = n
        .checked_mul(n)
        .filter(|&v| v <= MAX_VECTOR_LENGTH)
        .ok_or_else(|| length_error(Span::default()))?;
    let mut rhs = buffer(cells, budget, Span::default())?;
    rhs.resize(cells, 0.0_f64);
    for index in 0..n {
        rhs[index * n + index] = 1.0;
    }
    solve_scratch(&mut a, &mut rhs, n, n)?;
    let mut output = buffer(cells, budget, Span::default())?;
    for value in rhs {
        output.push(finite_number(value, Span::default())?);
    }
    finish(output, &[n, n])
}

fn transpose_square(
    matrix: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let n = square_size(matrix)?;
    budget.charge((n * n) as u64 * 2, Span::default())?;
    let mut output = buffer(n * n, budget, Span::default())?;
    for row in 0..n {
        for column in 0..n {
            output.push(matrix.cells()[column * n + row]);
        }
    }
    finish(output, &[n, n])
}

pub fn matrix_solve_backward(
    matrix: &NumericTensor,
    rhs: &NumericTensor,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let mut budget = limits.budget();
    matrix_solve_backward_with_budget(matrix, rhs, upstream, &mut budget)
}

pub(crate) fn matrix_solve_backward_with_budget(
    matrix: &NumericTensor,
    rhs: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let n = square_size(matrix)?;
    let (columns, _) = rhs_shape(rhs, n)?;
    if upstream.shape() != rhs.shape() {
        return Err(shape_error(
            "matrix solve backward requires upstream matching the solution",
        ));
    }
    let solution = matrix_solve_with_budget(matrix, rhs, budget)?;
    let transpose = transpose_square(matrix, budget)?;
    let gradient_rhs = matrix_solve_with_budget(&transpose, upstream, budget)?;
    budget.charge(
        (n as u64)
            .saturating_mul(n as u64)
            .saturating_mul(columns as u64)
            .saturating_mul(4),
        Span::default(),
    )?;
    let mut gradient_matrix = buffer(n * n, budget, Span::default())?;
    for row in 0..n {
        for column in 0..n {
            let terms = (0..columns).map(|rhs_column| {
                let left = if gradient_rhs.rank() == 1 {
                    gradient_rhs.cells()[row].get()
                } else {
                    gradient_rhs.cells()[row * columns + rhs_column].get()
                };
                let right = if solution.rank() == 1 {
                    solution.cells()[column].get()
                } else {
                    solution.cells()[column * columns + rhs_column].get()
                };
                finite(left * right)
            });
            let mut sum = 0.0;
            let mut correction = 0.0;
            for value in terms {
                let value = value?;
                let next = finite(sum + value)?;
                let delta = if sum.abs() >= value.abs() {
                    (sum - next) + value
                } else {
                    (value - next) + sum
                };
                correction = finite(correction + delta)?;
                sum = next;
            }
            gradient_matrix.push(finite_number(-finite(sum + correction)?, Span::default())?);
        }
    }
    Ok((finish(gradient_matrix, &[n, n])?, gradient_rhs))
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
    fn pivoting_solves_row_swap_system() {
        let a = t(&[0.0, 2.0, 1.0, 3.0], &[2, 2]);
        let b = t(&[4.0, 7.0], &[2]);
        assert_eq!(matrix_solve(&a, &b, LIMITS).unwrap(), t(&[1.0, 2.0], &[2]));
    }
}
