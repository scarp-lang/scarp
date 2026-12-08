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

pub(super) mod exact_products;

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

/// Row-major geometry shared by diagonal selection and its exact transpose.
/// An offset beyond the matrix selects an empty vector, even at i64 limits.
#[derive(Clone, Copy)]
pub(crate) struct MatrixDiagonal {
    pub len: usize,
    start_row: usize,
    start_column: usize,
}

pub(crate) fn matrix_diagonal_shape(
    shape: &[usize],
    offset: i64,
) -> Result<MatrixDiagonal, Diagnostic> {
    let [rows, columns] = shape else {
        return Err(shape_error("matrix diagonal requires a rank-two tensor"));
    };
    // A displacement not representable as usize cannot reach any validated
    // matrix on this target, so clamp it to a necessarily empty coordinate.
    let distance = usize::try_from(offset.unsigned_abs()).unwrap_or(usize::MAX);
    let (start_row, start_column) = if offset < 0 {
        (distance, 0)
    } else {
        (0, distance)
    };
    let len = rows
        .saturating_sub(start_row)
        .min(columns.saturating_sub(start_column));
    Ok(MatrixDiagonal {
        len,
        start_row,
        start_column,
    })
}

impl MatrixDiagonal {
    fn indices(self, column_count: usize) -> impl Iterator<Item = usize> {
        // No product is evaluated for an empty diagonal. For any remaining
        // coordinate the already-validated dense shape bounds both factors.
        (0..self.len)
            .map(move |index| (self.start_row + index) * column_count + self.start_column + index)
    }
}

/// Extract a rank-two matrix diagonal. Positive offsets start above the
/// main diagonal and negative offsets below it. Off-matrix offsets are empty.
pub fn matrix_diagonal(
    matrix: &NumericTensor,
    offset: i64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    matrix_diagonal_with_budget(matrix, offset, &mut limits.budget())
}

pub(crate) fn matrix_diagonal_with_budget(
    matrix: &NumericTensor,
    offset: i64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let geometry = matrix_diagonal_shape(matrix.shape(), offset)?;
    budget.charge(geometry.len as u64, Span::default())?;
    let mut cells = buffer(geometry.len, budget, Span::default())?;
    cells.extend(
        geometry
            .indices(matrix.shape()[1])
            .map(|index| matrix.cells()[index]),
    );
    finish(cells, &[geometry.len])
}

/// Embed a vector along a selected diagonal of an explicitly shaped matrix.
/// Unselected coordinates are +0.0; selected cells preserve their exact bits.
/// This is the adjoint of extracting the same diagonal.
pub fn matrix_diagonal_embed(
    vector: &NumericTensor,
    rows: usize,
    columns: usize,
    offset: i64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    matrix_diagonal_embed_with_budget(vector, rows, columns, offset, &mut limits.budget())
}

pub(crate) fn matrix_diagonal_embed_with_budget(
    vector: &NumericTensor,
    rows: usize,
    columns: usize,
    offset: i64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let shape = [rows, columns];
    let cell_count =
        crate::value::tensor_element_count(&shape).ok_or_else(|| length_error(Span::default()))?;
    let geometry = matrix_diagonal_shape(&shape, offset)?;
    if vector.shape() != [geometry.len] {
        return Err(shape_error(
            "diagonal input must be a vector matching the selected diagonal",
        ));
    }
    budget.charge((cell_count + geometry.len) as u64, Span::default())?;
    let mut cells = buffer(cell_count, budget, Span::default())?;
    cells.resize(cell_count, finite_number(0.0, Span::default())?);
    for (index, cell) in geometry.indices(columns).zip(vector.cells()) {
        cells[index] = *cell;
    }
    finish(cells, &shape)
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
                let coefficient = a[row * n + k];
                let solved = rhs[k * columns + column];
                let product = coefficient * solved;
                // Keep the established two-rounding path for finite products.
                // If the product alone overflows, combine it with the current
                // residual before rounding so representable cancellation works.
                value = finite(if product.is_finite() {
                    value - product
                } else {
                    (-coefficient).mul_add(solved, value)
                })?;
            }
            rhs[row * columns + column] = finite(value / diagonal)?;
        }
    }
    Ok(())
}

fn refill_scaled(
    destination: &mut [f64],
    original: impl Fn(usize) -> f64,
    down: f64,
    up: f64,
) -> bool {
    for (index, target) in destination.iter_mut().enumerate() {
        let value = original(index);
        let scaled = value * down;
        if scaled * up != value {
            return false;
        }
        *target = scaled;
    }
    true
}

fn solve_with_exact_rescaling(
    matrix: &NumericTensor,
    original_rhs: impl Fn(usize) -> f64,
    a: &mut [f64],
    rhs: &mut [f64],
    n: usize,
    columns: usize,
    budget: &mut Budget,
) -> Result<(), Diagnostic> {
    let original_error = match solve_scratch(a, rhs, n, columns) {
        Ok(()) => return Ok(()),
        Err(error) if error.kind == DiagnosticKind::NonFiniteNumber => error,
        Err(error) => return Err(error),
    };
    // A common power-of-two scale does not change a linear system's
    // solution. Retry first with minimal scaling, then with enough
    // headroom for the worst doubling across elimination rows.
    // Refill both existing buffers and never erase even a subnormal input.
    let work = work_for_solve(n, columns)?;
    for shift in [1, n.clamp(2, 256) as i32] {
        let down = PivotProduct::normal_power_of_two(-shift);
        let up = PivotProduct::normal_power_of_two(shift);
        budget.charge(3 * (a.len() + rhs.len()) as u64, Span::default())?;
        if !refill_scaled(a, |i| matrix.cells()[i].get(), down, up)
            || !refill_scaled(rhs, &original_rhs, down, up)
        {
            // Stronger scaling cannot recover a bit already lost.
            return Err(original_error);
        }
        budget.charge(work, Span::default())?;
        match solve_scratch(a, rhs, n, columns) {
            Ok(()) => return Ok(()),
            Err(error) if error.kind == DiagnosticKind::NonFiniteNumber => {}
            // Do not replace the original range diagnostic with a pivot
            // that only became zero in the exceptional calculation.
            Err(_) => return Err(original_error),
        }
    }
    Err(original_error)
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
    solve_with_exact_rescaling(
        matrix,
        |i| rhs.cells()[i].get(),
        &mut a,
        &mut solution,
        n,
        columns,
        budget,
    )?;
    let mut output = buffer(solution.len(), budget, Span::default())?;
    for value in solution {
        output.push(finite_number(value, Span::default())?);
    }
    let shape = if vector { vec![n] } else { vec![n, columns] };
    finish(output, &shape)
}

/// Magnitude normalized to [1, 2) with the binary scale carried separately.
/// A matrix's intermediate pivot product need not fit in a float even when
/// its determinant is finite, zero, or subnormal.
struct PivotProduct {
    mantissa: f64,
    exponent: i32,
    negative: bool,
}

impl PivotProduct {
    const FRACTION_MASK: u64 = (1_u64 << 52) - 1;
    const ONE_EXPONENT: u64 = 1023_u64 << 52;

    fn new() -> Self {
        Self {
            mantissa: 1.0,
            exponent: 0,
            negative: false,
        }
    }

    fn multiply(&mut self, pivot: f64) {
        debug_assert!(pivot != 0.0 && pivot.is_finite());
        self.negative ^= pivot.is_sign_negative();
        let magnitude = pivot.abs();
        let (bits, adjustment) = if magnitude.is_subnormal() {
            // Multiplication by 2^52 lifts every nonzero subnormal into
            // the normal range without rounding off any of its bits.
            ((magnitude * 4_503_599_627_370_496.0).to_bits(), -52)
        } else {
            (magnitude.to_bits(), 0)
        };
        let exponent = (bits >> 52) as i32 - 1023 + adjustment;
        let mantissa = f64::from_bits((bits & Self::FRACTION_MASK) | Self::ONE_EXPONENT);
        self.mantissa *= mantissa;
        self.exponent += exponent;
        if self.mantissa >= 2.0 {
            self.mantissa *= 0.5;
            self.exponent += 1;
        }
    }

    fn normal_power_of_two(exponent: i32) -> f64 {
        debug_assert!((-1022..=1023).contains(&exponent));
        f64::from_bits(((exponent + 1023) as u64) << 52)
    }

    fn finish(self) -> Result<f64, Diagnostic> {
        let magnitude = match self.exponent {
            1024.. => f64::INFINITY,
            -1022..=1023 => self.mantissa * Self::normal_power_of_two(self.exponent),
            -1075..=-1023 => {
                // Keep the first scaling normal and exact, then round
                // only once at the end into the subnormal range.
                self.mantissa * Self::normal_power_of_two(self.exponent + 1022) * f64::MIN_POSITIVE
            }
            _ => 0.0,
        };
        finite(if self.negative { -magnitude } else { magnitude })
    }
}

pub fn matrix_determinant(matrix: &NumericTensor, limits: TensorLimits) -> Result<f64, Diagnostic> {
    let mut budget = limits.budget();
    matrix_determinant_with_budget(matrix, &mut budget)
}

pub(crate) fn matrix_determinant_with_budget(
    matrix: &NumericTensor,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    match determinant_product_with_budget(matrix, budget)? {
        Some(product) => product.finish(),
        None => Ok(0.0),
    }
}

/// A finite, normalized determinant estimate: sign times mantissa times
/// 2^exponent. For a singular matrix the triple is (0, 0, 0). This can
/// represent magnitudes outside the binary64 exponent range.
pub fn matrix_determinant_scaled(
    matrix: &NumericTensor,
    limits: TensorLimits,
) -> Result<(i64, f64, i64), Diagnostic> {
    matrix_determinant_scaled_with_budget(matrix, &mut limits.budget())
}

pub(crate) fn matrix_determinant_scaled_with_budget(
    matrix: &NumericTensor,
    budget: &mut Budget,
) -> Result<(i64, f64, i64), Diagnostic> {
    let Some(product) = determinant_product_with_budget(matrix, budget)? else {
        return Ok((0, 0.0, 0));
    };
    Ok((
        if product.negative { -1 } else { 1 },
        product.mantissa,
        i64::from(product.exponent),
    ))
}

/// Determinant sign and natural logarithm of the absolute determinant.
/// A singular matrix has no finite logarithm and is reported as a domain
/// error. This never materializes the potentially unrepresentable magnitude.
pub fn matrix_slogdet(
    matrix: &NumericTensor,
    limits: TensorLimits,
) -> Result<(i64, f64), Diagnostic> {
    matrix_slogdet_with_budget(matrix, &mut limits.budget())
}

pub(crate) fn matrix_slogdet_with_budget(
    matrix: &NumericTensor,
    budget: &mut Budget,
) -> Result<(i64, f64), Diagnostic> {
    let product = determinant_product_with_budget(matrix, budget)?.ok_or_else(|| {
        domain(
            Span::default(),
            "log determinant is undefined for a singular matrix",
        )
    })?;
    budget.charge(8, Span::default())?;
    let log = if product.exponent == -1 {
        // ln(m/2) avoids cancellation between ln(m) and ln(2) near one.
        (product.mantissa * 0.5).ln()
    } else {
        f64::from(product.exponent).mul_add(std::f64::consts::LN_2, product.mantissa.ln())
    };
    Ok((if product.negative { -1 } else { 1 }, finite(log)?))
}

fn determinant_product_with_budget(
    matrix: &NumericTensor,
    budget: &mut Budget,
) -> Result<Option<PivotProduct>, Diagnostic> {
    let n = square_size(matrix)?;
    if n == 0 {
        budget.charge(1, Span::default())?;
        return Ok(Some(PivotProduct::new()));
    }
    let work = (n as u64)
        .saturating_mul(n as u64)
        .saturating_mul(n as u64 + 4);
    budget.charge(work, Span::default())?;
    let mut a = copy_f64(matrix.cells(), budget)?;
    let original_error = match determinant_pivots(&mut a, n) {
        Ok(product) => return Ok(product),
        Err(error) if error.kind == DiagnosticKind::NonFiniteNumber => error,
        Err(error) => return Err(error),
    };

    // Rescale each row independently. A tiny pivot in another row can
    // then stay exact while the growing rows get sufficient headroom.
    // Partial pivot factors have magnitude at most one, so each step
    // can at most double the maximal Schur-complement magnitude.
    budget.charge(4 * a.len() as u64, Span::default())?;
    let Some(exponent_correction) = reload_determinant_rows(matrix, &mut a, n) else {
        return Err(original_error);
    };
    budget.charge(work, Span::default())?;
    match determinant_pivots(&mut a, n) {
        Ok(Some(mut product)) => {
            product.exponent += exponent_correction;
            Ok(Some(product))
        }
        // The initial diagnostic is the conservative result if the
        // exceptional factorization does not establish a usable pivot.
        Ok(None) | Err(_) => Err(original_error),
    }
}

fn reload_determinant_rows(matrix: &NumericTensor, scratch: &mut [f64], n: usize) -> Option<i32> {
    let target_exponent = 1022 - n as i32;
    let mut correction = 0;
    for (row, original) in scratch
        .chunks_exact_mut(n)
        .zip(matrix.cells().chunks_exact(n))
    {
        let magnitude = original
            .iter()
            .map(|value| value.get().abs())
            .fold(0.0, f64::max);
        let exponent = ((magnitude.to_bits() >> 52) & 0x7ff) as i32 - 1023;
        let shift = (exponent - target_exponent).max(0);
        let down = PivotProduct::normal_power_of_two(-shift);
        let up = PivotProduct::normal_power_of_two(shift);
        if !refill_scaled(row, |i| original[i].get(), down, up) {
            return None;
        }
        correction += shift;
    }
    Some(correction)
}

fn determinant_pivots(a: &mut [f64], n: usize) -> Result<Option<PivotProduct>, Diagnostic> {
    let mut determinant = PivotProduct::new();
    for k in 0..n {
        let pivot = pivot_row(a, n, k);
        if a[pivot * n + k] == 0.0 {
            return Ok(None);
        }
        if pivot != k {
            swap_rows(a, n, k, pivot);
            determinant.negative = !determinant.negative;
        }
        let diagonal = a[k * n + k];
        determinant.multiply(diagonal);
        for row in k + 1..n {
            let factor = finite(a[row * n + k] / diagonal)?;
            for column in k + 1..n {
                a[row * n + column] =
                    finite(a[row * n + column] - finite(factor * a[k * n + column])?)?;
            }
        }
    }
    Ok(Some(determinant))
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
    solve_scaled_identity(matrix, 1.0, budget)
}

/// Reverse the log-magnitude with a scalar adjoint. Solve against the
/// scaled identity directly: a representable derivative need not have a
/// representable intermediate unscaled inverse.
pub fn matrix_slogdet_backward(
    matrix: &NumericTensor,
    upstream: f64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    matrix_slogdet_backward_with_budget(matrix, upstream, &mut limits.budget())
}

pub(crate) fn matrix_slogdet_backward_with_budget(
    matrix: &NumericTensor,
    upstream: f64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let scale = finite(upstream)?;
    let transpose = transpose_square(matrix, budget)?;
    solve_scaled_identity(&transpose, scale, budget)
}

fn solve_scaled_identity(
    matrix: &NumericTensor,
    diagonal: f64,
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
        rhs[index * n + index] = diagonal;
    }
    solve_with_exact_rescaling(
        matrix,
        |i| if i / n == i % n { diagonal } else { 0.0 },
        &mut a,
        &mut rhs,
        n,
        n,
        budget,
    )?;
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
    rhs_shape(rhs, n)?;
    if upstream.shape() != rhs.shape() {
        return Err(shape_error(
            "matrix solve backward requires upstream matching the solution",
        ));
    }
    let solution = matrix_solve_with_budget(matrix, rhs, budget)?;
    matrix_solve_adjoint_from_primal(matrix, &solution, upstream, budget)
}

/// Reverse a solve using its already evaluated primal x, avoiding another
/// factorization of the forward system when used from the tensor tape.
pub(crate) fn matrix_solve_adjoint_from_primal(
    matrix: &NumericTensor,
    solution: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor), Diagnostic> {
    let n = square_size(matrix)?;
    let (columns, _) = rhs_shape(solution, n)?;
    if upstream.shape() != solution.shape() {
        return Err(shape_error(
            "matrix solve backward requires upstream matching the solution",
        ));
    }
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
        let left = &gradient_rhs.cells()[row * columns..(row + 1) * columns];
        for column in 0..n {
            let right = &solution.cells()[column * columns..(column + 1) * columns];
            let value = match compensated_product_sum(left, right) {
                Some(value) => value,
                None => exact_products::dot(left, right, budget)?,
            };
            gradient_matrix.push(finite_number(-value, Span::default())?);
        }
    }
    Ok((finish(gradient_matrix, &[n, n])?, gradient_rhs))
}

pub fn matrix_inverse_backward(
    matrix: &NumericTensor,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    matrix_inverse_backward_with_budget(matrix, upstream, &mut limits.budget())
}

pub(crate) fn matrix_inverse_backward_with_budget(
    matrix: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    square_size(matrix)?;
    if upstream.shape() != matrix.shape() {
        return Err(shape_error(
            "matrix inverse backward requires upstream matching the inverse",
        ));
    }
    let inverse = matrix_inverse_with_budget(matrix, budget)?;
    matrix_inverse_adjoint_from_primal(&inverse, upstream, budget)
}

/// For Y=A^-1 and upstream G, dA=-Y^T G Y^T. Reuse the saved Y and keep
/// every transpose, product, and output inside the caller's shared budget.
pub(crate) fn matrix_inverse_adjoint_from_primal(
    inverse: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    square_size(inverse)?;
    if upstream.shape() != inverse.shape() {
        return Err(shape_error(
            "matrix inverse backward requires upstream matching the inverse",
        ));
    }
    let transposed = transpose_square(inverse, budget)?;
    let left = super::matmul_with_budget(&transposed, upstream, budget)?;
    let product = super::matmul_with_budget(&left, &transposed, budget)?;
    super::unary_with_budget(super::TensorUnary::Negate, &product, budget)
}

// Preserve the common path's two separate roundings and Neumaier order.
// Only a nonfinite intermediate requests the slower exact replay.
fn compensated_product_sum(left: &[FiniteFloat], right: &[FiniteFloat]) -> Option<f64> {
    let mut sum = 0.0_f64;
    let mut correction = 0.0_f64;
    for (left, right) in left.iter().zip(right) {
        let value = left.get() * right.get();
        let next = sum + value;
        if !value.is_finite() || !next.is_finite() {
            return None;
        }
        let delta = if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        correction += delta;
        if !correction.is_finite() {
            return None;
        }
        sum = next;
    }
    let result = sum + correction;
    result.is_finite().then_some(result)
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
