//! Trainable rank-two batch and layer normalization.
//!
//! Statistics are evaluated in scale-normalized coordinates. This avoids
//! squaring huge finite values merely to normalize them. Forward and backward
//! kernels allocate only their final tensor outputs; statistics are recomputed
//! per feature/row instead of retained in an unbounded tape.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain},
    value::{finite_number, FiniteFloat, NumericTensor},
};

use super::{finish, variance::exponent_product, TensorLimits};

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn rank2(input: &NumericTensor) -> Result<(usize, usize), Diagnostic> {
    if input.rank() != 2 {
        return Err(shape_error(
            "normalization requires a rank-two [rows, features] tensor",
        ));
    }
    Ok((input.shape()[0], input.shape()[1]))
}

fn affine<'a>(
    scale: &'a NumericTensor,
    bias: &'a NumericTensor,
    features: usize,
) -> Result<(&'a [FiniteFloat], &'a [FiniteFloat]), Diagnostic> {
    if scale.shape() != [features] || bias.shape() != [features] {
        return Err(shape_error(
            "normalization scale and bias must be rank-one tensors matching the feature count",
        ));
    }
    Ok((scale.cells(), bias.cells()))
}

fn epsilon(value: f64) -> Result<f64, Diagnostic> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(domain(
            Span::default(),
            "normalization epsilon must be finite and positive",
        ))
    }
}

/// Affine normalization in a coordinate system that retains the group's
/// spread without requiring its physical variance to fit in a float.
struct GroupStatistics {
    origin: f64,
    scale: f64,
    mean: f64,
    coefficient: f64,
    physical_inv: f64,
}

impl GroupStatistics {
    fn normalized(&self, value: f64) -> f64 {
        if self.scale == 0.0 {
            return 0.0;
        }
        ((value - self.origin) / self.scale - self.mean) * self.coefficient
    }
}

fn statistics(
    input: &NumericTensor,
    start: usize,
    stride: usize,
    count: usize,
    epsilon: f64,
) -> Result<GroupStatistics, Diagnostic> {
    if count == 0 {
        return Err(domain(
            Span::default(),
            "normalization requires at least one value in each normalized group",
        ));
    }
    let values = || (0..count).map(|index| input.cells()[start + index * stride].get());
    let first = input.cells()[start].get();
    let spread = values().map(|v| (v - first).abs()).fold(0.0, f64::max);
    let eps_root = epsilon.sqrt();
    if spread == 0.0 {
        return Ok(GroupStatistics {
            origin: first,
            scale: 0.0,
            mean: 0.0,
            coefficient: 0.0,
            physical_inv: 1.0 / eps_root,
        });
    }

    // Subtract before scaling to preserve differences between nearby
    // large inputs. Opposite extreme signs can overflow the difference;
    // only in that case switch to original-value scaling instead.
    let (origin, scale) = if spread.is_finite() {
        (first, spread)
    } else {
        (0.0, values().map(f64::abs).fold(0.0, f64::max))
    };
    let coordinates = || values().map(|v| (v - origin) / scale);
    let count = count as f64;
    let mean = compensated(coordinates().map(Ok), Span::default())? / count;
    let squares = coordinates().map(|value| {
        let centered = value - mean;
        Ok(centered * centered)
    });
    let scaled_std = (compensated(squares, Span::default())? / count).sqrt();

    // Combine the standard deviation and sqrt(epsilon) without ever
    // forming epsilon / scale^2, which may overflow or underflow.
    // Divide by the larger unit so both arguments stay bounded.
    let (coefficient, physical_inv) = if eps_root > scale {
        let ratio = scale / eps_root;
        let denominator = (scaled_std * ratio).hypot(1.0);
        (ratio / denominator, denominator.recip() / eps_root)
    } else {
        let denominator = scaled_std.hypot(eps_root / scale);
        let inverse = denominator.recip();
        (inverse, inverse / scale)
    };

    Ok(GroupStatistics {
        origin,
        scale,
        mean,
        coefficient,
        physical_inv,
    })
}

// dL/dx = gamma * physical_inverse * (n*g - sum_g - xhat*sum_gx) / n.
// Layer normalization has already included feature-specific gamma in g.
// Keep the ordinary arithmetic unchanged. If the centered numerator
// overflows before applying a small final scale, re-evaluate only that
// wide numerator in power-of-two coordinates.
fn input_adjoint(
    [weight, sum_g, sum_gx]: [f64; 3],
    xhat: f64,
    count: f64,
    gamma: f64,
    physical_inv: f64,
    budget: &mut Budget,
) -> Result<FiniteFloat, Diagnostic> {
    let span = Span::default();
    let centered = count * weight - sum_g - xhat * sum_gx;
    if centered.is_finite() {
        let factor = finite_number(gamma * physical_inv / count, span)?.get();
        return finite_number(factor * centered, span);
    }
    // Charge the retry's bounded exponent work separately and carry the
    // physical scale only in the final multiplication. There are no
    // new allocations or group traversals.
    budget.charge(64, span)?;
    let largest = weight.abs().max(sum_g.abs()).max(sum_gx.abs());
    // Overflow here requires at least one normal nonzero term.
    let scale = f64::from_bits(largest.to_bits() & (0x7ff << 52));
    debug_assert!(scale.is_normal());
    let reduced = count * (weight / scale) - sum_g / scale - xhat * (sum_gx / scale);
    finite_number(
        exponent_product([reduced, scale, gamma, physical_inv, count.recip()]),
        span,
    )
}

pub fn batch_norm(
    input: &NumericTensor,
    scale: &NumericTensor,
    bias: &NumericTensor,
    epsilon_value: f64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    batch_norm_with_budget(input, scale, bias, epsilon_value, &mut budget)
}

pub(crate) fn batch_norm_with_budget(
    input: &NumericTensor,
    scale: &NumericTensor,
    bias: &NumericTensor,
    epsilon_value: f64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (rows, features) = rank2(input)?;
    let (gamma, beta) = affine(scale, bias, features)?;
    let epsilon_value = epsilon(epsilon_value)?;
    if rows == 0 && features != 0 {
        return Err(domain(
            Span::default(),
            "batch normalization requires at least one row",
        ));
    }
    budget.charge(
        input.len() as u64 * 12 + features as u64 * 8,
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut output = buffer(input.len(), budget, Span::default())?;
    output.resize(input.len(), zero);
    for feature in 0..features {
        let group = statistics(input, feature, features, rows, epsilon_value)?;
        for row in 0..rows {
            let index = row * features + feature;
            let xhat = group.normalized(input.cells()[index].get());
            output[index] = finite_number(
                xhat * gamma[feature].get() + beta[feature].get(),
                Span::default(),
            )?;
        }
    }
    finish(output, input.shape())
}

pub fn batch_norm_backward(
    input: &NumericTensor,
    scale: &NumericTensor,
    bias: &NumericTensor,
    epsilon_value: f64,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor, NumericTensor), Diagnostic> {
    let mut budget = limits.budget();
    batch_norm_backward_with_budget(input, scale, bias, epsilon_value, upstream, &mut budget)
}

pub(crate) fn batch_norm_backward_with_budget(
    input: &NumericTensor,
    scale: &NumericTensor,
    bias: &NumericTensor,
    epsilon_value: f64,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor, NumericTensor), Diagnostic> {
    let (rows, features) = rank2(input)?;
    let (gamma, _) = affine(scale, bias, features)?;
    if upstream.shape() != input.shape() {
        return Err(shape_error(
            "batch normalization backward requires upstream matching input",
        ));
    }
    let epsilon_value = epsilon(epsilon_value)?;
    if rows == 0 && features != 0 {
        return Err(domain(
            Span::default(),
            "batch normalization requires at least one row",
        ));
    }
    budget.charge(
        input.len() as u64 * 28 + features as u64 * 16,
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut dx = buffer(input.len(), budget, Span::default())?;
    dx.resize(input.len(), zero);
    let mut dscale = buffer(features, budget, Span::default())?;
    let mut dbias = buffer(features, budget, Span::default())?;
    for (feature, gamma_value) in gamma.iter().enumerate() {
        let group = statistics(input, feature, features, rows, epsilon_value)?;
        let sum_g = compensated(
            (0..rows).map(|row| Ok(upstream.cells()[row * features + feature].get())),
            Span::default(),
        )?;
        let sum_gx = compensated(
            (0..rows).map(|row| {
                let index = row * features + feature;
                let xhat = group.normalized(input.cells()[index].get());
                Ok(upstream.cells()[index].get() * xhat)
            }),
            Span::default(),
        )?;
        dscale.push(finite_number(sum_gx, Span::default())?);
        dbias.push(finite_number(sum_g, Span::default())?);
        let count = rows as f64;
        for row in 0..rows {
            let index = row * features + feature;
            let g = upstream.cells()[index].get();
            let xhat = group.normalized(input.cells()[index].get());
            dx[index] = input_adjoint(
                [g, sum_g, sum_gx],
                xhat,
                count,
                gamma_value.get(),
                group.physical_inv,
                budget,
            )?;
        }
    }
    Ok((
        finish(dx, input.shape())?,
        finish(dscale, &[features])?,
        finish(dbias, &[features])?,
    ))
}

pub fn layer_norm(
    input: &NumericTensor,
    scale: &NumericTensor,
    bias: &NumericTensor,
    epsilon_value: f64,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    layer_norm_with_budget(input, scale, bias, epsilon_value, &mut budget)
}

pub(crate) fn layer_norm_with_budget(
    input: &NumericTensor,
    scale: &NumericTensor,
    bias: &NumericTensor,
    epsilon_value: f64,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (rows, features) = rank2(input)?;
    let (gamma, beta) = affine(scale, bias, features)?;
    let epsilon_value = epsilon(epsilon_value)?;
    if features == 0 && rows != 0 {
        return Err(domain(
            Span::default(),
            "layer normalization requires at least one feature",
        ));
    }
    budget.charge(input.len() as u64 * 12 + rows as u64 * 8, Span::default())?;
    let mut output = buffer(input.len(), budget, Span::default())?;
    for row in 0..rows {
        let start = row * features;
        let group = statistics(input, start, 1, features, epsilon_value)?;
        for feature in 0..features {
            let xhat = group.normalized(input.cells()[start + feature].get());
            output.push(finite_number(
                xhat * gamma[feature].get() + beta[feature].get(),
                Span::default(),
            )?);
        }
    }
    finish(output, input.shape())
}

pub fn layer_norm_backward(
    input: &NumericTensor,
    scale: &NumericTensor,
    bias: &NumericTensor,
    epsilon_value: f64,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor, NumericTensor), Diagnostic> {
    let mut budget = limits.budget();
    layer_norm_backward_with_budget(input, scale, bias, epsilon_value, upstream, &mut budget)
}

pub(crate) fn layer_norm_backward_with_budget(
    input: &NumericTensor,
    scale: &NumericTensor,
    bias: &NumericTensor,
    epsilon_value: f64,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor, NumericTensor), Diagnostic> {
    let (rows, features) = rank2(input)?;
    let (gamma, _) = affine(scale, bias, features)?;
    if upstream.shape() != input.shape() {
        return Err(shape_error(
            "layer normalization backward requires upstream matching input",
        ));
    }
    let epsilon_value = epsilon(epsilon_value)?;
    if features == 0 && rows != 0 {
        return Err(domain(
            Span::default(),
            "layer normalization requires at least one feature",
        ));
    }
    budget.charge(input.len() as u64 * 30 + rows as u64 * 12, Span::default())?;
    let zero = finite_number(0.0, Span::default())?;
    let mut dx = buffer(input.len(), budget, Span::default())?;
    dx.resize(input.len(), zero);
    let mut dscale = buffer(features, budget, Span::default())?;
    dscale.resize(features, zero);
    let mut dbias = buffer(features, budget, Span::default())?;
    dbias.resize(features, zero);
    for row in 0..rows {
        let start = row * features;
        let group = statistics(input, start, 1, features, epsilon_value)?;
        let sum_g = compensated(
            (0..features).map(|feature| {
                finite_number(
                    upstream.cells()[start + feature].get() * gamma[feature].get(),
                    Span::default(),
                )
                .map(FiniteFloat::get)
            }),
            Span::default(),
        )?;
        let sum_gx = compensated(
            (0..features).map(|feature| {
                let xhat = group.normalized(input.cells()[start + feature].get());
                finite_number(
                    upstream.cells()[start + feature].get() * gamma[feature].get() * xhat,
                    Span::default(),
                )
                .map(FiniteFloat::get)
            }),
            Span::default(),
        )?;
        let count = features as f64;
        for feature in 0..features {
            let index = start + feature;
            let g = upstream.cells()[index].get();
            let xhat = group.normalized(input.cells()[index].get());
            dscale[feature] = finite_number(dscale[feature].get() + g * xhat, Span::default())?;
            dbias[feature] = finite_number(dbias[feature].get() + g, Span::default())?;
            let weighted = finite_number(g * gamma[feature].get(), Span::default())?.get();
            dx[index] = input_adjoint(
                [weighted, sum_g, sum_gx],
                xhat,
                count,
                1.0,
                group.physical_inv,
                budget,
            )?;
        }
    }
    Ok((
        finish(dx, input.shape())?,
        finish(dscale, &[features])?,
        finish(dbias, &[features])?,
    ))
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
    fn layer_norm_zero_row_is_centered() {
        let x = t(&[1.0, 2.0, 3.0], &[1, 3]);
        let y = layer_norm(&x, &t(&[1.0; 3], &[3]), &t(&[0.0; 3], &[3]), 1e-5, LIMITS).unwrap();
        let sum: f64 = y.cells().iter().map(|v| v.get()).sum();
        assert!(sum.abs() < 1e-12);
    }
}

#[cfg(test)]
mod precision_tests {
    use super::*;

    const LIMITS: TensorLimits = TensorLimits {
        max_steps: 100_000,
        max_vector_bytes: 100_000,
    };

    fn tensor(values: &[f64], shape: &[usize]) -> NumericTensor {
        NumericTensor::new(values, shape).unwrap()
    }

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 4e-15 * expected.abs().max(f64::MIN_POSITIVE),
            "actual {actual:e}, expected {expected:e}"
        );
    }

    #[test]
    fn epsilon_dominance_does_not_overflow_for_tiny_nonzero_groups() {
        let x = 1e-200;
        let row = tensor(&[-x, x], &[1, 2]);
        let scale = tensor(&[1.0; 2], &[2]);
        let bias = tensor(&[0.0; 2], &[2]);
        let y = layer_norm(&row, &scale, &bias, 1.0, LIMITS).unwrap();
        assert_eq!(y.cells()[0].get(), -x);
        assert_eq!(y.cells()[1].get(), x);
        let upstream = tensor(&[1.0, -1.0], &[1, 2]);
        let (dx, _, _) = layer_norm_backward(&row, &scale, &bias, 1.0, &upstream, LIMITS).unwrap();
        assert_eq!(dx, upstream);

        let column = tensor(&[-x, x], &[2, 1]);
        let scale = tensor(&[1.0], &[1]);
        let bias = tensor(&[0.0], &[1]);
        let y = batch_norm(&column, &scale, &bias, 1.0, LIMITS).unwrap();
        assert_eq!(y, column);
        let upstream = tensor(&[1.0, -1.0], &[2, 1]);
        let (dx, dscale, dbias) =
            batch_norm_backward(&column, &scale, &bias, 1.0, &upstream, LIMITS).unwrap();
        assert_eq!(dx, upstream);
        assert_eq!(dscale.cells()[0].get(), -2.0 * x);
        assert_eq!(dbias.cells()[0].get(), 0.0);
    }

    #[test]
    fn nearby_large_inputs_keep_their_true_centered_spread() {
        let first = 9_007_199_254_740_992.0_f64;
        let adjacent = f64::from_bits(first.to_bits() + 1);
        let input = tensor(&[first, adjacent], &[1, 2]);
        let scale = tensor(&[1.0; 2], &[2]);
        let bias = tensor(&[0.0; 2], &[2]);
        // Exactly two units apart: centered deviations are -1 and +1,
        // with variance 1. Epsilon 3 makes the denominator exactly 2.
        let y = layer_norm(&input, &scale, &bias, 3.0, LIMITS).unwrap();
        assert_eq!(y.shape(), &[1, 2]);
        // hypot can differ by one representable step across platforms.
        for (actual, expected) in y.cells().iter().zip([-0.5_f64, 0.5]) {
            let actual = actual.get();
            assert!(
                actual.to_bits().abs_diff(expected.to_bits()) <= 1,
                "actual {actual:?}, expected {expected:?} within one ULP"
            );
        }
    }

    #[test]
    fn overflowing_physical_deviation_uses_finite_scaled_coordinates() {
        let input = tensor(&[f64::MAX, -f64::MAX], &[1, 2]);
        let scale = tensor(&[1.0; 2], &[2]);
        let bias = tensor(&[0.0; 2], &[2]);
        let y = layer_norm(&input, &scale, &bias, f64::from_bits(1), LIMITS).unwrap();
        assert_eq!(y, tensor(&[1.0, -1.0], &[1, 2]));
        let constant = tensor(&[f64::MAX; 2], &[1, 2]);
        assert_eq!(
            layer_norm(&constant, &scale, &bias, f64::from_bits(1), LIMITS).unwrap(),
            tensor(&[0.0; 2], &[1, 2]),
        );

        let tiny = tensor(&[-1e-160, 1e-160], &[1, 2]);
        let epsilon = f64::from_bits(1);
        let y = layer_norm(&tiny, &scale, &bias, epsilon, LIMITS).unwrap();
        let expected = 1e-160_f64 / 1e-160_f64.hypot(epsilon.sqrt());
        close(y.cells()[1].get(), expected);
    }
}
