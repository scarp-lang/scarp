//! Trainable rank-two batch and layer normalization.
//!
//! Statistics are evaluated in scale-normalized coordinates. This avoids
//! squaring huge finite values merely to normalize them. Forward and backward
//! kernels normally allocate only their output tensors. An exceptional affine
//! adjoint replay may reserve one budgeted scratch tensor of normalized cells.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain},
    value::{finite_number, FiniteFloat, NumericTensor},
};

use super::{
    exact_sum::sum_with_overflow_fallback, finish, linear::exact_products,
    variance::exponent_product, TensorLimits,
};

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

fn affine_value(normalized: f64, scale: f64, bias: f64) -> Result<FiniteFloat, Diagnostic> {
    let product = normalized * scale;
    let value = if product.is_finite() {
        // Keep the existing two rounding steps on the ordinary path.
        product + bias
    } else {
        // The product may exceed the float range even when an opposing
        // bias brings the final result back into range.
        normalized.mul_add(scale, bias)
    };
    finite_number(value, Span::default())
}

fn batch_input_gradient(
    centered: f64,
    scale: f64,
    inverse_std: f64,
    count: f64,
) -> Result<FiniteFloat, Diagnostic> {
    let factor = scale * inverse_std / count;
    let value = if factor.is_normal() || scale == 0.0 {
        factor * centered
    } else if centered == 0.0 {
        // A zero centered gradient is zero even if the factor overflowed.
        scale * centered
    } else {
        // Keep the four bounded factors separate until the final scaling.
        // The final product can be normal even if the factor was zero or infinite.
        exponent_product([centered, scale, inverse_std, count.recip()])
    };
    finite_number(value, Span::default())
}

fn batch_gradient_sum(
    cotangents: impl ExactSizeIterator<Item = f64> + Clone,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    sum_with_overflow_fallback(cotangents, budget, Span::default()).map(FiniteFloat::get)
}

fn batch_gradient_dot(
    terms: impl ExactSizeIterator<Item = (f64, f64)> + Clone,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    let span = Span::default();
    if let Ok(value) = compensated(terms.clone().map(|(g, x)| Ok(g * x)), span) {
        return Ok(value);
    }
    let count = terms.len();
    exact_products::bounded_dot_terms(terms, count, budget)
}

fn batch_gradient_cell(
    gradient: f64,
    normalized: f64,
    totals: [f64; 2],
    scale: f64,
    inverse_std: f64,
    count: f64,
    budget: &mut Budget,
) -> Result<FiniteFloat, Diagnostic> {
    let span = Span::default();
    let [sum_g, sum_gx] = totals;
    let centered = count * gradient - sum_g - normalized * sum_gx;
    if centered.is_finite() {
        return batch_input_gradient(centered, scale, inverse_std, count);
    }
    if scale == 0.0 {
        // The scale output is still computed independently; only the input
        // gradient vanishes when this feature's affine multiplier is zero.
        return finite_number(0.0, span);
    }

    // In the exceptional range divide before combining. A quarter-scale
    // accumulator leaves headroom even if centering would exceed MAX.
    // The factor of four is restored only as part of the final product.
    let portion = 0.25 / count;
    let terms = [
        (gradient, 0.25),
        (-sum_g, portion),
        (-sum_gx, normalized * portion),
    ];
    let residual = exact_products::bounded_dot_terms(terms.into_iter(), terms.len(), budget)?;
    finite_number(exponent_product([residual, 4.0, scale, inverse_std]), span)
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
            output[index] = affine_value(xhat, gamma[feature].get(), beta[feature].get())?;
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
        let sum_g = batch_gradient_sum(
            (0..rows).map(|row| upstream.cells()[row * features + feature].get()),
            budget,
        )?;
        let sum_gx = batch_gradient_dot(
            (0..rows).map(|row| {
                let index = row * features + feature;
                let xhat = group.normalized(input.cells()[index].get());
                (upstream.cells()[index].get(), xhat)
            }),
            budget,
        )?;
        dscale.push(finite_number(sum_gx, Span::default())?);
        dbias.push(finite_number(sum_g, Span::default())?);
        let count = rows as f64;
        for row in 0..rows {
            let index = row * features + feature;
            let g = upstream.cells()[index].get();
            let xhat = group.normalized(input.cells()[index].get());
            dx[index] = batch_gradient_cell(
                g,
                xhat,
                [sum_g, sum_gx],
                gamma_value.get(),
                group.physical_inv,
                count,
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
            output.push(affine_value(
                xhat,
                gamma[feature].get(),
                beta[feature].get(),
            )?);
        }
    }
    finish(output, input.shape())
}

fn replay_layer_affine_adjoint(
    input: &NumericTensor,
    upstream: &NumericTensor,
    epsilon_value: f64,
    dscale: &mut [FiniteFloat],
    dbias: &mut [FiniteFloat],
    budget: &mut Budget,
) -> Result<(), Diagnostic> {
    let span = Span::default();
    let rows = input.shape()[0];
    let features = input.shape()[1];
    // Recompute each group's statistics once before processing the
    // strided columns. Account for the scratch cells separately from
    // the three parameter/input gradient outputs.
    budget.charge(input.len() as u64 * 18 + rows as u64 * 8, span)?;
    let mut normalized = buffer(input.len(), budget, span)?;
    for row in 0..rows {
        let start = row * features;
        let group = statistics(input, start, 1, features, epsilon_value)?;
        for cell in &input.cells()[start..start + features] {
            normalized.push(finite_number(group.normalized(cell.get()), span)?);
        }
    }

    for feature in 0..features {
        let pairs = || {
            (0..rows).map(|row| {
                let index = row * features + feature;
                (upstream.cells()[index].get(), normalized[index].get())
            })
        };
        let scale_sum = pairs().try_fold(0.0, |total, (g, x)| {
            FiniteFloat::new(total + g * x).map(FiniteFloat::get)
        });
        let bias_sum = pairs().try_fold(0.0, |total, (g, _)| {
            FiniteFloat::new(total + g).map(FiniteFloat::get)
        });
        // Keep the original source-order accumulation for unaffected
        // lanes. On overflow, replay only their own contributing column.
        dscale[feature] = match scale_sum {
            Some(value) => finite_number(value, span)?,
            None => finite_number(
                exact_products::bounded_dot_terms(pairs(), rows, budget)?,
                span,
            )?,
        };
        dbias[feature] = match bias_sum {
            Some(value) => finite_number(value, span)?,
            None => sum_with_overflow_fallback(pairs().map(|(g, _)| g), budget, span)?,
        };
    }
    Ok(())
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
    let mut retry_affine = false;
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
            if !retry_affine {
                let scale_sum = FiniteFloat::new(dscale[feature].get() + g * xhat);
                let bias_sum = FiniteFloat::new(dbias[feature].get() + g);
                if let (Some(scale_sum), Some(bias_sum)) = (scale_sum, bias_sum) {
                    dscale[feature] = scale_sum;
                    dbias[feature] = bias_sum;
                } else {
                    retry_affine = true;
                }
            }
            let weighted = finite_number(g * gamma[feature].get(), Span::default())?.get();
            let centered =
                finite_number(count * weighted - sum_g - xhat * sum_gx, Span::default())?.get();
            let factor = group.physical_inv / count;
            dx[index] = finite_number(factor * centered, Span::default())?;
        }
    }
    if retry_affine {
        replay_layer_affine_adjoint(
            input,
            upstream,
            epsilon_value,
            &mut dscale,
            &mut dbias,
            budget,
        )?;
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
