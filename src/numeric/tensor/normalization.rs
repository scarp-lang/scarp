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

use super::{finish, TensorLimits};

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

/// Scaled mean/variance for one strided group. Returns `(input_scale,
/// mean_scaled, inverse_standard_deviation_scaled)` where the final factor is
/// applied to scaled centered inputs. Epsilon is converted to scaled units.
fn statistics(
    input: &NumericTensor,
    start: usize,
    stride: usize,
    count: usize,
    epsilon: f64,
) -> Result<(f64, f64, f64, f64), Diagnostic> {
    if count == 0 {
        return Err(domain(
            Span::default(),
            "normalization requires at least one value in each normalized group",
        ));
    }
    let input_scale = (0..count)
        .map(|index| input.cells()[start + index * stride].get().abs())
        .fold(0.0_f64, f64::max);
    if input_scale == 0.0 {
        return Ok((0.0, 0.0, 0.0, 1.0 / epsilon.sqrt()));
    }
    let scaled =
        || (0..count).map(|index| Ok(input.cells()[start + index * stride].get() / input_scale));
    let mean = compensated(scaled(), Span::default())? / count as f64;
    let squares = scaled().map(|value| {
        let centered = value? - mean;
        Ok(centered * centered)
    });
    let variance = compensated(squares, Span::default())? / count as f64;
    // epsilon / scale^2 may underflow to zero for enormous inputs; that is the
    // mathematically correct scaled limit and still leaves variance finite.
    let scaled_epsilon = (epsilon / input_scale) / input_scale;
    let denominator = finite_number((variance + scaled_epsilon).sqrt(), Span::default())?.get();
    if denominator == 0.0 {
        // This can only occur when epsilon underflows and every centered scaled
        // value is zero. In the original units epsilon still defines the result.
        return Ok((input_scale, mean, 0.0, 1.0 / epsilon.sqrt()));
    }
    let inv = 1.0 / denominator;
    Ok((input_scale, mean, inv, inv / input_scale))
}

fn normalized(value: f64, scale: f64, mean: f64, inv: f64, epsilon: f64) -> f64 {
    if scale == 0.0 {
        value / epsilon.sqrt()
    } else {
        (value / scale - mean) * inv
    }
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
        let (input_scale, mean, inv, _physical_inv) =
            statistics(input, feature, features, rows, epsilon_value)?;
        for row in 0..rows {
            let index = row * features + feature;
            let xhat = normalized(
                input.cells()[index].get(),
                input_scale,
                mean,
                inv,
                epsilon_value,
            );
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
        let (input_scale, mean, inv, physical_inv) =
            statistics(input, feature, features, rows, epsilon_value)?;
        let sum_g = compensated(
            (0..rows).map(|row| Ok(upstream.cells()[row * features + feature].get())),
            Span::default(),
        )?;
        let sum_gx = compensated(
            (0..rows).map(|row| {
                let index = row * features + feature;
                let xhat = normalized(
                    input.cells()[index].get(),
                    input_scale,
                    mean,
                    inv,
                    epsilon_value,
                );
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
            let xhat = normalized(
                input.cells()[index].get(),
                input_scale,
                mean,
                inv,
                epsilon_value,
            );
            let centered = finite_number(count * g - sum_g - xhat * sum_gx, Span::default())?.get();
            let factor =
                finite_number(gamma_value.get() * physical_inv / count, Span::default())?.get();
            dx[index] = finite_number(factor * centered, Span::default())?;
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
        let (input_scale, mean, inv, _physical_inv) =
            statistics(input, start, 1, features, epsilon_value)?;
        for feature in 0..features {
            let xhat = normalized(
                input.cells()[start + feature].get(),
                input_scale,
                mean,
                inv,
                epsilon_value,
            );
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
        let (input_scale, mean, inv, physical_inv) =
            statistics(input, start, 1, features, epsilon_value)?;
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
                let xhat = normalized(
                    input.cells()[start + feature].get(),
                    input_scale,
                    mean,
                    inv,
                    epsilon_value,
                );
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
            let xhat = normalized(
                input.cells()[index].get(),
                input_scale,
                mean,
                inv,
                epsilon_value,
            );
            dscale[feature] = finite_number(dscale[feature].get() + g * xhat, Span::default())?;
            dbias[feature] = finite_number(dbias[feature].get() + g, Span::default())?;
            let weighted = finite_number(g * gamma[feature].get(), Span::default())?.get();
            let centered =
                finite_number(count * weighted - sum_g - xhat * sum_gx, Span::default())?.get();
            let factor = physical_inv / count;
            dx[index] = finite_number(factor * centered, Span::default())?;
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
