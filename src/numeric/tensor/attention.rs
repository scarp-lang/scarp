//! Memory-bounded scaled dot-product attention for rank-two tensors.
//!
//! Attention scores are generated one query row at a time. A single reusable
//! key-length scratch buffer holds softmax probabilities, so forward execution
//! never materializes the full query-by-key score matrix. Backward recomputes
//! those probabilities and returns query, key and value gradients together.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain},
    value::{finite_number, FiniteFloat, NumericTensor},
};

use super::{finish, linear::exact_products, variance::exponent_product_ratio, TensorLimits};

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn geometry(
    query: &NumericTensor,
    key: &NumericTensor,
    value: &NumericTensor,
    causal: bool,
) -> Result<(usize, usize, usize, usize), Diagnostic> {
    if query.rank() != 2 || key.rank() != 2 || value.rank() != 2 {
        return Err(shape_error(
            "attention requires rank-two query, key and value tensors",
        ));
    }
    let queries = query.shape()[0];
    let keys = key.shape()[0];
    let depth = query.shape()[1];
    let value_depth = value.shape()[1];
    if key.shape()[1] != depth || value.shape()[0] != keys {
        return Err(shape_error(
            "attention key depth must match query depth and value rows must match keys",
        ));
    }
    if causal && queries != keys {
        return Err(shape_error(
            "causal attention requires equal query and key row counts",
        ));
    }
    if queries != 0 && keys == 0 {
        return Err(domain(
            Span::default(),
            "attention requires at least one key for every query",
        ));
    }
    if queries != 0 && depth == 0 {
        return Err(domain(
            Span::default(),
            "scaled attention requires a positive query/key depth",
        ));
    }
    Ok((queries, keys, depth, value_depth))
}

// Applying the scale to a tiny operand can erase bits before a large
// multiplier has a chance to lift their product back into range. Keep the
// existing order for normal intermediates, but scale the other operand if
// this multiplication would introduce premature subnormal rounding.
fn scaled_product(multiplier: f64, scaled_operand: f64, scale: f64) -> f64 {
    let scaled = scaled_operand * scale;
    if scaled_operand != 0.0 && scaled.abs() < f64::MIN_POSITIVE {
        (multiplier * scale) * scaled_operand
    } else {
        multiplier * scaled
    }
}

struct AttentionScores<'a> {
    query: &'a NumericTensor,
    key: &'a NumericTensor,
    depth: usize,
    scale: f64,
}

impl AttentionScores<'_> {
    fn score(
        &self,
        query_row: usize,
        key_row: usize,
        budget: &mut Budget,
    ) -> Result<f64, Diagnostic> {
        let depth = self.depth;
        let query = &self.query.cells()[query_row * depth..(query_row + 1) * depth];
        let key = &self.key.cells()[key_row * depth..(key_row + 1) * depth];
        let inputs = || query.iter().zip(key).map(|(q, k)| (q.get(), k.get()));
        let ordinary = compensated(
            inputs().map(|(q, k)| {
                finite_number(scaled_product(q, k, self.scale), Span::default())
                    .map(FiniteFloat::get)
            }),
            Span::default(),
        );
        let score = match ordinary {
            Ok(value) => return Ok(value),
            Err(_) => exact_products::scaled_dot_terms(inputs(), self.scale, budget)?,
        };
        finite_number(score, Span::default()).map(FiniteFloat::get)
    }
}

struct SoftmaxRow {
    active: usize,
    denominator: f64,
    tails: u64,
}

// Ordinary probabilities are nonnegative. A negative entry holds the
// fourth root of an exceptional, unnormalized weight. Keeping the root
// preserves information for later weighted products without a larger
// scratch buffer or recomputing exp for every value/gradient column.
fn weighted_value(encoded: f64, denominator: f64, value: f64) -> f64 {
    if encoded < 0.0 {
        let root = -encoded;
        exponent_product_ratio([value, root, root, root, root], denominator)
    } else {
        encoded * value
    }
}

fn probabilities(
    scores: &AttentionScores<'_>,
    query_row: usize,
    keys: usize,
    causal: bool,
    scratch: &mut Vec<f64>,
    budget: &mut Budget,
) -> Result<SoftmaxRow, Diagnostic> {
    scratch.clear();
    let active = if causal { query_row + 1 } else { keys };
    let mut maximum = f64::NEG_INFINITY;
    for key_row in 0..active {
        let value = scores.score(query_row, key_row, budget)?;
        maximum = maximum.max(value);
        scratch.push(value);
    }
    let sum = compensated(
        scratch.iter().map(|&value| {
            let shifted = value - maximum;
            Ok(if shifted.is_finite() {
                shifted.exp()
            } else {
                0.0
            })
        }),
        Span::default(),
    )?;
    debug_assert!(sum > 0.0 && sum.is_finite());
    let mut tails = 0;
    for value in scratch.iter_mut() {
        let shifted = *value - maximum;
        if !shifted.is_finite() {
            *value = 0.0;
            continue;
        }
        let probability = shifted.exp() / sum;
        *value = if probability < f64::MIN_POSITIVE {
            let root = (shifted * 0.25).exp();
            // A zero fourth root cannot be rescued even by multiplying
            // the original exponential by two maximum finite values.
            tails += u64::from(root != 0.0);
            -root
        } else {
            probability
        };
    }
    Ok(SoftmaxRow {
        active,
        denominator: sum,
        tails,
    })
}

fn charge_forward(
    budget: &mut Budget,
    queries: usize,
    keys: usize,
    depth: usize,
    value_depth: usize,
) -> Result<(), Diagnostic> {
    let work = (queries as u128)
        .checked_mul(keys as u128)
        .and_then(|n| n.checked_mul((depth + value_depth + 10) as u128))
        .unwrap_or(u128::MAX);
    let work = u64::try_from(work).map_err(|_| {
        Diagnostic::new(
            DiagnosticKind::ExecutionLimit,
            Span::default(),
            "attention work exceeds execution counter range",
        )
    })?;
    budget.charge(work, Span::default())
}

pub fn scaled_dot_product_attention(
    query: &NumericTensor,
    key: &NumericTensor,
    value: &NumericTensor,
    causal: bool,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    scaled_dot_product_attention_with_budget(query, key, value, causal, &mut budget)
}

pub(crate) fn scaled_dot_product_attention_with_budget(
    query: &NumericTensor,
    key: &NumericTensor,
    value: &NumericTensor,
    causal: bool,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (queries, keys, depth, value_depth) = geometry(query, key, value, causal)?;
    charge_forward(budget, queries, keys, depth, value_depth)?;
    let output_count = queries
        .checked_mul(value_depth)
        .ok_or_else(|| shape_error("attention output shape exceeds tensor bounds"))?;
    let mut output = buffer(output_count, budget, Span::default())?;
    let mut weights = buffer(keys, budget, Span::default())?;
    if queries == 0 || value_depth == 0 {
        return finish(output, &[queries, value_depth]);
    }
    let scores = AttentionScores {
        query,
        key,
        depth,
        scale: 1.0 / (depth as f64).sqrt(),
    };
    for query_row in 0..queries {
        let row = probabilities(&scores, query_row, keys, causal, &mut weights, budget)?;
        budget.charge(row.tails * 12 * value_depth as u64, Span::default())?;
        for column in 0..value_depth {
            let terms = (0..row.active).map(|key_row| {
                finite_number(
                    weighted_value(
                        weights[key_row],
                        row.denominator,
                        value.cells()[key_row * value_depth + column].get(),
                    ),
                    Span::default(),
                )
                .map(FiniteFloat::get)
            });
            output.push(finite_number(
                compensated(terms, Span::default())?,
                Span::default(),
            )?);
        }
    }
    finish(output, &[queries, value_depth])
}

pub fn scaled_dot_product_attention_backward(
    query: &NumericTensor,
    key: &NumericTensor,
    value: &NumericTensor,
    causal: bool,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<(NumericTensor, NumericTensor, NumericTensor), Diagnostic> {
    let mut budget = limits.budget();
    scaled_dot_product_attention_backward_with_budget(
        query,
        key,
        value,
        causal,
        upstream,
        &mut budget,
    )
}

pub(crate) fn scaled_dot_product_attention_backward_with_budget(
    query: &NumericTensor,
    key: &NumericTensor,
    value: &NumericTensor,
    causal: bool,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<(NumericTensor, NumericTensor, NumericTensor), Diagnostic> {
    let (queries, keys, depth, value_depth) = geometry(query, key, value, causal)?;
    if upstream.shape() != [queries, value_depth] {
        return Err(shape_error(
            "attention backward requires upstream matching forward output",
        ));
    }
    charge_forward(budget, queries, keys, depth, value_depth)?;
    budget.charge(
        (queries as u64)
            .saturating_mul(keys as u64)
            .saturating_mul((depth + value_depth + 12) as u64),
        Span::default(),
    )?;
    let zero = finite_number(0.0, Span::default())?;
    let mut dq = buffer(query.len(), budget, Span::default())?;
    let mut dk = buffer(key.len(), budget, Span::default())?;
    let mut dv = buffer(value.len(), budget, Span::default())?;
    dq.resize(query.len(), zero);
    dk.resize(key.len(), zero);
    dv.resize(value.len(), zero);
    let mut weights = buffer(keys, budget, Span::default())?;
    let mut dweights = buffer(keys, budget, Span::default())?;
    let scale = if depth == 0 {
        0.0
    } else {
        1.0 / (depth as f64).sqrt()
    };
    let scores = AttentionScores {
        query,
        key,
        depth,
        scale,
    };
    for query_row in 0..queries {
        let row = probabilities(&scores, query_row, keys, causal, &mut weights, budget)?;
        budget.charge(
            row.tails * (12 * (value_depth as u64 + 1) + 40 * depth as u64),
            Span::default(),
        )?;
        dweights.clear();
        for (key_row, &weight) in weights.iter().take(row.active).enumerate() {
            let terms = (0..value_depth).map(|column| {
                finite_number(
                    upstream.cells()[query_row * value_depth + column].get()
                        * value.cells()[key_row * value_depth + column].get(),
                    Span::default(),
                )
                .map(FiniteFloat::get)
            });
            dweights.push(compensated(terms, Span::default())?);
            for column in 0..value_depth {
                let index = key_row * value_depth + column;
                let contribution = finite_number(
                    weighted_value(
                        weight,
                        row.denominator,
                        upstream.cells()[query_row * value_depth + column].get(),
                    ),
                    Span::default(),
                )?
                .get();
                dv[index] = finite_number(dv[index].get() + contribution, Span::default())?;
            }
        }
        let weighted = compensated(
            (0..row.active).map(|key_row| {
                Ok(weighted_value(
                    weights[key_row],
                    row.denominator,
                    dweights[key_row],
                ))
            }),
            Span::default(),
        )?;
        for key_row in 0..row.active {
            let weight = weights[key_row];
            let direct = dweights[key_row] - weighted;
            let (direction, factor) = if direct.is_finite() {
                (direct, 1.0)
            } else {
                // Overflow requires large opposite signs. Halving both
                // terms keeps the difference finite without losing low bits.
                (dweights[key_row] * 0.5 - weighted * 0.5, 2.0)
            };
            let dscore = if weight < 0.0 {
                0.0
            } else {
                finite_number((weight * factor) * direction, Span::default())?.get()
            };
            let contribution = |cell| {
                let value = if weight < 0.0 {
                    let root = -weight;
                    exponent_product_ratio(
                        [direction, cell, factor, scale, root, root, root, root],
                        row.denominator,
                    )
                } else {
                    scaled_product(dscore, cell, scale)
                };
                finite_number(value, Span::default()).map(FiniteFloat::get)
            };
            for column in 0..depth {
                let q_index = query_row * depth + column;
                let k_index = key_row * depth + column;
                let q_contribution = contribution(key.cells()[k_index].get())?;
                let k_contribution = contribution(query.cells()[q_index].get())?;
                dq[q_index] = finite_number(dq[q_index].get() + q_contribution, Span::default())?;
                dk[k_index] = finite_number(dk[k_index].get() + k_contribution, Span::default())?;
            }
        }
    }
    Ok((
        finish(dq, query.shape())?,
        finish(dk, key.shape())?,
        finish(dv, value.shape())?,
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
    fn uniform_scores_average_values() {
        let q = t(&[0.0, 0.0], &[1, 2]);
        let k = t(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
        let v = t(&[2.0, 4.0, 6.0, 8.0], &[2, 2]);
        assert_eq!(
            scaled_dot_product_attention(&q, &k, &v, false, LIMITS).unwrap(),
            t(&[4.0, 6.0], &[1, 2])
        );
    }
}
