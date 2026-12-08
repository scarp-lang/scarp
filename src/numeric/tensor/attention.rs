//! Memory-bounded scaled dot-product attention for rank-two or batched rank-three tensors.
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

use super::{finish, TensorLimits};

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

#[derive(Clone, Copy)]
pub(crate) struct AttentionShape {
    batches: usize,
    queries: usize,
    keys: usize,
    depth: usize,
    value_depth: usize,
    rank: usize,
    output_count: usize,
}

impl AttentionShape {
    pub(crate) fn rank(self) -> usize {
        self.rank
    }

    pub(crate) fn dimensions(self) -> [usize; 3] {
        [self.batches, self.queries, self.value_depth]
    }

    fn work(self, overhead: usize) -> Result<u64, Diagnostic> {
        self.pair_work(self.depth + self.value_depth + overhead)
    }

    fn pair_work(self, operations: usize) -> Result<u64, Diagnostic> {
        // Each shape axis is bounded; widened multiplication avoids a
        // transient narrower overflow even for a zero-width output.
        let work = (self.batches as u128)
            * (self.queries as u128)
            * (self.keys as u128)
            * (operations as u128);
        u64::try_from(work).map_err(|_| {
            Diagnostic::new(
                DiagnosticKind::ExecutionLimit,
                Span::default(),
                "attention work exceeds execution counter range",
            )
        })
    }
}

pub(crate) fn geometry(
    query: &[usize],
    key: &[usize],
    value: &[usize],
    causal: bool,
) -> Result<AttentionShape, Diagnostic> {
    let (batches, q, k, v, rank) = match (query, key, value) {
        ([_, _], [_, _], [_, _]) => (1, query, key, value, 2),
        ([qb, _, _], [kb, _, _], [vb, _, _]) if qb == kb && kb == vb => {
            (*qb, &query[1..], &key[1..], &value[1..], 3)
        }
        ([_, _, _], [_, _, _], [_, _, _]) => {
            return Err(shape_error("batched attention requires equal batch counts"));
        }
        _ => {
            return Err(shape_error(
                "attention requires three rank-two or three rank-three tensors",
            ))
        }
    };
    let queries = q[0];
    let keys = k[0];
    let depth = q[1];
    let value_depth = v[1];
    if k[1] != depth || v[0] != keys {
        return Err(shape_error(
            "attention key depth must match query depth and value rows must match keys",
        ));
    }
    if causal && queries != keys {
        return Err(shape_error(
            "causal attention requires equal query and key row counts",
        ));
    }
    if batches != 0 && queries != 0 && keys == 0 {
        return Err(domain(
            Span::default(),
            "attention requires at least one key for every query",
        ));
    }
    if batches != 0 && queries != 0 && depth == 0 {
        return Err(domain(
            Span::default(),
            "scaled attention requires a positive query/key depth",
        ));
    }
    let output_dimensions = [batches, queries, value_depth];
    let output_count = crate::value::tensor_element_count(&output_dimensions[3 - rank..])
        .ok_or_else(|| shape_error("attention output shape exceeds tensor bounds"))?;
    Ok(AttentionShape {
        batches,
        queries,
        keys,
        depth,
        value_depth,
        rank,
        output_count,
    })
}

/// Shared immutable inputs for both the primal and its replayed softmax.
/// Keep scaling and ordered summation identical for the two traversals.
struct Scores<'a> {
    query: &'a NumericTensor,
    key: &'a NumericTensor,
    depth: usize,
    scale: f64,
}

impl<'a> Scores<'a> {
    fn new(query: &'a NumericTensor, key: &'a NumericTensor, depth: usize) -> Self {
        Self {
            query,
            key,
            depth,
            scale: if depth == 0 {
                0.0
            } else {
                1.0 / (depth as f64).sqrt()
            },
        }
    }

    fn score(&self, query_row: usize, key_row: usize) -> Result<f64, Diagnostic> {
        let start_q = query_row * self.depth;
        let start_k = key_row * self.depth;
        let query = &self.query.cells()[start_q..start_q + self.depth];
        let key = &self.key.cells()[start_k..start_k + self.depth];
        let terms = query.iter().zip(key).map(|(q, k)| {
            finite_number(q.get() * (k.get() * self.scale), Span::default()).map(FiniteFloat::get)
        });
        compensated(terms, Span::default())
    }

    fn probabilities(
        &self,
        query_row: usize,
        keys_start: usize,
        active: usize,
        scratch: &mut Vec<f64>,
    ) -> Result<(), Diagnostic> {
        scratch.clear();
        let mut maximum = f64::NEG_INFINITY;
        for key_row in 0..active {
            let value = self.score(query_row, keys_start + key_row)?;
            maximum = maximum.max(value);
            scratch.push(value);
        }
        let sum = compensated(
            scratch.iter_mut().map(|slot| {
                let shifted = *slot - maximum;
                *slot = if shifted.is_finite() {
                    shifted.exp()
                } else {
                    0.0
                };
                Ok(*slot)
            }),
            Span::default(),
        )?;
        debug_assert!(sum > 0.0 && sum.is_finite());
        for value in scratch.iter_mut() {
            *value /= sum;
        }
        Ok(())
    }
}

/// Preserve the fast path's existing roundings. If two finite opposite-sign
/// derivatives overflow on subtraction, scale first. Multiplication by a
/// probability cannot overflow, and FMA avoids a second rounded product.
pub(super) fn score_adjoint(
    probability: f64,
    derivative: f64,
    mean: f64,
) -> Result<f64, Diagnostic> {
    let gap = derivative - mean;
    let value = if gap.is_finite() {
        probability * gap
    } else {
        probability.mul_add(derivative, -(probability * mean))
    };
    finite_number(value, Span::default()).map(FiniteFloat::get)
}

fn active_keys(causal: bool, query_row_in_batch: usize, keys: usize) -> usize {
    if causal {
        query_row_in_batch + 1
    } else {
        keys
    }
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
    let shape = geometry(query.shape(), key.shape(), value.shape(), causal)?;
    let dimensions = shape.dimensions();
    let output_shape = &dimensions[3 - shape.rank..];
    let AttentionShape {
        batches,
        queries,
        keys,
        depth,
        value_depth,
        output_count,
        ..
    } = shape;
    budget.charge(shape.work(10)?, Span::default())?;
    let mut output = buffer(output_count, budget, Span::default())?;
    let mut weights = buffer(if batches == 0 { 0 } else { keys }, budget, Span::default())?;
    if batches == 0 || queries == 0 || value_depth == 0 {
        return finish(output, output_shape);
    }
    let scores = Scores::new(query, key, depth);
    for query_row in 0..batches * queries {
        let keys_start = (query_row / queries) * keys;
        let active = active_keys(causal, query_row % queries, keys);
        scores.probabilities(query_row, keys_start, active, &mut weights)?;
        for column in 0..value_depth {
            let terms = (0..active).map(|key_row| {
                finite_number(
                    weights[key_row]
                        * value.cells()[(keys_start + key_row) * value_depth + column].get(),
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
    finish(output, output_shape)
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
    let [dq, dk, dv] = selected_attention_adjoints_with_budget(
        query, key, value, causal, upstream, [true; 3], budget,
    )?;
    Ok((
        dq.expect("requested query gradient"),
        dk.expect("requested key gradient"),
        dv.expect("requested value gradient"),
    ))
}

/// Compute only gradient roles that reach selected tape bindings. An
/// irrelevant bilinear product must not overflow an otherwise finite VJP.
pub(crate) fn selected_attention_adjoints_with_budget(
    query: &NumericTensor,
    key: &NumericTensor,
    value: &NumericTensor,
    causal: bool,
    upstream: &NumericTensor,
    needed: [bool; 3],
    budget: &mut Budget,
) -> Result<[Option<NumericTensor>; 3], Diagnostic> {
    let shape = geometry(query.shape(), key.shape(), value.shape(), causal)?;
    let dimensions = shape.dimensions();
    if upstream.shape() != &dimensions[3 - shape.rank..] {
        return Err(shape_error(
            "attention backward requires upstream matching forward output",
        ));
    }
    let AttentionShape {
        batches,
        queries,
        keys,
        depth,
        value_depth,
        ..
    } = shape;
    let score_gradient = needed[0] || needed[1];
    budget.charge(shape.work(10)?, Span::default())?;
    let work = if score_gradient {
        // Preserve the established conservative score-path budget.
        shape.work(12)?
    } else {
        shape.pair_work(value_depth + 1)?
    };
    budget.charge(work, Span::default())?;
    let zero = finite_number(0.0, Span::default())?;
    let mut gradient_buffer = |active: bool, len: usize| {
        if !active {
            return Ok(None);
        }
        let mut cells = buffer(len, budget, Span::default())?;
        cells.resize(len, zero);
        Ok::<_, Diagnostic>(Some(cells))
    };
    let mut dq = gradient_buffer(needed[0], query.len())?;
    let mut dk = gradient_buffer(needed[1], key.len())?;
    let mut dv = gradient_buffer(needed[2], value.len())?;
    let scratch_keys = if batches == 0 { 0 } else { keys };
    let mut weights = buffer(scratch_keys, budget, Span::default())?;
    let mut dweights = buffer(
        if score_gradient { scratch_keys } else { 0 },
        budget,
        Span::default(),
    )?;
    let scores = Scores::new(query, key, depth);
    let scale = scores.scale;
    for query_row in 0..batches * queries {
        let keys_start = (query_row / queries) * keys;
        let active = active_keys(causal, query_row % queries, keys);
        scores.probabilities(query_row, keys_start, active, &mut weights)?;
        dweights.clear();
        for (key_row, &weight) in weights.iter().take(active).enumerate() {
            if score_gradient {
                let terms = (0..value_depth).map(|column| {
                    finite_number(
                        upstream.cells()[query_row * value_depth + column].get()
                            * value.cells()[(keys_start + key_row) * value_depth + column].get(),
                        Span::default(),
                    )
                    .map(FiniteFloat::get)
                });
                dweights.push(compensated(terms, Span::default())?);
            }
            if let Some(dv) = &mut dv {
                for column in 0..value_depth {
                    let index = (keys_start + key_row) * value_depth + column;
                    let contribution = finite_number(
                        weight * upstream.cells()[query_row * value_depth + column].get(),
                        Span::default(),
                    )?
                    .get();
                    dv[index] = finite_number(dv[index].get() + contribution, Span::default())?;
                }
            }
        }
        if !score_gradient {
            continue;
        }
        let weighted = compensated(
            (0..active).map(|key_row| Ok(weights[key_row] * dweights[key_row])),
            Span::default(),
        )?;
        for key_row in 0..active {
            let dscore = score_adjoint(weights[key_row], dweights[key_row], weighted)?;
            for column in 0..depth {
                let q_index = query_row * depth + column;
                let k_index = (keys_start + key_row) * depth + column;
                let contribution = |cell: FiniteFloat| {
                    finite_number(dscore * (cell.get() * scale), Span::default())
                        .map(FiniteFloat::get)
                };
                let q_contribution = dq
                    .as_ref()
                    .map(|_| contribution(key.cells()[k_index]))
                    .transpose()?;
                let k_contribution = dk
                    .as_ref()
                    .map(|_| contribution(query.cells()[q_index]))
                    .transpose()?;
                if let (Some(dq), Some(q)) = (&mut dq, q_contribution) {
                    dq[q_index] = finite_number(dq[q_index].get() + q, Span::default())?;
                }
                if let (Some(dk), Some(k)) = (&mut dk, k_contribution) {
                    dk[k_index] = finite_number(dk[k_index].get() + k, Span::default())?;
                }
            }
        }
    }
    Ok([
        dq.map(|cells| finish(cells, query.shape())).transpose()?,
        dk.map(|cells| finish(cells, key.shape())).transpose()?,
        dv.map(|cells| finish(cells, value.shape())).transpose()?,
    ])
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
