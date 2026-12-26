//! Additional differentiable tensor reductions.
//!
//! These kernels reduce one explicit axis without materializing a transposed
//! tensor. Max/min use a deterministic first-occurrence tie rule so their VJP
//! is reproducible. L2 norm uses scale-normalized squares to avoid overflowing
//! an intermediate norm when the final norm is representable.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, compensated, domain, length_error},
    value::{finite_number, NumericTensor, MAX_TENSOR_RANK},
};

use super::{finish, TensorLimits};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorReduction {
    Maximum,
    Minimum,
    L1Norm,
    L2Norm,
}

fn shape_error(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::VectorLength, Span::default(), message)
}

fn output_shape(
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
) -> Result<([usize; MAX_TENSOR_RANK], usize), Diagnostic> {
    if axis >= input.rank() {
        return Err(shape_error(
            "tensor reduction axis is outside the input rank",
        ));
    }
    let mut shape = [0; MAX_TENSOR_RANK];
    if keep_dims {
        shape[..input.rank()].copy_from_slice(input.shape());
        shape[axis] = 1;
        Ok((shape, input.rank()))
    } else {
        shape[..axis].copy_from_slice(&input.shape()[..axis]);
        shape[axis..input.rank() - 1].copy_from_slice(&input.shape()[axis + 1..]);
        Ok((shape, input.rank() - 1))
    }
}

fn count(shape: &[usize]) -> Result<usize, Diagnostic> {
    crate::value::tensor_element_count(shape).ok_or_else(|| length_error(Span::default()))
}

fn outer_inner(shape: &[usize], axis: usize) -> Result<(usize, usize), Diagnostic> {
    Ok((count(&shape[..axis])?, count(&shape[axis + 1..])?))
}

fn charge_work(
    budget: &mut Budget,
    output_count: usize,
    axis_extent: usize,
    operation: TensorReduction,
) -> Result<(), Diagnostic> {
    let per_term = match operation {
        TensorReduction::Maximum | TensorReduction::Minimum => 2,
        TensorReduction::L1Norm => 3,
        TensorReduction::L2Norm => 6,
    };
    let work = output_count
        .checked_mul(axis_extent.max(1))
        .and_then(|n| n.checked_mul(per_term))
        .and_then(|n| n.checked_add(output_count))
        .ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::ExecutionLimit,
                Span::default(),
                "tensor reduction work overflow",
            )
        })?;
    budget.charge(work as u64, Span::default())
}

pub fn reduce_axis(
    operation: TensorReduction,
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    reduce_axis_with_budget(operation, input, axis, keep_dims, &mut budget)
}

pub(crate) fn reduce_axis_with_budget(
    operation: TensorReduction,
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (shape, rank) = output_shape(input, axis, keep_dims)?;
    let shape = &shape[..rank];
    let output_count = count(shape)?;
    if output_count == 0 {
        // A non-reduced zero axis leaves no slices to visit. An unused
        // prefix or suffix product can exceed the nonempty tensor limit.
        return finish(Vec::new(), shape);
    }
    let extent = input.shape()[axis];
    if extent == 0 {
        return Err(domain(
            Span::default(),
            "maximum, minimum and norm reductions require a nonempty reduced axis",
        ));
    }
    let (outer, inner) = outer_inner(input.shape(), axis)?;
    charge_work(budget, output_count, extent, operation)?;
    let mut output = buffer(output_count, budget, Span::default())?;
    debug_assert_eq!(output_count, outer * inner);
    for outer_index in 0..outer {
        for inner_index in 0..inner {
            let first = outer_index * extent * inner + inner_index;
            let value = match operation {
                TensorReduction::Maximum | TensorReduction::Minimum => {
                    let selected = extreme_index(
                        input,
                        first,
                        inner,
                        extent,
                        operation == TensorReduction::Maximum,
                    );
                    input.cells()[selected].get()
                }
                TensorReduction::L1Norm => {
                    let terms = (0..extent)
                        .map(|offset| Ok(input.cells()[first + offset * inner].get().abs()));
                    compensated(terms, Span::default())?
                }
                TensorReduction::L2Norm => {
                    let (scale, normalized) = l2_components(input, first, inner, extent)?;
                    scale * normalized
                }
            };
            output.push(finite_number(value, Span::default())?);
        }
    }
    finish(output, shape)
}

// Choose the same source cell in both passes. Strict comparison preserves
// the first occurrence of every tie, including the sign bit of signed zero.
fn extreme_index(
    input: &NumericTensor,
    first: usize,
    inner: usize,
    extent: usize,
    maximum: bool,
) -> usize {
    let cells = input.cells();
    let mut selected = first;
    let mut best = cells[first].get();
    for offset in 1..extent {
        let index = first + offset * inner;
        let candidate = cells[index].get();
        let better = if maximum {
            candidate > best
        } else {
            candidate < best
        };
        if better {
            best = candidate;
            selected = index;
        }
    }
    selected
}

fn l2_components(
    input: &NumericTensor,
    first: usize,
    inner: usize,
    extent: usize,
) -> Result<(f64, f64), Diagnostic> {
    let scale = (0..extent)
        .map(|offset| input.cells()[first + offset * inner].get().abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok((0.0, 0.0));
    }
    let squares = (0..extent).map(|offset| {
        let value = input.cells()[first + offset * inner].get() / scale;
        Ok(value * value)
    });
    let normalized = compensated(squares, Span::default())?.sqrt();
    Ok((scale, normalized))
}

// Split a positive finite value into a significand in [1, 2) and an
// unrestricted base-2 exponent. Multiplication by 2^52 normalizes all
// nonzero subnormals exactly before extracting the floating-point fields.
fn positive_binary_parts(value: f64) -> (f64, i32) {
    debug_assert!(value.is_finite() && value > 0.0);
    const FRACTION: u64 = (1_u64 << 52) - 1;
    let (bits, offset) = if value < f64::MIN_POSITIVE {
        ((value * 4_503_599_627_370_496.0).to_bits(), 52)
    } else {
        (value.to_bits(), 0)
    };
    let fraction = f64::from_bits((bits & FRACTION) | 1.0_f64.to_bits());
    (fraction, (bits >> 52) as i32 - 1023 - offset)
}

fn normal_power_of_two(exponent: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&exponent));
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

fn l2_gradient_cell(x: f64, upstream: f64, scale: f64, normalized: f64) -> f64 {
    let direction = (x / scale) / normalized;
    if direction.is_normal() || x == 0.0 {
        return upstream * direction;
    }

    // A subnormal direction may round substantially, or to zero, before
    // multiplying by upstream. Combine exponents separately so neither an
    // overflowing norm/product nor a prematurely underflowing ratio is needed.
    let (x_frac, x_exp) = positive_binary_parts(x.abs());
    let (g_frac, g_exp) = positive_binary_parts(upstream.abs());
    let (scale_frac, scale_exp) = positive_binary_parts(scale);
    let (fraction, adjustment) =
        positive_binary_parts(((g_frac / scale_frac) * x_frac) / normalized);
    let exponent = x_exp + g_exp - scale_exp + adjustment;
    let magnitude = match exponent {
        ..=-1076 => 0.0,
        -1075..=-1023 => {
            // Scale exactly into [2^-53, 1), then round once into the
            // subnormal output range, including a tie at half a unit.
            (fraction * normal_power_of_two(exponent + 1022)) * f64::MIN_POSITIVE
        }
        _ => fraction * normal_power_of_two(exponent),
    };
    if x.is_sign_negative() != upstream.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

pub fn reduce_axis_backward(
    operation: TensorReduction,
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    let mut budget = limits.budget();
    reduce_axis_backward_with_budget(operation, input, axis, keep_dims, upstream, &mut budget)
}

pub(crate) fn reduce_axis_backward_with_budget(
    operation: TensorReduction,
    input: &NumericTensor,
    axis: usize,
    keep_dims: bool,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let (shape, rank) = output_shape(input, axis, keep_dims)?;
    if upstream.shape() != &shape[..rank] {
        return Err(shape_error(
            "tensor reduction backward requires the exact forward output shape",
        ));
    }
    let output_count = upstream.len();
    if output_count == 0 {
        // The exact upstream shape has a non-reduced zero axis, so
        // the original gradient shape is empty too.
        return finish(Vec::new(), input.shape());
    }
    let extent = input.shape()[axis];
    if extent == 0 {
        return Err(domain(
            Span::default(),
            "maximum, minimum and norm reductions require a nonempty reduced axis",
        ));
    }
    let (outer, inner) = outer_inner(input.shape(), axis)?;
    // One full input pass plus the forward-style scan needed for extrema/norms.
    charge_work(budget, output_count, extent, operation)?;
    budget.charge(input.len() as u64 * 4, Span::default())?;
    let mut gradient = buffer(input.len(), budget, Span::default())?;
    gradient.resize(input.len(), finite_number(0.0, Span::default())?);
    debug_assert_eq!(output_count, outer * inner);
    for outer_index in 0..outer {
        for inner_index in 0..inner {
            let output_index = outer_index * inner + inner_index;
            let g = upstream.cells()[output_index].get();
            if g == 0.0 {
                continue;
            }
            let first = outer_index * extent * inner + inner_index;
            match operation {
                TensorReduction::Maximum | TensorReduction::Minimum => {
                    let selected = extreme_index(
                        input,
                        first,
                        inner,
                        extent,
                        operation == TensorReduction::Maximum,
                    );
                    gradient[selected] = finite_number(g, Span::default())?;
                }
                TensorReduction::L1Norm => {
                    for offset in 0..extent {
                        let index = first + offset * inner;
                        let x = input.cells()[index].get();
                        let contribution = if x > 0.0 {
                            g
                        } else if x < 0.0 {
                            -g
                        } else {
                            0.0
                        };
                        gradient[index] = finite_number(contribution, Span::default())?;
                    }
                }
                TensorReduction::L2Norm => {
                    let (scale, normalized) = l2_components(input, first, inner, extent)?;
                    if scale == 0.0 {
                        continue;
                    }
                    for offset in 0..extent {
                        let index = first + offset * inner;
                        let contribution =
                            l2_gradient_cell(input.cells()[index].get(), g, scale, normalized);
                        gradient[index] = finite_number(contribution, Span::default())?;
                    }
                }
            }
        }
    }
    finish(gradient, input.shape())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(values: &[f64], shape: &[usize]) -> NumericTensor {
        NumericTensor::new(values, shape).unwrap()
    }

    const LIMITS: TensorLimits = TensorLimits {
        max_steps: 1_000_000,
        max_vector_bytes: 1_000_000,
    };

    #[test]
    fn tie_breaks_choose_first_extremum() {
        let input = tensor(&[2.0, 2.0, 1.0], &[3]);
        let upstream = tensor(&[1.0], &[]);
        assert_eq!(
            reduce_axis_backward(
                TensorReduction::Maximum,
                &input,
                0,
                false,
                &upstream,
                LIMITS
            )
            .unwrap(),
            tensor(&[1.0, 0.0, 0.0], &[3])
        );
    }
}
