//! Additional finite, differentiable elementwise tensor mathematics.
//!
//! These operations share the tensor payload/work budget and preserve the input
//! shape exactly. Reverse calls are explicit vector-Jacobian products; no
//! forward-output cache is retained between calls.

use super::{finish, TensorLimits};
use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, domain},
    value::{finite_number, FiniteFloat, NumericTensor},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorMathUnary {
    Abs,
    Sqrt,
    Cbrt,
    Sin,
    Cos,
    Atan,
    Asinh,
    Expm1,
    Ln1p,
    Log2,
    Log10,
    Reciprocal,
    Swish,
    Elu,
    LeakyRelu,
    Softsign,
    Gelu,
}

impl TensorMathUnary {
    pub(crate) fn named(name: &str) -> Option<Self> {
        Some(match name {
            "tensor_abs" => Self::Abs,
            "tensor_sqrt" => Self::Sqrt,
            "tensor_cbrt" => Self::Cbrt,
            "tensor_sin" => Self::Sin,
            "tensor_cos" => Self::Cos,
            "tensor_atan" => Self::Atan,
            "tensor_asinh" => Self::Asinh,
            "tensor_expm1" => Self::Expm1,
            "tensor_ln1p" => Self::Ln1p,
            "tensor_log2" => Self::Log2,
            "tensor_log10" => Self::Log10,
            "tensor_reciprocal" => Self::Reciprocal,
            "tensor_swish" => Self::Swish,
            "tensor_elu" => Self::Elu,
            "tensor_leaky_relu" => Self::LeakyRelu,
            "tensor_softsign" => Self::Softsign,
            "tensor_gelu" => Self::Gelu,
            _ => return None,
        })
    }
}

// The first binary64 value above 53 * ln(2) is where the
// positive sigmoid starts saturating to one in the staged formula.
const SWISH_SATURATION_START: f64 = 36.736_800_569_677_11;

fn swish_saturated_weight(x: f64, g: f64) -> Option<f64> {
    let z = (-x).exp();
    let denominator = 1.0 + z;
    if denominator != 1.0 {
        return None;
    }
    // The exact slope is 1 + z * (x - 1 - z) / (1 + z)^2.
    // Keep the correction separate until its weighted, fused sum.
    let correction = z * (x - 1.0 - z) / (denominator * denominator);
    const GUARD: f64 = 32.0 * f64::EPSILON;
    let low = g.mul_add(correction * (1.0 - GUARD), g);
    let high = g.mul_add(correction * (1.0 + GUARD), g);
    // Leave ambiguous rounding and overflow to the published path.
    if low.is_finite() && low.to_bits() == high.to_bits() {
        Some(low)
    } else {
        None
    }
}

fn charge(budget: &mut Budget, count: usize, per_cell: u64) -> Result<(), Diagnostic> {
    let work = (count as u64).checked_mul(per_cell).ok_or_else(|| {
        Diagnostic::new(
            crate::diagnostics::DiagnosticKind::ExecutionLimit,
            Span::default(),
            "tensor math work estimate overflow",
        )
    })?;
    budget.charge(work, Span::default())
}

// Below ln(MIN_POSITIVE), rounding the local derivative before weighting
// can discard significant bits or the entire result. Keep each exponential
// factor normal and combine the cotangent first.
const EXP_TAIL_START: f64 = -708.396_418_532_264_1;
const EXP_NEG_512: f64 = 4.377_491_037_053_051e-223;

fn weighted_exp_tail(x: f64, weight: f64) -> f64 {
    // Even f64::MAX * exp(-1500) is less than half a minimum subnormal.
    if x < -1500.0 {
        return weight * 0.0;
    }
    let scaled = weight * EXP_NEG_512;
    if x >= -1024.0 {
        scaled * (x + 512.0).exp()
    } else {
        // Keep the smallest fixed factor last so rounding a subnormal
        // intermediate cannot erase or create a final minimum unit.
        (scaled * (x + 1024.0).exp()) * EXP_NEG_512
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

const GELU_A: f64 = 0.797_884_560_802_865_4; // sqrt(2/pi)
const GELU_B: f64 = 0.044_715;

fn gelu_negative_exponential(x: f64) -> f64 {
    // (1 + tanh(u)) / 2 = exp(2u) / (1 + exp(2u)).
    // This avoids subtracting two nearly equal numbers when u is negative.
    let inner = GELU_A * (x + GELU_B * x * x * x);
    (2.0 * inner).exp()
}

fn gelu_forward(x: f64) -> f64 {
    // Preserve the explicit saturation at |x| >= 8, which also keeps
    // extreme finite inputs out of the cubic.
    if x >= 8.0 {
        return x;
    }
    if x <= -8.0 {
        return 0.0;
    }
    if x <= -4.0 {
        let e = gelu_negative_exponential(x);
        return x * (e / (1.0 + e));
    }
    let inner = GELU_A * (x + GELU_B * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

fn gelu_derivative(x: f64) -> f64 {
    if x >= 8.0 {
        return 1.0;
    }
    if x <= -8.0 {
        return 0.0;
    }
    let x2 = x * x;
    let inner = GELU_A * (x + GELU_B * x2 * x);
    let tanh = inner.tanh();
    let sech2 = 1.0 - tanh * tanh;
    0.5 * (1.0 + tanh) + 0.5 * x * sech2 * GELU_A * (1.0 + 3.0 * GELU_B * x2)
}

fn gelu_shoulder_backward(
    input: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let span = Span::default();
    charge(budget, input.len(), 20)?;
    let mut output = buffer(input.len(), budget, span)?;
    for (value, cotangent) in input.cells().iter().zip(upstream.cells()) {
        let x = value.get();
        let g = cotangent.get();
        let weighted = if g == 0.0 {
            0.0
        } else if x > -8.0 && x <= -4.0 {
            let e = gelu_negative_exponential(x);
            let denominator = 1.0 + e;
            let inner_derivative = GELU_A * (1.0 + 3.0 * GELU_B * (x * x));
            let slope = (e / denominator) * (1.0 + (2.0 * x * inner_derivative) / denominator);
            let weighted = g * slope;
            if weighted.abs().to_bits() <= 1 {
                // The polynomial and exponential are rounded. Around the
                // zero/minimum-subnormal tie they cannot reliably decide the
                // correct number of units. Keep the published result there.
                charge(budget, 1, 5)?;
                const HALF_UNIT: f64 = f64::EPSILON * 0.5;
                const TIE_MARGIN: f64 = 256.0 * f64::EPSILON * HALF_UNIT;
                let scaled = (g * (1.0 / f64::MIN_POSITIVE)) * slope;
                if (scaled.abs() - HALF_UNIT).abs() <= TIE_MARGIN {
                    g * gelu_derivative(x)
                } else {
                    weighted
                }
            } else {
                weighted
            }
        } else {
            g * gelu_derivative(x)
        };
        output.push(finite_number(weighted, span)?);
    }
    finish(output, input.shape())
}

fn forward_cell(operation: TensorMathUnary, x: f64, span: Span) -> Result<FiniteFloat, Diagnostic> {
    let value = match operation {
        TensorMathUnary::Abs => x.abs(),
        TensorMathUnary::Sqrt => {
            if x < 0.0 {
                return Err(domain(span, "tensor sqrt requires nonnegative input"));
            }
            x.sqrt()
        }
        TensorMathUnary::Cbrt => x.cbrt(),
        TensorMathUnary::Sin => x.sin(),
        TensorMathUnary::Cos => x.cos(),
        TensorMathUnary::Atan => x.atan(),
        TensorMathUnary::Asinh => {
            // Older libm implementations can overflow inside asinh for large
            // finite magnitudes. Beyond 2^28, the logarithmic approximation
            // differs by less than one f64 rounding unit.
            if x.abs() >= 268_435_456.0 {
                (x.abs().ln() + std::f64::consts::LN_2).copysign(x)
            } else {
                x.asinh()
            }
        }
        TensorMathUnary::Expm1 => x.exp_m1(),
        TensorMathUnary::Ln1p => {
            if x <= -1.0 {
                return Err(domain(span, "tensor ln1p requires input greater than -1"));
            }
            x.ln_1p()
        }
        TensorMathUnary::Log2 => {
            if x <= 0.0 {
                return Err(domain(span, "tensor log2 requires positive input"));
            }
            x.log2()
        }
        TensorMathUnary::Log10 => {
            if x <= 0.0 {
                return Err(domain(span, "tensor log10 requires positive input"));
            }
            x.log10()
        }
        TensorMathUnary::Reciprocal => {
            if x == 0.0 {
                return Err(domain(span, "tensor reciprocal requires nonzero input"));
            }
            1.0 / x
        }
        TensorMathUnary::Swish => {
            // Below ln(MIN_POSITIVE), rounding sigmoid before multiplying
            // by x can erase the whole result. The sigmoid denominator
            // rounds to one here. Split exp(x) into two normal factors
            // for every representable tail, and let the final product round.
            if x < -708.396_418_532_264_1 {
                let half_exp = (0.5 * x).exp();
                (x * half_exp) * half_exp
            } else {
                x * sigmoid(x)
            }
        }
        TensorMathUnary::Elu => {
            if x >= 0.0 {
                x
            } else {
                x.exp_m1()
            }
        }
        TensorMathUnary::LeakyRelu => {
            if x >= 0.0 {
                x
            } else {
                0.01 * x
            }
        }
        TensorMathUnary::Softsign => {
            let denominator = 1.0 + x.abs();
            x / denominator
        }
        TensorMathUnary::Gelu => gelu_forward(x),
    };
    finite_number(value, span)
}

fn derivative(
    operation: TensorMathUnary,
    x: f64,
    forward: f64,
    span: Span,
) -> Result<f64, Diagnostic> {
    let value = match operation {
        TensorMathUnary::Abs => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        TensorMathUnary::Sqrt => {
            if x < 0.0 {
                return Err(domain(span, "tensor sqrt requires nonnegative input"));
            }
            if x == 0.0 {
                return Err(domain(span, "tensor sqrt derivative is not finite at zero"));
            }
            0.5 / forward
        }
        TensorMathUnary::Cbrt => {
            if x == 0.0 {
                return Err(domain(span, "tensor cbrt derivative is not finite at zero"));
            }
            1.0 / (3.0 * forward * forward)
        }
        TensorMathUnary::Sin => x.cos(),
        TensorMathUnary::Cos => -x.sin(),
        TensorMathUnary::Atan => {
            if x.abs() > 1.0 {
                let inverse = 1.0 / x;
                let square = inverse * inverse;
                square / (1.0 + square)
            } else {
                1.0 / (1.0 + x * x)
            }
        }
        TensorMathUnary::Asinh => {
            // hypot avoids x*x overflow for very large finite x.
            1.0 / x.hypot(1.0)
        }
        TensorMathUnary::Expm1 => x.exp(),
        TensorMathUnary::Ln1p => {
            if x <= -1.0 {
                return Err(domain(span, "tensor ln1p requires input greater than -1"));
            }
            1.0 / (1.0 + x)
        }
        TensorMathUnary::Log2 => {
            if x <= 0.0 {
                return Err(domain(span, "tensor log2 requires positive input"));
            }
            (1.0 / std::f64::consts::LN_2) / x
        }
        TensorMathUnary::Log10 => {
            if x <= 0.0 {
                return Err(domain(span, "tensor log10 requires positive input"));
            }
            (1.0 / std::f64::consts::LN_10) / x
        }
        TensorMathUnary::Reciprocal => {
            if x == 0.0 {
                return Err(domain(span, "tensor reciprocal requires nonzero input"));
            }
            -forward / x
        }
        TensorMathUnary::Swish => {
            let s = sigmoid(x);
            s + x * s * (1.0 - s)
        }
        TensorMathUnary::Elu => {
            if x >= 0.0 {
                1.0
            } else {
                x.exp()
            }
        }
        TensorMathUnary::LeakyRelu => {
            if x >= 0.0 {
                1.0
            } else {
                0.01
            }
        }
        TensorMathUnary::Softsign => {
            let reciprocal = 1.0 / (1.0 + x.abs());
            reciprocal * reciprocal
        }
        TensorMathUnary::Gelu => gelu_derivative(x),
    };
    finite_number(value, span).map(FiniteFloat::get)
}

// The failed unweighted slope implies 0 < x < 2^-1023, so
// x = n * 2^-1074 with integer n < 2^51. At the round-to-nearest overflow
// midpoint, |g| * 2^50 / n = (1 - 2^-54) * ln(base).
fn log_vjp_overflows(x: f64, g: f64, base: TensorMathUnary) -> bool {
    let weight_bits = g.abs().to_bits();
    let exponent = ((weight_bits >> 52) as i32) - 1023;
    let n = x.to_bits();
    let n_exponent = (n.ilog2()) as i32;
    if exponent < n_exponent - 52 {
        return false;
    }
    if exponent > 2 {
        return true;
    }

    // The exponent guards make g normal and put its exact scaled ratio
    // over a denominator below 2^55. The two adjacent Farey bounds for
    // each cutoff contain no such fraction; their mediant is a separator.
    let significand = (weight_bits & ((1 << 52) - 1)) | (1 << 52);
    let denominator = u128::from(n) << (2 - exponent);
    let (p, q) = match base {
        TensorMathUnary::Log2 => (38_854_312_860_172_234, 56_054_924_480_518_761),
        TensorMathUnary::Log10 => (127_639_647_548_758_058, 55_433_194_602_501_551),
        _ => unreachable!("only logarithms use the scaled cutoff"),
    };
    u128::from(significand) * q > denominator * p
}

/// Apply one additional shape-preserving mathematical operation.
pub fn math_unary(
    operation: TensorMathUnary,
    input: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    math_unary_with_budget(operation, input, &mut limits.budget())
}

pub(crate) fn math_unary_with_budget(
    operation: TensorMathUnary,
    input: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    let span = Span::default();
    charge(budget, input.len(), 10)?;
    let mut output = buffer(input.len(), budget, span)?;
    for value in input.cells() {
        output.push(forward_cell(operation, value.get(), span)?);
    }
    finish(output, input.shape())
}

/// Reverse-mode VJP for `math_unary`. A zero upstream cotangent suppresses
/// derivative-only singularities, while the forward domain is still checked.
pub fn math_unary_backward(
    operation: TensorMathUnary,
    input: &NumericTensor,
    upstream: &NumericTensor,
    limits: TensorLimits,
) -> Result<NumericTensor, Diagnostic> {
    math_unary_backward_with_budget(operation, input, upstream, &mut limits.budget())
}

// Below the normal exponential range, the Swish slope is
// exp(x) * (1 + x) to binary64 working precision. Although exp(x)
// alone may round to zero, a large cotangent can recover the product.
fn swish_weighted_tail(x: f64, g: f64) -> Option<f64> {
    // Even MAX * |1 + x| * exp(x) is below half the smallest
    // subnormal here; the magnitude decreases as x becomes smaller.
    if x < -1500.0 {
        return Some(-g * 0.0);
    }
    // Quartering is exact and keeps the exponential normal over this
    // whole interval. The factor |1 + x| is applied before the remaining
    // three attenuations. No intermediate can exceed MAX or discard
    // a still-representable result merely by rounding exp(x) alone.
    let quarter = (x * 0.25).exp();
    let before_last = (((g * quarter) * (1.0 + x)) * quarter) * quarter;
    let weighted = before_last * quarter;
    if weighted.abs().to_bits() <= 1 {
        // Compare before subnormal rounding, in units of MIN_POSITIVE.
        // Around a half-unit tie these rounded exponential factors
        // cannot decide which result is correct. Leave that narrow
        // band to the ordinary backward path instead of inventing a
        // difference at the last bit.
        const HALF_SCALED_MINSUB: f64 = f64::EPSILON * 0.5;
        const TIE_MARGIN: f64 = 32.0 * f64::EPSILON * HALF_SCALED_MINSUB;
        let scaled = (before_last * (1.0 / f64::MIN_POSITIVE)) * quarter;
        if (scaled.abs() - HALF_SCALED_MINSUB).abs() <= TIE_MARGIN {
            return None;
        }
    }
    Some(weighted)
}

pub(crate) fn math_unary_backward_with_budget(
    operation: TensorMathUnary,
    input: &NumericTensor,
    upstream: &NumericTensor,
    budget: &mut Budget,
) -> Result<NumericTensor, Diagnostic> {
    if input.shape() != upstream.shape() {
        return Err(super::shape_error(
            "tensor math backward requires equal input and upstream shapes",
        ));
    }
    if operation == TensorMathUnary::Gelu {
        // GELU has no forward-domain failures for finite input cells.
        return gelu_shoulder_backward(input, upstream, budget);
    }
    let span = Span::default();
    charge(budget, input.len(), 20)?;
    let mut output = buffer(input.len(), budget, span)?;
    for (value, cotangent) in input.cells().iter().zip(upstream.cells()) {
        if operation == TensorMathUnary::Swish
            && value.get() < -708.396_418_532_264_1
            && cotangent.get() != 0.0
        {
            // Swish's forward domain is all finite inputs. This tail
            // also cannot overflow forward, so no domain check is lost.
            charge(budget, 1, 10)?;
            if let Some(weighted) = swish_weighted_tail(value.get(), cotangent.get()) {
                output.push(finite_number(weighted, span)?);
                continue;
            }
        }
        let x = value.get();
        let g = cotangent.get();
        let forward = forward_cell(operation, x, span)?.get();
        if g != 0.0
            && x < EXP_TAIL_START
            && matches!(operation, TensorMathUnary::Expm1 | TensorMathUnary::Elu)
        {
            // Preserve the fixed ordinary charge and prepay the tail path.
            charge(budget, 1, 5)?;
            output.push(finite_number(weighted_exp_tail(x, g), span)?);
            continue;
        }
        if g == 0.0 {
            output.push(finite_number(0.0, span)?);
            continue;
        }
        // Beyond 44 the correction is too small to change even half an ulp
        // of a nonzero weight. Charge only this positive transition.
        if operation == TensorMathUnary::Swish && (SWISH_SATURATION_START..=44.0).contains(&x) {
            charge(budget, 1, 10)?;
            if let Some(weighted) = swish_saturated_weight(x, g) {
                output.push(finite_number(weighted, span)?);
                continue;
            }
        }
        let weighted = match derivative(operation, x, forward, span) {
            Ok(local) => g * local,
            Err(error) if error.kind == DiagnosticKind::NonFiniteNumber => {
                // The forward log was already checked. An overflowing
                // local slope need not make a weighted adjoint overflow.
                let inv_ln = match operation {
                    TensorMathUnary::Log2 => std::f64::consts::LOG2_E,
                    TensorMathUnary::Log10 => std::f64::consts::LOG10_E,
                    _ => return Err(error),
                };
                charge(budget, 1, 16)?;
                if log_vjp_overflows(x, g, operation) {
                    return Err(error);
                }
                let quotient = g / x;
                let approximate = if quotient.is_finite() {
                    quotient * inv_ln
                } else {
                    // For log10 a quotient just above MAX can still be
                    // rescued. At that magnitude, weighting first will
                    // not flush a tiny cotangent to zero.
                    (g * inv_ln) / x
                };
                // The exact cutoff check already proved the result rounds
                // finite. Avoid a false infinity from the approximate path.
                if approximate.is_finite() {
                    approximate
                } else {
                    f64::MAX.copysign(g)
                }
            }
            Err(error) => return Err(error),
        };
        output.push(finite_number(weighted, span)?);
    }
    finish(output, input.shape())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::DiagnosticKind as Kind;

    const LIMITS: TensorLimits = TensorLimits {
        max_steps: 1_000_000,
        max_vector_bytes: 1_000_000,
    };

    fn t(values: &[f64]) -> NumericTensor {
        NumericTensor::new(values, &[values.len()]).unwrap()
    }

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 2e-11 * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
    }

    #[test]
    fn names_are_unique_and_complete() {
        let cases = [
            ("tensor_abs", TensorMathUnary::Abs),
            ("tensor_sqrt", TensorMathUnary::Sqrt),
            ("tensor_cbrt", TensorMathUnary::Cbrt),
            ("tensor_sin", TensorMathUnary::Sin),
            ("tensor_cos", TensorMathUnary::Cos),
            ("tensor_atan", TensorMathUnary::Atan),
            ("tensor_asinh", TensorMathUnary::Asinh),
            ("tensor_expm1", TensorMathUnary::Expm1),
            ("tensor_ln1p", TensorMathUnary::Ln1p),
            ("tensor_log2", TensorMathUnary::Log2),
            ("tensor_log10", TensorMathUnary::Log10),
            ("tensor_reciprocal", TensorMathUnary::Reciprocal),
            ("tensor_swish", TensorMathUnary::Swish),
            ("tensor_elu", TensorMathUnary::Elu),
            ("tensor_leaky_relu", TensorMathUnary::LeakyRelu),
            ("tensor_softsign", TensorMathUnary::Softsign),
            ("tensor_gelu", TensorMathUnary::Gelu),
        ];
        for (name, operation) in cases {
            assert_eq!(TensorMathUnary::named(name), Some(operation));
        }
        assert_eq!(TensorMathUnary::named("tensor_unknown"), None);
    }

    #[test]
    fn elementary_forward_values_are_correct() {
        assert_eq!(
            math_unary(TensorMathUnary::Abs, &t(&[-2.0, 0.0, 3.0]), LIMITS).unwrap(),
            t(&[2.0, 0.0, 3.0])
        );
        assert_eq!(
            math_unary(TensorMathUnary::Sqrt, &t(&[0.0, 1.0, 4.0]), LIMITS).unwrap(),
            t(&[0.0, 1.0, 2.0])
        );
        let roots = math_unary(TensorMathUnary::Cbrt, &t(&[-8.0, 0.0, 27.0]), LIMITS).unwrap();
        for (cell, expected) in roots.cells().iter().zip([-2.0, 0.0, 3.0]) {
            close(cell.get(), expected);
        }
        assert_eq!(
            math_unary(TensorMathUnary::Reciprocal, &t(&[2.0, -4.0]), LIMITS).unwrap(),
            t(&[0.5, -0.25])
        );
    }

    #[test]
    fn activation_limits_are_stable_for_extreme_finite_values() {
        let input = t(&[-f64::MAX, -100.0, 0.0, 100.0, f64::MAX]);
        for operation in [
            TensorMathUnary::Swish,
            TensorMathUnary::Elu,
            TensorMathUnary::LeakyRelu,
            TensorMathUnary::Softsign,
            TensorMathUnary::Gelu,
            TensorMathUnary::Atan,
            TensorMathUnary::Asinh,
        ] {
            let result = math_unary(operation, &input, LIMITS).unwrap();
            assert!(result.cells().iter().all(|cell| cell.get().is_finite()));
        }
    }

    #[test]
    fn extreme_math_retains_finite_nonzero_results_when_representable() {
        let large = t(&[f64::MAX, -f64::MAX]);
        let actual = math_unary(TensorMathUnary::Asinh, &large, LIMITS).unwrap();
        let expected = f64::MAX.ln() + std::f64::consts::LN_2;
        close(actual.cells()[0].get(), expected);
        close(actual.cells()[1].get(), -expected);

        let derivative =
            math_unary_backward(TensorMathUnary::Atan, &t(&[1e155]), &t(&[1.0]), LIMITS).unwrap();
        assert!(derivative.cells()[0].get() > 0.0);
        let derivative =
            math_unary_backward(TensorMathUnary::Log10, &t(&[f64::MAX]), &t(&[1.0]), LIMITS)
                .unwrap();
        assert!(derivative.cells()[0].get() > 0.0);
        let derivative =
            math_unary_backward(TensorMathUnary::Expm1, &t(&[-100.0]), &t(&[1.0]), LIMITS).unwrap();
        assert_eq!(derivative.cells()[0].get(), (-100.0_f64).exp());
    }

    #[test]
    fn smooth_vjps_match_centered_finite_differences() {
        let points = [-2.0, -0.5, 0.25, 1.5, 3.0];
        let operations = [
            TensorMathUnary::Sin,
            TensorMathUnary::Cos,
            TensorMathUnary::Atan,
            TensorMathUnary::Asinh,
            TensorMathUnary::Expm1,
            TensorMathUnary::Swish,
            TensorMathUnary::Elu,
            TensorMathUnary::LeakyRelu,
            TensorMathUnary::Softsign,
            TensorMathUnary::Gelu,
        ];
        let h = 1e-6;
        for operation in operations {
            for &x in &points {
                if matches!(operation, TensorMathUnary::LeakyRelu | TensorMathUnary::Elu)
                    && x == 0.0
                {
                    continue;
                }
                let input = t(&[x]);
                let gradient = math_unary_backward(operation, &input, &t(&[1.0]), LIMITS)
                    .unwrap()
                    .cells()[0]
                    .get();
                let plus = math_unary(operation, &t(&[x + h]), LIMITS).unwrap().cells()[0].get();
                let minus = math_unary(operation, &t(&[x - h]), LIMITS).unwrap().cells()[0].get();
                // A centered difference at h=1e-6 has cancellation error
                // of order eps/h, in addition to its truncation error.
                let numerical = (plus - minus) / (2.0 * h);
                assert!(
                    (gradient - numerical).abs() <= 2e-8 * numerical.abs().max(1.0),
                    "{operation:?} at {x}: {gradient} != {numerical}"
                );
            }
        }
    }

    #[test]
    fn positive_domain_vjps_match_finite_differences() {
        let operations = [
            TensorMathUnary::Sqrt,
            TensorMathUnary::Log2,
            TensorMathUnary::Log10,
            TensorMathUnary::Reciprocal,
        ];
        let h = 1e-6;
        for operation in operations {
            for x in [0.25, 0.5, 2.0, 10.0] {
                let gradient = math_unary_backward(operation, &t(&[x]), &t(&[1.0]), LIMITS)
                    .unwrap()
                    .cells()[0]
                    .get();
                let plus = math_unary(operation, &t(&[x + h]), LIMITS).unwrap().cells()[0].get();
                let minus = math_unary(operation, &t(&[x - h]), LIMITS).unwrap().cells()[0].get();
                // A centered difference at h=1e-6 has cancellation error
                // of order eps/h, in addition to its truncation error.
                let numerical = (plus - minus) / (2.0 * h);
                assert!(
                    (gradient - numerical).abs() <= 2e-8 * numerical.abs().max(1.0),
                    "{operation:?} at {x}: {gradient} != {numerical}"
                );
            }
        }
    }

    #[test]
    fn ln1p_matches_finite_difference_on_its_domain() {
        for x in [-0.75, -0.2, 0.0, 1.0, 10.0] {
            let actual = math_unary_backward(TensorMathUnary::Ln1p, &t(&[x]), &t(&[1.0]), LIMITS)
                .unwrap()
                .cells()[0]
                .get();
            close(actual, 1.0 / (1.0 + x));
        }
    }

    #[test]
    fn abs_uses_zero_subgradient_at_origin() {
        let input = t(&[-2.0, -0.0, 0.0, 3.0]);
        let upstream = t(&[2.0, 3.0, 4.0, 5.0]);
        assert_eq!(
            math_unary_backward(TensorMathUnary::Abs, &input, &upstream, LIMITS).unwrap(),
            t(&[-2.0, 0.0, 0.0, 5.0])
        );
    }

    #[test]
    fn zero_cotangent_suppresses_derivative_only_singularities() {
        for operation in [TensorMathUnary::Sqrt, TensorMathUnary::Cbrt] {
            assert_eq!(
                math_unary_backward(operation, &t(&[0.0]), &t(&[0.0]), LIMITS).unwrap(),
                t(&[0.0])
            );
            assert_eq!(
                math_unary_backward(operation, &t(&[0.0]), &t(&[1.0]), LIMITS)
                    .unwrap_err()
                    .kind,
                Kind::NumericDomain
            );
        }
    }

    #[test]
    fn invalid_forward_domains_are_never_hidden_by_zero_gradient() {
        for (operation, x) in [
            (TensorMathUnary::Sqrt, -1.0),
            (TensorMathUnary::Ln1p, -1.0),
            (TensorMathUnary::Log2, 0.0),
            (TensorMathUnary::Log10, -2.0),
            (TensorMathUnary::Reciprocal, 0.0),
        ] {
            assert_eq!(
                math_unary(operation, &t(&[x]), LIMITS).unwrap_err().kind,
                Kind::NumericDomain
            );
            assert_eq!(
                math_unary_backward(operation, &t(&[x]), &t(&[0.0]), LIMITS)
                    .unwrap_err()
                    .kind,
                Kind::NumericDomain
            );
        }
    }

    #[test]
    fn exact_payload_and_work_boundaries_are_enforced() {
        let input = t(&[0.25, 0.5]);
        let forward = TensorLimits {
            max_steps: 20,
            max_vector_bytes: 16,
        };
        math_unary(TensorMathUnary::Sin, &input, forward).unwrap();
        assert_eq!(
            math_unary(
                TensorMathUnary::Sin,
                &input,
                TensorLimits {
                    max_steps: 19,
                    ..forward
                },
            )
            .unwrap_err()
            .kind,
            Kind::ExecutionLimit
        );
        assert_eq!(
            math_unary(
                TensorMathUnary::Sin,
                &input,
                TensorLimits {
                    max_vector_bytes: 15,
                    ..forward
                },
            )
            .unwrap_err()
            .kind,
            Kind::VectorBudget
        );

        let backward = TensorLimits {
            max_steps: 40,
            max_vector_bytes: 16,
        };
        math_unary_backward(TensorMathUnary::Sin, &input, &input, backward).unwrap();
        assert_eq!(
            math_unary_backward(
                TensorMathUnary::Sin,
                &input,
                &input,
                TensorLimits {
                    max_steps: 39,
                    ..backward
                },
            )
            .unwrap_err()
            .kind,
            Kind::ExecutionLimit
        );
    }

    #[test]
    fn empty_tensors_require_no_work_or_payload() {
        let empty = NumericTensor::new(&[], &[0, 3]).unwrap();
        let zero = TensorLimits {
            max_steps: 0,
            max_vector_bytes: 0,
        };
        for operation in [
            TensorMathUnary::Abs,
            TensorMathUnary::Sqrt,
            TensorMathUnary::Sin,
            TensorMathUnary::Reciprocal,
            TensorMathUnary::Gelu,
        ] {
            assert_eq!(math_unary(operation, &empty, zero).unwrap(), empty);
            assert_eq!(
                math_unary_backward(operation, &empty, &empty, zero).unwrap(),
                empty
            );
        }
    }

    #[test]
    fn backward_rejects_same_length_different_shape() {
        let input = NumericTensor::new(&[1.0, 2.0], &[2]).unwrap();
        let upstream = NumericTensor::new(&[1.0, 2.0], &[1, 2]).unwrap();
        let zero = TensorLimits {
            max_steps: 0,
            max_vector_bytes: 0,
        };
        assert_eq!(
            math_unary_backward(TensorMathUnary::Sin, &input, &upstream, zero)
                .unwrap_err()
                .kind,
            Kind::VectorLength
        );
    }
}
