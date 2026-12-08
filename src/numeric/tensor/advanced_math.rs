//! Additional finite, differentiable elementwise tensor mathematics.
//!
//! These operations share the tensor payload/work budget and preserve the input
//! shape exactly. Reverse calls are explicit vector-Jacobian products; no
//! forward-output cache is retained between calls.

use super::{
    finish,
    variance::{
        exponent_product, exponent_product_ratio, weighted_exponential_tail, MIN_WEIGHTED_SHIFT,
    },
    TensorLimits,
};
use crate::{
    diagnostics::{Diagnostic, Span},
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

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

// Below this boundary exp(x) approaches the binary64 subnormal range.
// At x < -700 the omitted sigmoid denominator rounds to one, and its
// contribution to 1 + x in the derivative is far below one rounding bit.
const ACTIVATION_TAIL_START: f64 = -700.0;
// For x <= -1500, even MAX * (|x| - 1) * exp(x) rounds to zero.
// This bound also avoids splitting huge negative inputs into exponentials.
const SWISH_ZERO_TAIL: f64 = -1500.0;

fn swish_value(x: f64) -> f64 {
    if x <= SWISH_ZERO_TAIL {
        -0.0
    } else if x < ACTIVATION_TAIL_START {
        weighted_exponential_tail(x, 1.0, x)
    } else {
        x * sigmoid(x)
    }
}

fn scaled_exp_tail(x: f64, upstream: f64) -> f64 {
    if x <= MIN_WEIGHTED_SHIFT {
        0.0_f64.copysign(upstream)
    } else {
        weighted_exponential_tail(x, 1.0, upstream)
    }
}

fn swish_tail_adjoint(x: f64, upstream: f64) -> f64 {
    if x <= SWISH_ZERO_TAIL {
        return 0.0_f64.copysign(-upstream);
    }
    // Form (1 + x) * upstream * exp(x) with the range of the full
    // product, not the range of any single multiplication.
    let fourth = (0.25 * x).exp();
    exponent_product([upstream, 1.0 + x, fourth, fourth, fourth, fourth])
}

fn gelu_forward(x: f64) -> f64 {
    // The tanh approximation is already saturated far before |x|=8. Taking
    // its limiting branch there avoids cubing extreme finite inputs.
    if x >= 8.0 {
        return x;
    }
    if x <= -8.0 {
        return 0.0;
    }
    const A: f64 = 0.797_884_560_802_865_4; // sqrt(2/pi)
    const B: f64 = 0.044_715;
    let inner = A * (x + B * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

fn gelu_derivative(x: f64) -> f64 {
    if x >= 8.0 {
        return 1.0;
    }
    if x <= -8.0 {
        return 0.0;
    }
    const A: f64 = 0.797_884_560_802_865_4;
    const B: f64 = 0.044_715;
    let x2 = x * x;
    let inner = A * (x + B * x2 * x);
    let tanh = inner.tanh();
    let sech2 = 1.0 - tanh * tanh;
    0.5 * (1.0 + tanh) + 0.5 * x * sech2 * A * (1.0 + 3.0 * B * x2)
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
        TensorMathUnary::Swish => swish_value(x),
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

fn weighted_log_slope(upstream: f64, multiplier: f64, input: f64) -> f64 {
    let slope = multiplier / input;
    if slope.is_normal() {
        // Preserve the usual two rounding steps for ordinary magnitudes.
        upstream * slope
    } else {
        // The local reciprocal can overflow or round as a subnormal before
        // the cotangent rescales it. Keep the three exponents separate.
        exponent_product_ratio([upstream, multiplier], input)
    }
}

fn weighted_derivative(
    operation: TensorMathUnary,
    x: f64,
    forward: f64,
    upstream: f64,
    span: Span,
) -> Result<FiniteFloat, Diagnostic> {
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
            let value = if x.abs() > 1.0 {
                // Weight before applying both reciprocal factors. The
                // unweighted slope can round to zero even when the VJP
                // is finite and nonzero. Each division shrinks magnitude.
                let inverse = 1.0 / x;
                ((upstream / x) / x) / (1.0 + inverse * inverse)
            } else {
                upstream / (1.0 + x * x)
            };
            return finite_number(value, span);
        }
        TensorMathUnary::Asinh => {
            return finite_number(upstream / x.hypot(1.0), span);
        }
        TensorMathUnary::Expm1 => {
            if x < ACTIVATION_TAIL_START {
                return finite_number(scaled_exp_tail(x, upstream), span);
            }
            x.exp()
        }
        TensorMathUnary::Ln1p => {
            if x <= -1.0 {
                return Err(domain(span, "tensor ln1p requires input greater than -1"));
            }
            return finite_number(weighted_log_slope(upstream, 1.0, 1.0 + x), span);
        }
        TensorMathUnary::Log2 => {
            if x <= 0.0 {
                return Err(domain(span, "tensor log2 requires positive input"));
            }
            return finite_number(
                weighted_log_slope(upstream, std::f64::consts::LOG2_E, x),
                span,
            );
        }
        TensorMathUnary::Log10 => {
            if x <= 0.0 {
                return Err(domain(span, "tensor log10 requires positive input"));
            }
            return finite_number(
                weighted_log_slope(upstream, std::f64::consts::LOG10_E, x),
                span,
            );
        }
        TensorMathUnary::Reciprocal => {
            // The forward validation already proved x is nonzero and its
            // reciprocal is representable. The two divisions move the
            // magnitude in the same direction, avoiding artificial
            // overflow or underflow from evaluating the slope first.
            return finite_number((-upstream / x) / x, span);
        }
        TensorMathUnary::Swish => {
            if x < ACTIVATION_TAIL_START {
                return finite_number(swish_tail_adjoint(x, upstream), span);
            }
            let s = sigmoid(x);
            s + x * s * (1.0 - s)
        }
        TensorMathUnary::Elu => {
            if x >= 0.0 {
                1.0
            } else if x < ACTIVATION_TAIL_START {
                return finite_number(scaled_exp_tail(x, upstream), span);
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
            let denominator = 1.0 + x.abs();
            return finite_number((upstream / denominator) / denominator, span);
        }
        TensorMathUnary::Gelu => gelu_derivative(x),
    };
    let local = finite_number(value, span)?.get();
    finite_number(upstream * local, span)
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
    let span = Span::default();
    charge(budget, input.len(), 20)?;
    let mut output = buffer(input.len(), budget, span)?;
    for (value, cotangent) in input.cells().iter().zip(upstream.cells()) {
        let x = value.get();
        let g = cotangent.get();
        let forward = forward_cell(operation, x, span)?.get();
        if g == 0.0 {
            output.push(finite_number(0.0, span)?);
            continue;
        }
        output.push(weighted_derivative(operation, x, forward, g, span)?);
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

    fn assert_tail_bits(actual: f64, expected: u64) {
        let bits = actual.to_bits();
        assert_eq!(bits >> 63, expected >> 63);
        if expected & 0x7ff0_0000_0000_0000 == 0 {
            assert_eq!(bits, expected, "subnormal or signed zero at {actual}");
        } else {
            // libm can differ across hosts; the decimal oracle is rounded
            // only after computing the full expression at 170 digits.
            assert!(
                bits.abs_diff(expected) <= 4,
                "{bits:#018x} vs {expected:#018x}"
            );
        }
    }

    #[test]
    fn swish_forward_retains_the_negative_subnormal_tail() {
        let input = t(&[-743.0, -746.0, -747.0, -750.0, -751.0, -800.0, -f64::MAX]);
        let result = math_unary(TensorMathUnary::Swish, &input, LIMITS).unwrap();
        let expected = [0x0c40, 0x009d, 0x003a, 3, 1, 0, 0];
        for (cell, magnitude) in result.cells().iter().zip(expected) {
            assert_tail_bits(cell.get(), (1 << 63) | magnitude);
        }
    }

    #[test]
    fn weighted_activation_tails_retain_representable_adjoint_values() {
        let input = t(&[
            -709.0, -746.0, -800.0, -1_000.0, -1_455.0, -1_460.0, -1_500.0,
        ]);
        let exponentials = [
            0x4001_7fca_bbc0_4670,
            0x3caa_e63b_e970_9cf1,
            0x37cc_b83c_5252_2377,
            0x25c3_c421_9e41_8953,
            0,
            0,
            0,
        ];
        let swish = [
            0xc098_32b6_579f_e167,
            0xbd43_9201_1696_2e2f,
            0xb866_68c1_113b_972c,
            0xa663_4897_cc24_6fb9,
            0x8000_0000_0000_029c,
            0x8000_0000_0000_0005,
            0x8000_0000_0000_0000,
        ];
        for (operation, expected) in [
            (TensorMathUnary::Expm1, exponentials),
            (TensorMathUnary::Elu, exponentials),
            (TensorMathUnary::Swish, swish),
        ] {
            for sign in [1.0, -1.0] {
                let upstream = t(&[sign * f64::MAX; 7]);
                let output = math_unary_backward(operation, &input, &upstream, LIMITS).unwrap();
                let sign_bit = if sign < 0.0 { 1 << 63 } else { 0 };
                for (cell, expected) in output.cells().iter().zip(expected) {
                    assert_tail_bits(cell.get(), expected ^ sign_bit);
                }
            }
        }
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
