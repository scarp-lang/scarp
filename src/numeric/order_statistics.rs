//! Bounded order statistics for finite immutable visible vector windows.
//!
//! Select only the required ranks in a private charged copy. The extrema
//! and singleton cases need no copy. No operation mutates Arc-backed input
//! vectors; only binary64 scalar outputs escape.

use super::*;

fn invalid_quantile(span: Span) -> Diagnostic {
    domain(
        span,
        "quantile fraction must be between 0.0 and 1.0 inclusive",
    )
    .with_help("pass a finite fraction in [0.0, 1.0]")
}

// Avoid overflow in the difference for opposite-signed finite endpoints.
// For like signs the difference itself is finite, avoiding overflow in the
// weighted sum. Exact endpoints retain their original signed-zero bits.
fn interpolate(lower: f64, upper: f64, fraction: f64) -> f64 {
    if fraction == 0.0 || lower.to_bits() == upper.to_bits() {
        lower
    } else if fraction == 1.0 {
        upper
    } else if fraction == 0.5 {
        // Add before halving to preserve the half-unit tie at subnormal
        // magnitudes. In that range the sum is exact; at normal magnitudes
        // halving a finite sum commutes with nearest-even rounding.
        let sum = lower + upper;
        if sum.is_finite() {
            sum * 0.5
        } else {
            // An overflowing sum requires large like-signed operands;
            // both halves are exact and their sum is a finite midpoint.
            lower * 0.5 + upper * 0.5
        }
    } else if lower.is_sign_negative() == upper.is_sign_negative() {
        // Interpolate from the nearer endpoint: in the upper half, forming
        // lower + delta * fraction would cancel nearly all significant bits.
        // Fusing the scale and addition also avoids rounding the step first.
        let width = upper - lower;
        if fraction < 0.5 {
            width.mul_add(fraction, lower)
        } else {
            (-width).mul_add(1.0 - fraction, upper)
        }
    } else {
        lower * (1.0 - fraction) + upper * fraction
    }
}

// A total order preserves the original signed-zero convention. At an
// integer rank select just one element. Otherwise inspect the smaller
// partition to find the adjacent rank without fully sorting either side.
fn select_ranks(values: &mut [f64], lower: usize, fraction: f64) -> f64 {
    if fraction == 0.0 {
        return *values.select_nth_unstable_by(lower, f64::total_cmp).1;
    }
    if lower < values.len() / 2 {
        let (before, upper, _) = values.select_nth_unstable_by(lower + 1, f64::total_cmp);
        let lower = before.iter().copied().max_by(f64::total_cmp).unwrap();
        interpolate(lower, *upper, fraction)
    } else {
        let (_, lower, after) = values.select_nth_unstable_by(lower, f64::total_cmp);
        let upper = after.iter().copied().min_by(f64::total_cmp).unwrap();
        interpolate(*lower, upper, fraction)
    }
}

/// Median uses the same type-7 linear rank interpolation as quantile(0.5).
/// Interior ranks retain the established prepaid work and copy budget.
/// An endpoint or singleton precharges one step per value with no copy.
pub(super) fn evaluate(
    function: Builtin,
    args: &[Value],
    budget: &mut Budget,
    span: Span,
    at: impl Fn(usize) -> Span,
) -> Result<Value, Diagnostic> {
    let input = args[0].require_vector(at(0))?;
    let fraction = if function == Builtin::Quantile {
        let fraction = args[1].require_float(at(1))?;
        if !(0.0..=1.0).contains(&fraction) {
            return Err(invalid_quantile(at(1)));
        }
        fraction
    } else {
        0.5
    };
    if input.is_empty() {
        return Err(domain(
            at(0),
            "median and quantile require a nonempty vector",
        ));
    }
    let len = input.len();
    if len == 1 || fraction == 0.0 || fraction == 1.0 {
        budget.charge(len as u64, span)?;
        let values = input.as_slice().iter().map(|value| value.get());
        let selected = if fraction == 1.0 {
            values.max_by(f64::total_cmp)
        } else {
            values.min_by(f64::total_cmp)
        };
        return finite_number(selected.expect("validated nonempty vector"), span).map(Value::Float);
    }

    let levels = u64::from(usize::BITS - len.leading_zeros());
    budget.charge(len as u64 * (levels + 4), span)?;
    let mut ordered = buffer::<f64>(len, budget, span)?;
    ordered.extend(input.as_slice().iter().map(|value| value.get()));
    let position = (len - 1) as f64 * fraction;
    let lower = position.floor() as usize;
    let result = select_ranks(&mut ordered, lower, position - lower as f64);
    finite_number(result, span).map(Value::Float)
}
