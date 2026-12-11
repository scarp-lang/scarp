//! Sampled calculus on finite, immutable vectors.
//!
//! Both kernels operate on the *visible* coordinate/value slices, never on the
//! backing allocation. They use no global state and have no side effects.

use super::*;

// Use the same checked interval arithmetic for the total and prefix
// integrals so their last values have consistent rounding and diagnostics.
fn interval_area(x: &[FiniteFloat], y: &[FiniteFloat], span: Span) -> Result<f64, Diagnostic> {
    let width = x[1].get() - x[0].get();
    let first = y[0].get();
    let second = y[1].get();
    // Apply the power-of-two factor to the width when that halving is
    // exact. Halving a tiny ordinate sum first can round twice and change
    // a subnormal area. If the width is too small to halve exactly, halve
    // the sum instead: if both factors are tiny, the area rounds to zero.
    // Split the sum of large same-sign ordinates before it can overflow.
    let sum = first + second;
    let area = if !sum.is_finite() {
        width * (first * 0.5 + second * 0.5)
    } else if width >= 2.0 * f64::MIN_POSITIVE {
        (width * 0.5) * sum
    } else {
        width * (sum * 0.5)
    };
    finite_number(area, span).map(FiniteFloat::get)
}

/// A midpoint-free trapezoidal rule and interval (secant) derivatives.
///
/// Strictly increasing sample coordinates are intentional: they reject
/// ambiguous duplicate points and accidental reordering rather than silently
/// turning an integration into a signed walk through the data.
pub(super) fn evaluate(
    function: Builtin,
    args: &[Value],
    budget: &mut Budget,
    span: Span,
    at: impl Fn(usize) -> Span,
) -> Result<Value, Diagnostic> {
    let coordinates = args[0].require_vector(at(0))?;
    let readings = args[1].require_vector(at(1))?;
    if coordinates.len() != readings.len() {
        return Err(
            length_error(at(1)).with_help("provide one reading for every sample coordinate")
        );
    }
    if coordinates.len() < 2 {
        return Err(domain(
            at(0),
            "sampled calculus requires at least two coordinate/reading pairs",
        ));
    }

    let intervals = coordinates.len() - 1;
    // Prepay for both grid validation and computation. An invalid sample grid
    // must not allow an unbounded scan under an exhausted work budget.
    budget.charge(intervals as u64 * 4, span)?;

    let xs = coordinates.as_slice();
    let ys = readings.as_slice();
    // Check coordinates before any output allocation. Difference overflow is
    // not silently converted to an infinite step width.
    for pair in xs.windows(2) {
        if pair[1].get() <= pair[0].get() {
            return Err(domain(
                at(0),
                "sample coordinates must be strictly increasing",
            ));
        }
        finite_number(pair[1].get() - pair[0].get(), at(0))?;
    }

    match function {
        Builtin::SampleArea => {
            let areas = xs
                .windows(2)
                .zip(ys.windows(2))
                .map(|(x, y)| interval_area(x, y, span));
            compensated(areas, span)
                .and_then(|result| finite_number(result, span))
                .map(Value::Float)
        }
        Builtin::SampleCumulativeArea => {
            // Every output i is the trapezoidal area from x[0] through x[i].
            // A fresh bounded vector is required, including the initial zero.
            let mut output = buffer(coordinates.len(), budget, span)?;
            output.push(finite_number(0.0, span)?);
            let mut sum = 0.0_f64;
            let mut correction = 0.0_f64;
            for (x, y) in xs.windows(2).zip(ys.windows(2)) {
                let area = interval_area(x, y, span)?;
                // Ordered Neumaier compensation, identical to the total-area
                // reduction. Fail closed if a running prefix is nonfinite.
                let next = finite_number(sum + area, span)?.get();
                let delta = if sum.abs() >= area.abs() {
                    (sum - next) + area
                } else {
                    (area - next) + sum
                };
                correction = finite_number(correction + delta, span)?.get();
                sum = next;
                output.push(finite_number(sum + correction, span)?);
            }
            vector(output, span)
        }
        Builtin::SampleSlopes => {
            let mut slopes = buffer(intervals, budget, span)?;
            for (x, y) in xs.windows(2).zip(ys.windows(2)) {
                let width = x[1].get() - x[0].get();
                let difference = y[1].get() - y[0].get();
                // An extreme ordinate difference can overflow even though its
                // quotient by a large width is finite. Divide each ordinate
                // first in that case; final outputs must still be finite.
                let slope = if difference.is_finite() {
                    difference / width
                } else {
                    let divided = y[1].get() / width - y[0].get() / width;
                    if divided.is_finite() || width <= 1.0 || width >= 2.0 {
                        divided
                    } else {
                        // Only this exceptional path performs a wide quotient.
                        budget.charge(16, span)?;
                        round_wide_secant(y[0].get(), y[1].get(), width)
                    }
                };
                slopes.push(finite_number(slope, span)?);
            }
            vector(slopes, span)
        }
        _ => unreachable!("sampled calculus dispatch accepts only sample kernels"),
    }
}

// The rounded ordinate difference overflowed, so the finite ordinates have
// opposite signs. Their exact magnitude sum is at least MAX + 2^970. Each
// magnitude is therefore at least 2^970 (even when the other is MAX), and
// both can be represented in units of 2^(970-52) using at most 107 bits.
// For binary64 1 < width < 2, the exact quotient exceeds 2^1023, so its
// finite result is on the top binade's 2^971 grid. Divide the exact sum
// by twice the width significand to round directly to that grid.
fn round_wide_secant(first: f64, second: f64, width: f64) -> f64 {
    const HIDDEN: u64 = 1 << 52;
    const FRACTION: u64 = HIDDEN - 1;
    fn units(value: f64) -> u128 {
        let bits = value.abs().to_bits();
        let shift = (bits >> 52) - (1023 + 970);
        u128::from((bits & FRACTION) | HIDDEN) << shift
    }
    let sum = units(first) + units(second);
    let divisor = 2 * u128::from((width.to_bits() & FRACTION) | HIDDEN);
    let rounded_down = sum / divisor;
    let twice_remainder = (sum % divisor) * 2;
    let rounded = rounded_down
        + u128::from(
            twice_remainder > divisor || (twice_remainder == divisor && (rounded_down & 1) != 0),
        );
    let sign = second.to_bits() & (1 << 63);
    let magnitude = if rounded >= 2 * u128::from(HIDDEN) {
        // Rounding upward past the top binade, including the midpoint tie.
        f64::INFINITY.to_bits()
    } else {
        (0x7fe << 52) | (rounded as u64 - HIDDEN)
    };
    f64::from_bits(sign | magnitude)
}
