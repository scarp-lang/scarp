//! Sampled calculus on finite, immutable vectors.
//!
//! Both kernels operate on the *visible* coordinate/value slices, never on the
//! backing allocation. They use no global state and have no side effects.

use super::order_statistics::dyadic::ProductSum;
use super::*;

// Use the same checked interval arithmetic for the total and prefix
// integrals so their last values have consistent rounding and diagnostics.
fn interval_area(x: &[FiniteFloat], y: &[FiniteFloat], span: Span) -> Result<f64, Diagnostic> {
    let width = finite_number(x[1].get() - x[0].get(), span)?.get();
    let first = y[0].get();
    let second = y[1].get();
    // FastTwoSum's residual is exact when the larger-magnitude operand is
    // first and the sum is finite. Keep the ordinary hardware product when
    // both the ordinate sum and a factor-of-two scaling are exact.
    let (larger, smaller) = if first.abs() >= second.abs() {
        (first, second)
    } else {
        (second, first)
    };
    let rounded_sum = larger + smaller;
    if rounded_sum.is_finite() && smaller - (rounded_sum - larger) == 0.0 {
        let half_width = width * 0.5;
        if half_width * 2.0 == width {
            return finite_number(half_width * rounded_sum, span).map(FiniteFloat::get);
        }
        let half_sum = rounded_sum * 0.5;
        if half_sum * 2.0 == rounded_sum {
            return finite_number(width * half_sum, span).map(FiniteFloat::get);
        }
    }

    // Use the already checked binary64 interval width.  Round the two
    // half-products only after their exact sum, avoiding a rounded ordinate
    // sum followed by a second rounding in the area.
    let mut sum = ProductSum::new();
    sum.add(width, first, true, false);
    sum.add(width, second, true, false);
    let area = sum.finish();
    finite_number(area, span).map(FiniteFloat::get)
}

// Dividing the ordinates first can round a boundary result either to
// infinity or down to MAX. Resolve this only for an overflowing difference,
// a width strictly between 1 and 2, and a split result at one of those limits.
fn round_boundary_slope(first: f64, second: f64, width: f64) -> Option<f64> {
    const HIDDEN: u64 = 1 << 52;
    const FRACTION: u64 = HIDDEN - 1;
    let significand = |bits: u64| u128::from(HIDDEN | (bits & FRACTION));
    let units = |value: f64| {
        let bits = value.abs().to_bits();
        let exponent = bits >> 52;
        // Each magnitude is at least 2^970: a smaller addend cannot turn
        // even MAX into an overflowing difference. Express both in 2^918
        // units, with a shift of at most 53 and no rounding.
        let shift = exponent.checked_sub(970 + 1023)?;
        Some(significand(bits) << shift)
    };
    let numerator = units(first)? + units(second)?;
    // The width has exponent zero, and the result is near the top finite
    // binade. Dividing by twice its significand gives units of one top-binade
    // ULP (2^971); round that exact quotient once, ties to even.
    let denominator = 2 * significand(width.to_bits());
    let whole = numerator / denominator;
    let remainder = numerator % denominator;
    let up = 2 * remainder > denominator || (2 * remainder == denominator && whole % 2 == 1);
    let rounded = u64::try_from(whole + u128::from(up)).ok()?;
    if !(HIDDEN..2 * HIDDEN).contains(&rounded) {
        return None;
    }
    let sign = (second < first) as u64;
    Some(f64::from_bits(
        (sign << 63) | (2046 << 52) | (rounded - HIDDEN),
    ))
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
                    let first = y[0].get();
                    let second = y[1].get();
                    let split = second / width - first / width;
                    if width > 1.0 && width < 2.0 && split.abs() >= f64::MAX {
                        round_boundary_slope(first, second, width)
                            .unwrap_or_else(|| f64::INFINITY.copysign(split))
                    } else {
                        split
                    }
                };
                slopes.push(finite_number(slope, span)?);
            }
            vector(slopes, span)
        }
        _ => unreachable!("sampled calculus dispatch accepts only sample kernels"),
    }
}
