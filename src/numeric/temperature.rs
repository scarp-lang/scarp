//! Stable finite-temperature score normalization for model inference.
//!
//! The score maximum is subtracted before scaling by temperature. If that
//! subtraction overflows, a power-of-two rescaling recovers finite shifts.

use super::*;

const FRACTION_MASK: u64 = (1 << 52) - 1;
const HIDDEN_BIT: u64 = 1 << 52;

// Only called for opposite-sign scores whose difference overflowed and a
// temperature in (1, 2). Finite |score| <= MAX implies both magnitudes are
// at least 2^970, or their sum could not reach the overflow midpoint.
fn scaled_difference_overflows(value: f64, maximum: f64, temperature: f64) -> bool {
    let units = |magnitude: f64| {
        let bits = magnitude.to_bits();
        let exponent = (bits >> 52) - (1023 + 970);
        u128::from((bits & FRACTION_MASK) | HIDDEN_BIT) << exponent
    };
    // Measure both sides in units of 2^918. The overflow midpoint is
    // (2^54 - 1) * 2^970 and the temperature mantissa is scaled by 2^-52.
    // At equality, round-to-nearest-even overflows too.
    let temperature_mantissa = (temperature.to_bits() & FRACTION_MASK) | HIDDEN_BIT;
    let cutoff = ((1u128 << 54) - 1) * u128::from(temperature_mantissa);
    units(-value) + units(maximum) >= cutoff
}

fn shifted(value: f64, maximum: f64, temperature: f64) -> f64 {
    let difference = value - maximum;
    if difference.is_finite() {
        return difference / temperature;
    }
    if temperature <= 1.0
        || (temperature < 2.0 && scaled_difference_overflows(value, maximum, temperature))
    {
        return f64::NEG_INFINITY;
    }
    // The halves are exact here and their difference stays finite. The
    // rounded intermediate can still cross the cutoff, but the integer
    // comparison above has established that the exact result rounds finite.
    ((value * 0.5 - maximum * 0.5) / (temperature * 0.5)).max(-f64::MAX)
}

fn exponential(value: f64) -> f64 {
    if value.is_finite() {
        value.exp()
    } else {
        // A nonfinite shifted score can only be negative infinity:
        // source scores and temperature are finite and temperature > 0.
        0.0
    }
}

pub(super) fn evaluate(
    function: Builtin,
    args: &[Value],
    budget: &mut Budget,
    span: Span,
    argument_span: impl Fn(usize) -> Span,
) -> Result<Value, Diagnostic> {
    let scores = args[0].require_vector(argument_span(0))?;
    let temperature = args[1].require_float(argument_span(1))?;
    if temperature <= 0.0 {
        return Err(
            domain(argument_span(1), "temperature must be greater than zero")
                .with_help("pass a finite, positive float temperature such as 1.0 or 0.5"),
        );
    }
    if scores.is_empty() {
        return Err(domain(
            argument_span(0),
            "temperature normalization requires a nonempty vector",
        ));
    }

    // Two bounded scans and one result vector: charge deterministically
    // before starting work and before any result payload is allocated.
    budget.charge(scores.len() as u64 * 4, span)?;
    let maximum = scores
        .as_slice()
        .iter()
        .map(|value| value.get())
        .fold(f64::NEG_INFINITY, f64::max);
    let shifts = scores
        .as_slice()
        .iter()
        .map(|value| shifted(value.get(), maximum, temperature));
    let normalizer = match function {
        Builtin::SoftmaxTemp => compensated(shifts.map(|value| Ok(exponential(value))), span)?,
        Builtin::LogSoftmaxTemp => log_shifted_partition(shifts, span)?,
        _ => unreachable!("temperature dispatch accepts only normalization built-ins"),
    };
    let mut output = buffer::<FiniteFloat>(scores.len(), budget, span)?;

    for score in scores.as_slice() {
        let difference = shifted(score.get(), maximum, temperature);
        let result = match function {
            Builtin::SoftmaxTemp => exponential(difference) / normalizer,
            Builtin::LogSoftmaxTemp => difference - normalizer,
            _ => unreachable!("temperature dispatch accepts only normalization built-ins"),
        };
        output.push(finite_number(result, span)?);
    }
    vector(output, span)
}
