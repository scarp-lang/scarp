//! Single-rounding fallback for subnormal scalar-vector normalization lanes.

use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
};

const FRACTION_BITS: u32 = 52;
const FRACTION_MASK: u64 = (1 << FRACTION_BITS) - 1;

// A finite nonzero binary64 magnitude as integer significand × 2^exponent.
fn parts(value: f64) -> (u64, i32) {
    let bits = value.abs().to_bits();
    let exponent = (bits >> FRACTION_BITS) as i32;
    let fraction = bits & FRACTION_MASK;
    if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1 << FRACTION_BITS), exponent - 1075)
    }
}

pub(super) fn lane(
    value: f64,
    scale: f64,
    magnitude: f64,
    budget: &mut Budget,
    span: Span,
) -> Result<f64, Diagnostic> {
    let scaled = value / scale;
    if magnitude == 1.0 || !scaled.is_subnormal() {
        return Ok(scaled / magnitude);
    }

    // The first division already discarded bits that can determine the final
    // nearest-even rounding. Work in minimum-subnormal units (2^-1074), using
    // the exact product of the significands of the existing two norm factors.
    // Only the final rounding changes, not the scaled L2 reduction itself.
    // At most eight division chunks plus a rounding step; no scratch allocation.
    budget.charge(40, span)?;
    let (num, num_power) = parts(value);
    let (scale, scale_power) = parts(scale);
    let (magnitude, magnitude_power) = parts(magnitude);
    let den = u128::from(scale) * u128::from(magnitude);
    let power = num_power - scale_power - magnitude_power + 1074;

    // A nonzero subnormal first quotient implies normal scale (otherwise
    // even the least nonzero value divided by scale is normal). The product
    // of two normal significands has 105 or 106 bits. In subnormal units the
    // exact quotient is >= 1/(2*256) and < 2^52, so power is in 43..=158.
    debug_assert!((43..=158).contains(&power));
    let mut remaining = power as u32;
    let mut remainder = u128::from(num);
    let mut rounded = 0u64;
    // Carry less than den into each chunk; shifting it by den's leading
    // zeros cannot exceed u128. The quotient prefix fits 52 bits throughout.
    let chunk_bits = den.leading_zeros();
    while remaining > 0 {
        let chunk = remaining.min(chunk_bits);
        remainder <<= chunk;
        rounded = (rounded << chunk) | (remainder / den) as u64;
        remainder %= den;
        remaining -= chunk;
    }
    let twice = remainder << 1;
    if twice > den || (twice == den && rounded & 1 != 0) {
        rounded += 1;
    }
    Ok(f64::from_bits(rounded).copysign(value))
}
