//! Weighted negative exponential tails for scalar reverse-mode AD.
use super::{span, Budget, Diagnostic};

const BITS: u32 = 96;
const SCALE: u128 = 1 << BITS;
const LIMB_MASK: u128 = (1 << (BITS / 2)) - 1;
// Outward-rounded ln(2)*2^96, certified by the same atanh series at 1/3.
const LN2_LO: u128 = 0xb172_17f7_d1cf_79ab_c9e3_b398;
const LN2_HI: u128 = LN2_LO + 1;

/// Avoid losing the derivative in a subnormal intermediate. The primal
/// value is kept, and is used when a cutoff comparison is inconclusive.
pub(super) fn weight(
    x: f64,
    g: f64,
    rounded_exp: f64,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    // Even MAX * exp(-1500) rounds to zero.
    if x < -1_500.0 {
        return Ok(g * 0.0);
    }
    // Binary halving and quartering are exact. Every nonvanishing result
    // has normal intermediate products until the final multiplication.
    let approximate = if x >= -1_024.0 {
        let factor = (0.5 * x).exp();
        (g * factor) * factor
    } else {
        let factor = (0.25 * x).exp();
        (((g * factor) * factor) * factor) * factor
    };
    let min_subnormal = f64::from_bits(1);
    if approximate.abs() > min_subnormal {
        return Ok(approximate);
    }
    budget.charge(6, span())?;
    // Rounding a normal intermediate can still flip the final answer
    // across half a minimum subnormal. Classify just this boundary with
    // an outward interval, leaving other rounding to the fast path.
    Ok(match above_half_subnormal(x, g, budget)? {
        Some(true) => min_subnormal.copysign(g),
        Some(false) => 0.0_f64.copysign(g),
        None => g * rounded_exp,
    })
}

fn above_half_subnormal(x: f64, g: f64, budget: &mut Budget) -> Result<Option<bool>, Diagnostic> {
    let raw = g.abs().to_bits();
    let exponent = (raw >> 52) as i32;
    if exponent == 0 {
        // A subnormal times the subnormal exponential cannot be rescued.
        return Ok(Some(false));
    }
    let significand = (raw & ((1 << 52) - 1)) | (1 << 52);
    // |g| = m*2^e, so compare ln(m)+(e+1075)ln(2) to -x.
    let k = (exponent - 1023 + 1075) as u128;
    // x is a binary64 in [-1500, -708]; scaling by 2^96 is
    // exact and yields an integer far below the u128 limit.
    let cutoff = (-x * SCALE as f64) as u128;
    let base_lo = k * LN2_LO;
    let base_hi = k * LN2_HI;
    if base_lo > cutoff {
        return Ok(Some(true));
    }
    if base_hi + LN2_HI < cutoff {
        return Ok(Some(false));
    }

    // Meter 32 bounded iterations, including fixed-point products and
    // divisions, only when the exponent bounds alone do not separate.
    budget.charge(264, span())?;
    let (ln_lo, ln_hi) = ln_enclosure(significand);
    if base_lo + ln_lo > cutoff {
        Ok(Some(true))
    } else if base_hi + ln_hi < cutoff {
        Ok(Some(false))
    } else {
        // This fixed precision needn't resolve an arbitrarily close tie.
        // Preserve the historical classification on an ambiguous input.
        Ok(None)
    }
}

fn ln_enclosure(significand: u64) -> (u128, u128) {
    // For m in [1,2), z=(m-1)/(m+1) lies in [0,1/3). Long-divide
    // the fractional fixed-point value in two parts to fit u128.
    let m = u128::from(significand);
    let denominator = m + (1 << 52);
    let first = (m - (1 << 52)) << 72;
    let last = (first % denominator) << 24;
    let lo = ((first / denominator) << 24) + last / denominator;
    let hi = lo + u128::from(last % denominator != 0);

    let lo_squared = mul_bounds(lo, lo).0;
    let hi_squared = mul_bounds(hi, hi).1;
    let (mut lo_power, mut hi_power) = (lo, hi);
    let (mut lo_sum, mut hi_sum) = (0, 0);
    for odd in (1..=63).step_by(2) {
        lo_sum += lo_power / odd;
        hi_sum += (hi_power + odd - 1) / odd;
        lo_power = mul_bounds(lo_power, lo_squared).0;
        hi_power = mul_bounds(hi_power, hi_squared).1;
    }
    // ln(m)=2*sum(z^odd/odd). The remaining geometric upper bound
    // 2*(1/3)^65 / (65*(1-1/9)) is below one fixed-point unit.
    (2 * lo_sum, 2 * hi_sum + 1)
}

fn mul_bounds(left: u128, right: u128) -> (u128, u128) {
    // Exact product of two fixed-point fractions in half-width limbs.
    // All intermediate values fit at most 97 bits.
    let left_low = left & LIMB_MASK;
    let right_low = right & LIMB_MASK;
    let left_high = left >> (BITS / 2);
    let right_high = right >> (BITS / 2);
    let middle = left_low * right_high + left_high * right_low;
    let tail = left_low * right_low + ((middle & LIMB_MASK) << (BITS / 2));
    let floor = left_high * right_high + (middle >> (BITS / 2)) + (tail >> BITS);
    (floor, floor + u128::from(tail & (SCALE - 1) != 0))
}
