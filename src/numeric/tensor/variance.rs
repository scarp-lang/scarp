//! Shifted population moments for a strided tensor group.

use crate::{
    diagnostics::{Diagnostic, Span},
    numeric::compensated,
};

pub(super) struct VarianceGroup {
    origin: f64,
    scale: f64,
    count: f64,
    normalized_sum: f64,
}

impl VarianceGroup {
    pub(super) fn new<I: Iterator<Item = f64>>(
        values: impl Fn() -> I,
        count: usize,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
        for x in values() {
            min = min.min(x);
            max = max.max(x);
        }
        // Use the endpoint nearest zero for one-sided data: nearby
        // differences are exact and the spread never overflows. If the group
        // crosses zero, retain original magnitudes until normalization.
        let origin = if min > 0.0 {
            min
        } else if max < 0.0 {
            max
        } else {
            0.0
        };
        let scale = (max - origin).abs().max((min - origin).abs());
        let normalized_sum = if scale == 0.0 {
            0.0
        } else {
            compensated(values().map(|x| Ok((x - origin) / scale)), span)?
        };
        Ok(Self {
            origin,
            scale,
            count: count as f64,
            normalized_sum,
        })
    }

    pub(super) fn population(
        &self,
        values: impl Iterator<Item = f64>,
        span: Span,
    ) -> Result<f64, Diagnostic> {
        if self.scale == 0.0 {
            return Ok(0.0);
        }
        let mean = self.normalized_sum / self.count;
        let squares = values.map(|x| {
            let centered = (x - self.origin) / self.scale - mean;
            Ok(centered * centered)
        });
        // This is the variance of values in [-1,1], so the average of
        // squares is at most one. Scale in this order, never scale^2 first.
        let average = (compensated(squares, span)? / self.count).min(1.0);
        Ok(self.scale * (self.scale * average))
    }

    pub(super) fn physical_sum(
        &self,
        values: impl Iterator<Item = f64>,
        span: Span,
    ) -> Option<f64> {
        compensated(values.map(|x| Ok(x - self.origin)), span).ok()
    }

    pub(super) fn gradient(&self, x: f64, upstream: f64, physical_sum: Option<f64>) -> f64 {
        if self.scale == 0.0 || upstream == 0.0 {
            return 0.0;
        }
        let delta = x - self.origin;
        let factor = 2.0 / (self.count * self.count);
        if let Some(sum) = physical_sum {
            // x*n - sum avoids first rounding the mean to an input (or
            // underflowing it). The fused operation rounds the numerator once.
            let numerator = delta.mul_add(self.count, -sum);
            if numerator.is_finite() {
                let reduced = numerator * factor;
                return if reduced.is_normal() || numerator == 0.0 {
                    reduced * upstream
                } else {
                    exponent_product([numerator, factor, upstream])
                };
            }
        }
        // The physical sum or centered numerator exceeded f64, not
        // necessarily the gradient. Reapply the scale with upstream deferred.
        let numerator = (delta / self.scale).mul_add(self.count, -self.normalized_sum);
        exponent_product([numerator, self.scale, factor, upstream])
    }
}

// Multiply finite factors without intermediate exponent overflow/underflow.
// The significand product stays in [1,2) after each exact power-of-two
// adjustment. Only the final scaling can become a subnormal or infinity.
pub(super) fn exponent_product<const N: usize>(factors: [f64; N]) -> f64 {
    exponent_product_ratio(factors, 1.0)
}

// Evaluate a bounded-size product divided by a positive finite scale,
// without forming a reciprocal or a prematurely rounded subnormal product.
pub(super) fn exponent_product_ratio<const N: usize>(factors: [f64; N], divisor: f64) -> f64 {
    debug_assert!(divisor.is_finite() && divisor > 0.0);
    let mut negative = false;
    let mut mantissa = 1.0;
    let mut exponent = 0_i32;
    for factor in factors {
        if factor == 0.0 {
            return 0.0;
        }
        debug_assert!(factor.is_finite());
        negative ^= factor.is_sign_negative();
        let (fraction, exp) = split_binary(factor.abs());
        mantissa *= fraction;
        exponent += exp;
        if mantissa >= 2.0 {
            mantissa *= 0.5;
            exponent += 1;
        }
    }
    let (fraction, exp) = split_binary(divisor);
    mantissa /= fraction;
    exponent -= exp;
    if mantissa < 1.0 {
        mantissa *= 2.0;
        exponent -= 1;
    }
    let power = |exp: i32| f64::from_bits(((exp + 1023) as u64) << 52);
    let magnitude = match exponent {
        ..=-1076 => 0.0,
        -1075..=-1023 => (mantissa * power(exponent + 1022)) * f64::MIN_POSITIVE,
        -1022..=1023 => mantissa * power(exponent),
        _ => f64::INFINITY,
    };
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

fn split_binary(value: f64) -> (f64, i32) {
    let (bits, adjustment) = if value < f64::MIN_POSITIVE {
        ((value * 4_503_599_627_370_496.0).to_bits(), 52)
    } else {
        (value.to_bits(), 0)
    };
    const MASK: u64 = (1_u64 << 52) - 1;
    let significand = f64::from_bits((bits & MASK) | 1.0_f64.to_bits());
    (significand, (bits >> 52) as i32 - 1023 - adjustment)
}

// Even MAX * exp(-1456) is below half the least binary64 subnormal.
pub(super) const MIN_WEIGHTED_SHIFT: f64 = -1456.0;

/// Compute a weighted exponential tail without first rounding it to zero.
pub(super) fn weighted_exponential_tail(shift: f64, denominator: f64, weight: f64) -> f64 {
    let factor = (shift * 0.25).exp();
    exponent_product([weight / denominator, factor, factor, factor, factor])
}
