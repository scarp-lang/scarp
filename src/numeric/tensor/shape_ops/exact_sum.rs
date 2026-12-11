//! Exact fallback for a repeat adjoint whose compensated prefix overflows.

use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
};

// A finite binary64 has fewer than 2^2098 minimum-subnormal units.
// At most 2^16 cotangents enter one lane. Their signed sum therefore
// fits in 2115 bits (including sign), below this fixed scratch bound.
const WORDS: usize = 34;
const FRACTION: u64 = (1_u64 << 52) - 1;

pub(super) fn sum(
    terms: impl Iterator<Item = f64>,
    count: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<f64, Diagnostic> {
    debug_assert!(count <= crate::value::MAX_VECTOR_LENGTH);
    // Precharge the worst carry chain per term, plus fixed magnitude
    // conversion and rounding scans. No logical payload is allocated.
    budget.charge(40 * count as u64 + 112, span)?;
    let mut total = [0_u64; WORDS];
    for value in terms {
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let significand = (bits & FRACTION) | (u64::from(exponent != 0) << 52);
        if significand == 0 {
            continue;
        }
        let shift = exponent.saturating_sub(1);
        let word = shift / 64;
        let offset = shift % 64;
        let low = significand << offset;
        let high = if offset == 0 {
            0
        } else {
            significand >> (64 - offset)
        };
        let negative = bits >> 63 != 0;
        let mut carry = false;
        for (index, slot) in total[word..].iter_mut().enumerate() {
            let chunk = match index {
                0 => low,
                1 => high,
                _ => 0,
            };
            let (next, first, second) = if negative {
                let (difference, first) = slot.overflowing_sub(chunk);
                let (next, second) = difference.overflowing_sub(u64::from(carry));
                (next, first, second)
            } else {
                let (sum, first) = slot.overflowing_add(chunk);
                let (next, second) = sum.overflowing_add(u64::from(carry));
                (next, first, second)
            };
            *slot = next;
            carry = first || second;
            if index >= 1 && !carry {
                break;
            }
        }
        // Two's-complement arithmetic intentionally discards the carry
        // beyond the last word. The mathematical signed sum fits.
    }
    let sign = total[WORDS - 1] & (1_u64 << 63);
    if sign != 0 {
        let mut carry = true;
        for word in &mut total {
            (*word, carry) = (!*word).overflowing_add(u64::from(carry));
        }
    }
    let Some(word) = total.iter().rposition(|&word| word != 0) else {
        return Ok(0.0);
    };
    let top = word * 64 + 63 - total[word].leading_zeros() as usize;
    if top < 52 {
        return Ok(f64::from_bits(sign | total[0]));
    }

    let shift = top - 52;
    let word = shift / 64;
    let offset = shift % 64;
    let mut high = total[word] >> offset;
    if offset != 0 {
        high |= total.get(word + 1).copied().unwrap_or(0) << (64 - offset);
    }
    if shift != 0 {
        let guard = shift - 1;
        let word = guard / 64;
        let offset = guard % 64;
        let round = (total[word] >> offset) & 1 != 0;
        let sticky = total[word] & ((1_u64 << offset) - 1) != 0
            || total[..word].iter().any(|&value| value != 0);
        if round && (sticky || high & 1 != 0) {
            high += 1;
        }
    }
    let mut exponent = top - 51;
    if high == 1_u64 << 53 {
        exponent += 1;
        high >>= 1;
    }
    if exponent >= 0x7ff {
        return Ok(f64::from_bits(sign | (0x7ff_u64 << 52)));
    }
    Ok(f64::from_bits(
        sign | ((exponent as u64) << 52) | (high & FRACTION),
    ))
}
