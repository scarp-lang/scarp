//! Fixed-width fallback for finite binary64 sums whose running total overflows.
//!
//! Every finite binary64 value is an integer multiple of 2^-1074. The largest
//! term needs 2098 bits in these units, and a tensor supplies at most 2^16
//! terms. Separate unsigned bins preserve sign and cancellation until the
//! exact magnitude is rounded once, including ties, to nearest/even.

use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
    numeric::compensated,
    value::{finite_number, FiniteFloat, MAX_VECTOR_LENGTH},
};

const WORDS: usize = 34;
const FRACTION_BITS: u32 = 52;
const FRACTION_MASK: u64 = (1 << FRACTION_BITS) - 1;
const SIGN: u64 = 1 << 63;

type Limbs = [u64; WORDS];
const _: () = assert!(2098 + MAX_VECTOR_LENGTH.next_power_of_two().ilog2() as usize <= WORDS * 64);

fn add_word(limbs: &mut Limbs, mut word: usize, mut addend: u64) {
    while addend != 0 {
        let (sum, carry) = limbs[word].overflowing_add(addend);
        limbs[word] = sum;
        word += 1;
        addend = u64::from(carry);
    }
}

fn accumulate(positive: &mut Limbs, negative: &mut Limbs, value: f64) {
    let bits = value.to_bits();
    let exponent = ((bits >> FRACTION_BITS) & 0x7ff) as usize;
    let fraction = bits & FRACTION_MASK;
    let significand = if exponent == 0 {
        fraction
    } else {
        fraction | (1 << FRACTION_BITS)
    };
    let offset = exponent.saturating_sub(1);
    let (word, bit) = (offset / 64, offset % 64);
    let bin = if bits & SIGN == 0 { positive } else { negative };
    add_word(bin, word, significand << bit);
    if bit != 0 {
        add_word(bin, word + 1, significand >> (64 - bit));
    }
}

fn magnitude(positive: &Limbs, negative: &Limbs) -> (Limbs, u64) {
    let (large, small, sign) = if positive.iter().rev().lt(negative.iter().rev()) {
        (negative, positive, SIGN)
    } else {
        (positive, negative, 0)
    };
    let mut difference = [0; WORDS];
    let mut borrow = false;
    for i in 0..WORDS {
        let (partial, first) = large[i].overflowing_sub(small[i]);
        let (digit, second) = partial.overflowing_sub(u64::from(borrow));
        difference[i] = digit;
        borrow = first || second;
    }
    debug_assert!(!borrow);
    (difference, sign)
}

fn rounded_float(limbs: &Limbs, sign: u64) -> f64 {
    let Some(word) = limbs.iter().rposition(|digit| *digit != 0) else {
        return 0.0;
    };
    let highest = word * 64 + (63 - limbs[word].leading_zeros()) as usize;
    if highest < FRACTION_BITS as usize {
        // Subnormals are already exact in minimum-subnormal units.
        return f64::from_bits(sign | limbs[0]);
    }
    let shift = highest - FRACTION_BITS as usize;
    let mut exponent = (shift + 1) as u64;
    let (word, bit) = (shift / 64, shift % 64);
    let mut significand = limbs[word] >> bit;
    if bit != 0 {
        significand |= limbs[word + 1] << (64 - bit);
    }
    if shift != 0 {
        let (round_word, round_bit) = ((shift - 1) / 64, (shift - 1) % 64);
        let round_mask = 1_u64 << round_bit;
        let halfway = limbs[round_word] & round_mask != 0;
        let sticky = limbs[round_word] & (round_mask - 1) != 0
            || limbs[..round_word].iter().any(|word| *word != 0);
        if halfway && (sticky || significand & 1 != 0) {
            significand += 1;
            if significand == 1 << (FRACTION_BITS + 1) {
                exponent += 1;
            }
        }
    }
    if exponent >= 0x7ff {
        return f64::from_bits(sign | (0x7ff << FRACTION_BITS));
    }
    f64::from_bits(sign | (exponent << FRACTION_BITS) | (significand & FRACTION_MASK))
}

pub(super) fn sum_with_overflow_fallback(
    terms: impl ExactSizeIterator<Item = f64> + Clone,
    budget: &mut Budget,
    span: Span,
) -> Result<FiniteFloat, Diagnostic> {
    if let Ok(sum) = compensated(terms.clone().map(Ok), span) {
        return finite_number(sum, span);
    }

    // Two carry chains per input, plus bounded compare/subtract/round and
    // zero-initialization. Charge the work before replaying any terms.
    let work = WORDS as u64 * (2 * terms.len() as u64 + 8);
    budget.charge(work, span)?;
    let mut positive = [0; WORDS];
    let mut negative = [0; WORDS];
    for term in terms {
        accumulate(&mut positive, &mut negative, term);
    }
    let (limbs, sign) = magnitude(&positive, &negative);
    finite_number(rounded_float(&limbs, sign), span)
}

/// Recover a cumulative scan at the first failed floating-point step. Replay
/// the preceding terms once to recover their exact residual, then keep the
/// same bounded bins for subsequent outputs in either traversal direction.
pub(super) fn replay_scan_from(
    terms: impl Iterator<Item = (usize, f64)>,
    first_failed: usize,
    output: &mut [FiniteFloat],
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    // Two bounded carry chains per value and eight word passes to initialize
    // and round. Charge the replay plus the first repaired result up front.
    let replay_work = WORDS as u64 * (2 * (first_failed as u64 + 1) + 8);
    budget.charge(replay_work, span)?;
    let mut positive = [0; WORDS];
    let mut negative = [0; WORDS];
    for (step, (index, value)) in terms.enumerate() {
        if step > first_failed {
            budget.charge(WORDS as u64 * (2 + 8), span)?;
        }
        accumulate(&mut positive, &mut negative, value);
        if step >= first_failed {
            let (limbs, sign) = magnitude(&positive, &negative);
            output[index] = finite_number(rounded_float(&limbs, sign), span)?;
        }
    }
    Ok(())
}
