//! Exact-binary fallback for broadcast adjoints with a wide intermediate.
//!
//! A finite float is an integer multiple of the least positive subnormal.
//! Sum positive and negative magnitudes in that unit on the stack. Round
//! only the exact signed difference back to a binary64, so the large terms
//! can cancel without flushing even a least-subnormal residual.

use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
    value::{finite_number, FiniteFloat, MAX_VECTOR_LENGTH},
};

const FRACTION_BITS: usize = 52;
const FRACTION_MASK: u64 = (1 << FRACTION_BITS) - 1;
const STORED_INFINITE_EXPONENT: usize = 2047;
// The largest finite float can reach bit 2097 in subnormal units. At
// most MAX_VECTOR_LENGTH terms add at most ceil(log2(MAX_VECTOR_LENGTH))
// extra bits; ceil(log2(n)) <= usize::BITS, even on a wider target.
const LIMBS: usize = (2098 + usize::BITS as usize).div_ceil(64);
type Magnitude = [u64; LIMBS];

fn add_word(magnitude: &mut Magnitude, at: usize, mut word: u64) {
    for cell in &mut magnitude[at..] {
        if word == 0 {
            return;
        }
        let (sum, carry) = cell.overflowing_add(word);
        *cell = sum;
        word = u64::from(carry);
    }
    debug_assert_eq!(word, 0, "bounded finite inputs fit in the accumulator");
}

fn add_finite(positive: &mut Magnitude, negative: &mut Magnitude, term: FiniteFloat) {
    let bits = term.get().to_bits();
    let stored_exponent = ((bits >> FRACTION_BITS) & 0x7ff) as usize;
    let fraction = bits & FRACTION_MASK;
    let (significand, shift) = if stored_exponent == 0 {
        (fraction, 0)
    } else {
        (fraction | (1 << FRACTION_BITS), stored_exponent - 1)
    };
    let magnitude = if bits >> 63 == 0 { positive } else { negative };
    let (index, offset) = (shift / 64, shift % 64);
    add_word(magnitude, index, significand << offset);
    if offset != 0 {
        add_word(magnitude, index + 1, significand >> (64 - offset));
    }
}

fn difference(mut greater: Magnitude, smaller: Magnitude) -> Magnitude {
    let mut borrow = false;
    for (left, right) in greater.iter_mut().zip(smaller) {
        let (reduced, crossed) = left.overflowing_sub(right);
        let (reduced, crossed_with_borrow) = reduced.overflowing_sub(u64::from(borrow));
        *left = reduced;
        borrow = crossed || crossed_with_borrow;
    }
    debug_assert!(!borrow, "first operand is the larger magnitude");
    greater
}

fn rounded(magnitude: Magnitude, negative: bool) -> f64 {
    let Some(high_limb) = magnitude.iter().rposition(|&word| word != 0) else {
        return 0.0;
    };
    let high_bit = high_limb * 64 + (63 - magnitude[high_limb].leading_zeros() as usize);
    let sign = u64::from(negative) << 63;
    if high_bit <= FRACTION_BITS {
        // Subnormal and smallest normal binade are consecutive integer
        // encodings in the same least-subnormal unit.
        return f64::from_bits(sign | magnitude[0]);
    }
    let exponent = high_bit - FRACTION_BITS + 1;
    if exponent >= STORED_INFINITE_EXPONENT {
        return f64::from_bits(sign | (0x7ff << FRACTION_BITS));
    }
    let shift = high_bit - FRACTION_BITS;
    let (index, offset) = (shift / 64, shift % 64);
    let mut significand = magnitude[index] >> offset;
    if offset != 0 {
        significand |= magnitude[index + 1] << (64 - offset);
    }
    let (guard_index, guard_offset) = ((shift - 1) / 64, (shift - 1) % 64);
    let guard = magnitude[guard_index] & (1 << guard_offset) != 0;
    let sticky = magnitude[guard_index] & ((1 << guard_offset) - 1) != 0
        || magnitude[..guard_index].iter().any(|&word| word != 0);
    let round_up = guard && (sticky || significand & 1 != 0);
    // Adding to the fraction field naturally propagates a rounding carry
    // into the exponent, including a tie on the overflow threshold.
    f64::from_bits(
        sign | (((exponent as u64) << FRACTION_BITS)
            + (significand & FRACTION_MASK)
            + u64::from(round_up)),
    )
}

pub(super) fn replay(
    terms: impl Iterator<Item = Result<f64, Diagnostic>>,
    count: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<f64, Diagnostic> {
    debug_assert!(count <= MAX_VECTOR_LENGTH);
    // Account two possible carry walks per term, replayed local kernels,
    // and the final magnitude comparison, subtraction and rounding. No
    // heap resize or replay is charged on the common compensated path.
    budget.charge(
        (2 * LIMBS as u64 + 12) * count as u64 + 5 * LIMBS as u64,
        span,
    )?;
    let mut positive = [0; LIMBS];
    let mut negative = [0; LIMBS];
    for term in terms {
        add_finite(&mut positive, &mut negative, finite_number(term?, span)?);
    }
    let negative_wins = negative.iter().rev().cmp(positive.iter().rev()).is_gt();
    let magnitude = if negative_wins {
        difference(negative, positive)
    } else {
        difference(positive, negative)
    };
    finite_number(rounded(magnitude, negative_wins), span).map(FiniteFloat::get)
}
