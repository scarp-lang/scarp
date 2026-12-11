//! Bounded overflow retry for the source-level vector dot product.

use super::*;
use std::cmp::Ordering;

// The unit of the fixed-point integers is 2^-2148, the smallest
// nonzero product of two finite binary64 values. Each product is
// strictly less than 2^2048, and at most 2^16 terms can have either
// sign, so both unsigned sums are strictly less than 2^4212 units.
const WORDS: usize = 66;
type Magnitude = [u64; WORDS];

pub(super) fn evaluate(
    left: &NumericVector,
    right: &NumericVector,
    budget: &mut Budget,
    span: Span,
) -> Result<FiniteFloat, Diagnostic> {
    let pairs = || left.as_slice().iter().zip(right.as_slice());
    let rounded_products =
        pairs().map(|(a, b)| finite_number(a.get() * b.get(), span).map(FiniteFloat::get));
    if let Ok(result) = compensated(rounded_products, span) {
        // Keep the ordinary compensated result and its historical work cost.
        return finite_number(result, span);
    }

    // A carry can traverse the full fixed accumulator. Charge for a
    // worst-case traversal per pair and for fixed comparison, subtraction
    // and final rounding passes before starting the retry.
    budget.charge(
        (WORDS as u64 + 16) * left.len() as u64 + 6 * WORDS as u64,
        span,
    )?;
    let (mut positive, mut negative) = ([0; WORDS], [0; WORDS]);
    for (a, b) in pairs() {
        let a = a.get().to_bits();
        let b = b.get().to_bits();
        let (a_significand, a_shift) = unsigned_parts(a);
        let (b_significand, b_shift) = unsigned_parts(b);
        let product = u128::from(a_significand) * u128::from(b_significand);
        if product != 0 {
            let magnitude = if (a ^ b) >> 63 == 0 {
                &mut positive
            } else {
                &mut negative
            };
            add_shifted(magnitude, product, a_shift + b_shift);
        }
    }

    let (larger, smaller, sign) = match positive.iter().rev().cmp(negative.iter().rev()) {
        Ordering::Greater => (&mut positive, &negative, 0),
        Ordering::Less => (&mut negative, &positive, 1_u64 << 63),
        Ordering::Equal => return finite_number(0.0, span),
    };
    let mut borrow = false;
    for (p, &n) in larger.iter_mut().zip(smaller) {
        let (difference, first) = p.overflowing_sub(n);
        let (difference, second) = difference.overflowing_sub(u64::from(borrow));
        *p = difference;
        borrow = first || second;
    }
    debug_assert!(!borrow);
    finite_number(f64::from_bits(sign | rounded_bits(larger)), span)
}

// Express a finite binary64 magnitude as significand * 2^(shift - 1074).
fn unsigned_parts(bits: u64) -> (u64, usize) {
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & ((1_u64 << 52) - 1);
    (
        fraction | (u64::from(exponent != 0) << 52),
        exponent.saturating_sub(1),
    )
}

fn add_shifted(words: &mut Magnitude, product: u128, shift: usize) {
    let index = shift / 64;
    let offset = shift % 64;
    let lower = (product << offset) as u64;
    let middle = (product >> (64 - offset)) as u64;
    let upper = if offset == 0 {
        0
    } else {
        (product >> (128 - offset)) as u64
    };

    let mut carry = false;
    for (word, piece) in words[index..].iter_mut().zip([lower, middle, upper]) {
        let (total, first) = word.overflowing_add(piece);
        let (total, second) = total.overflowing_add(u64::from(carry));
        *word = total;
        carry = first || second;
    }
    for word in words[index + 3..].iter_mut() {
        if !carry {
            break;
        }
        (*word, carry) = word.overflowing_add(1);
    }
    debug_assert!(!carry);
}

fn rounded_bits(words: &Magnitude) -> u64 {
    let top = words.iter().rposition(|&word| word != 0).expect("nonzero");
    let highest = top * 64 + 63 - words[top].leading_zeros() as usize;
    // Keep at most 53 significant bits. In the subnormal range retain
    // only whole minimum-subnormal units (2^1074 of our product units).
    let mut cutoff = 1074.max(highest.saturating_sub(52));
    let mut retained = words[cutoff / 64] >> (cutoff % 64);
    if cutoff % 64 != 0 {
        retained |= words[cutoff / 64 + 1] << (64 - cutoff % 64);
    }
    let guard_index = (cutoff - 1) / 64;
    let guard = 1_u64 << ((cutoff - 1) % 64);
    let guard_word = words[guard_index];
    let sticky =
        guard_word & (guard - 1) != 0 || words[..guard_index].iter().any(|&word| word != 0);
    if guard_word & guard != 0 && (sticky || retained & 1 != 0) {
        retained += 1;
    }
    if retained < 1_u64 << 52 {
        return retained;
    }
    if retained == 1_u64 << 53 {
        retained >>= 1;
        cutoff += 1;
    }
    let exponent = cutoff - 1073;
    if exponent >= 0x7ff {
        return f64::INFINITY.to_bits();
    }
    ((exponent as u64) << 52) | (retained & ((1_u64 << 52) - 1))
}
