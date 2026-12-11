//! Fixed-width exact retry for a finite average with an overflowing sum.

use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
    numeric::compensated,
    value::{finite_number, FiniteFloat, MAX_VECTOR_LENGTH},
};
use std::cmp::Ordering;

// Use units of 2^-1074. A finite binary64 value needs at most 2098
// bits, and a window visits at most MAX_VECTOR_LENGTH (2^16) input
// cells. The two unsigned sums therefore fit in 34 u64 words.
const WORDS: usize = 34;
type Magnitude = [u64; WORDS];

pub(super) fn average<I>(
    terms: impl Fn() -> I,
    count: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<FiniteFloat, Diagnostic>
where
    I: Iterator<Item = f64>,
{
    if let Ok(sum) = compensated(terms().map(Ok), span) {
        return finite_number(sum / count as f64, span);
    }

    // Prepay the second window traversal and worst-case carry chains,
    // plus fixed passes for comparison, subtraction, division and rounding.
    // count includes padded zeros even though we need not visit them.
    debug_assert!((1..=MAX_VECTOR_LENGTH).contains(&count));
    budget.charge((WORDS as u64 + 16) * count as u64 + 8 * WORDS as u64, span)?;
    let (mut positive, mut negative) = ([0; WORDS], [0; WORDS]);
    for value in terms() {
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let fraction = bits & ((1_u64 << 52) - 1);
        let significand = fraction | (u64::from(exponent != 0) << 52);
        let magnitude = if bits >> 63 == 0 {
            &mut positive
        } else {
            &mut negative
        };
        if significand != 0 {
            add(magnitude, significand, exponent.saturating_sub(1));
        }
    }

    let (larger, smaller, sign) = match positive.iter().rev().cmp(negative.iter().rev()) {
        Ordering::Greater => (&mut positive, &negative, 0),
        Ordering::Less => (&mut negative, &positive, 1_u64 << 63),
        Ordering::Equal => return finite_number(0.0, span),
    };
    let mut borrow = false;
    for (a, &b) in larger.iter_mut().zip(smaller) {
        let (difference, first) = a.overflowing_sub(b);
        let (difference, second) = difference.overflowing_sub(u64::from(borrow));
        *a = difference;
        borrow = first || second;
    }
    debug_assert!(!borrow);
    let divisor = count as u64;
    let remainder = divide(larger, divisor);
    finite_number(
        f64::from_bits(sign | rounded(larger, remainder, divisor)),
        span,
    )
}

fn add(words: &mut Magnitude, significand: u64, shift: usize) {
    let wide = u128::from(significand) << (shift % 64);
    let index = shift / 64;
    let (low, carry) = words[index].overflowing_add(wide as u64);
    words[index] = low;
    let high = (wide >> 64) as u64 + u64::from(carry);
    let (next, mut carry) = words[index + 1].overflowing_add(high);
    words[index + 1] = next;
    for word in &mut words[index + 2..] {
        if !carry {
            break;
        }
        (*word, carry) = word.overflowing_add(1);
    }
    debug_assert!(!carry);
}

fn divide(words: &mut Magnitude, divisor: u64) -> u64 {
    let divisor = u128::from(divisor);
    let mut remainder = 0;
    for word in words.iter_mut().rev() {
        let next = (remainder << 64) | u128::from(*word);
        *word = (next / divisor) as u64;
        remainder = next % divisor;
    }
    remainder as u64
}

fn rounded(words: &Magnitude, remainder: u64, divisor: u64) -> u64 {
    let highest = words
        .iter()
        .rposition(|&word| word != 0)
        .map_or(0, |i| i * 64 + 63 - words[i].leading_zeros() as usize);
    let mut cut = highest.saturating_sub(52);
    let offset = cut % 64;
    let mut retained = words[cut / 64] >> offset;
    if offset != 0 {
        retained |= words[cut / 64 + 1] << (64 - offset);
    }

    // For subnormals (and the smallest normal binade) the division
    // remainder alone decides rounding. Higher binades also discard
    // integer quotient bits; a nonzero remainder then supplies stickiness.
    let round_up = if cut == 0 {
        let twice = remainder * 2;
        twice > divisor || (twice == divisor && retained & 1 != 0)
    } else {
        let i = (cut - 1) / 64;
        let guard = 1_u64 << ((cut - 1) % 64);
        let sticky = remainder != 0
            || words[i] & (guard - 1) != 0
            || words[..i].iter().any(|&word| word != 0);
        words[i] & guard != 0 && (sticky || retained & 1 != 0)
    };
    retained += u64::from(round_up);
    if retained < 1_u64 << 52 {
        return retained;
    }
    if retained == 1_u64 << 53 {
        retained >>= 1;
        cut += 1;
    }
    // An average of finite values and zero padding cannot exceed MAX.
    debug_assert!(cut < 2046);
    (((cut + 1) as u64) << 52) | (retained & ((1_u64 << 52) - 1))
}
