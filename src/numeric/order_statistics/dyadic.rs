//! A small exact accumulator for a handful of binary64 products.
//!
//! Each finite binary64 is an integer of at most 53 bits times a power of
//! two. Keep the signed product terms in separate fixed-size magnitudes and
//! round their difference once. This avoids premature rounding of a sum,
//! difference, or scaling factor at the subnormal and overflow boundaries.
//! This is not a general arbitrary-precision arithmetic type.

const FRACTION_BITS: u32 = 52;
const HIDDEN_BIT: u64 = 1 << FRACTION_BITS;
const FRACTION_MASK: u64 = HIDDEN_BIT - 1;

// A product of two minimum subnormals, then divided by two, has exponent
// -2149. A product of two maximum finite values is below 2^2048.
// Three such products sum to less than 2^2050, so 66 limbs (4224 bits)
// suffice at the fixed exponent -2149, including intermediate cancellation.
const BASE_EXPONENT: i32 = -2149;
const LIMBS: usize = 66;
type Magnitude = [u64; LIMBS];

/// Decompose a finite binary64 into (sign, integer significand, exponent).
fn parts(value: f64) -> (bool, u64, i32) {
    let bits = value.to_bits();
    let exponent = ((bits >> FRACTION_BITS) & 0x7ff) as i32;
    let fraction = bits & FRACTION_MASK;
    debug_assert!(exponent < 0x7ff, "finite input only");
    let (significand, power) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (HIDDEN_BIT | fraction, exponent - 1075)
    };
    (bits >> 63 != 0, significand, power)
}

/// Add one little-endian word, propagating its carry exactly.
fn add_word(magnitude: &mut Magnitude, mut index: usize, mut word: u64) {
    while word != 0 {
        let (sum, carry) = magnitude[index].overflowing_add(word);
        magnitude[index] = sum;
        word = u64::from(carry);
        index += 1;
    }
}

/// A 106-bit product may straddle three 64-bit limbs.
fn add_shifted(magnitude: &mut Magnitude, product: u128, shift: usize) {
    let index = shift / 64;
    let offset = shift % 64;
    let lower = product as u64;
    let upper = (product >> 64) as u64;
    if offset == 0 {
        add_word(magnitude, index, lower);
        add_word(magnitude, index + 1, upper);
    } else {
        add_word(magnitude, index, lower << offset);
        add_word(
            magnitude,
            index + 1,
            (lower >> (64 - offset)) | (upper << offset),
        );
        add_word(magnitude, index + 2, upper >> (64 - offset));
    }
}

fn compare(left: &Magnitude, right: &Magnitude) -> std::cmp::Ordering {
    left.iter().rev().cmp(right.iter().rev())
}

/// Subtract an equal or smaller unsigned magnitude in place.
fn subtract(left: &mut Magnitude, right: &Magnitude) {
    let mut borrow = false;
    for (a, b) in left.iter_mut().zip(right) {
        let (difference, first_borrow) = a.overflowing_sub(*b);
        let (difference, second_borrow) = difference.overflowing_sub(u64::from(borrow));
        *a = difference;
        borrow = first_borrow || second_borrow;
    }
    debug_assert!(!borrow);
}

fn bit(magnitude: &Magnitude, index: usize) -> bool {
    magnitude[index / 64] & (1 << (index % 64)) != 0
}

/// Whether any bit strictly below this index is nonzero.
fn sticky_below(magnitude: &Magnitude, index: usize) -> bool {
    let full_words = index / 64;
    let remainder = index % 64;
    magnitude[..full_words].iter().any(|&word| word != 0)
        || (remainder != 0 && magnitude[full_words] & ((1 << remainder) - 1) != 0)
}

/// Extract at most 53 significant bits, accounting for a limb boundary.
fn shifted_word(magnitude: &Magnitude, shift: usize) -> u64 {
    let index = shift / 64;
    let offset = shift % 64;
    let mut word = magnitude[index] >> offset;
    if offset != 0 && index + 1 < LIMBS {
        word |= magnitude[index + 1] << (64 - offset);
    }
    word
}

/// Round an exact signed magnitude to nearest binary64, ties to even.
/// Finite overflow is left as infinity for the caller's ordinary diagnostic.
fn round(magnitude: &Magnitude, negative: bool) -> f64 {
    let sign = u64::from(negative) << 63;
    let Some(word_index) = magnitude.iter().rposition(|&word| word != 0) else {
        return f64::from_bits(sign);
    };
    let highest = word_index * 64 + (63 - magnitude[word_index].leading_zeros()) as usize;

    // Normals keep their leading 53 bits. Subnormals instead use a fixed
    // quantum of 2^-1074; this also handles values smaller than one quantum.
    let subnormal_shift = (-1074 - BASE_EXPONENT) as usize;
    let mut shift = highest
        .saturating_sub(FRACTION_BITS as usize)
        .max(subnormal_shift);
    let mut significand = shifted_word(magnitude, shift);
    let guard = bit(magnitude, shift - 1);
    if guard && (significand & 1 != 0 || sticky_below(magnitude, shift - 1)) {
        significand += 1;
    }
    if significand < HIDDEN_BIT {
        return f64::from_bits(sign | significand);
    }
    if significand == HIDDEN_BIT << 1 {
        significand >>= 1;
        shift += 1;
    }

    let exponent = BASE_EXPONENT + shift as i32 + FRACTION_BITS as i32;
    if exponent > 1023 {
        return f64::INFINITY.copysign(f64::from_bits(sign));
    }
    debug_assert!(exponent >= -1022);
    f64::from_bits(
        sign | (((exponent + 1023) as u64) << FRACTION_BITS) | (significand & FRACTION_MASK),
    )
}

/// Sum up to three exact products, each optionally halved or negated.
/// Inputs must be finite. The fixed accumulator requires no heap budget.
pub(in crate::numeric) struct ProductSum {
    positive: Magnitude,
    negative: Magnitude,
}

impl ProductSum {
    pub(in crate::numeric) fn new() -> Self {
        Self {
            positive: [0; LIMBS],
            negative: [0; LIMBS],
        }
    }

    pub(in crate::numeric) fn add(&mut self, a: f64, b: f64, halve: bool, negate: bool) {
        let (sign_a, significand_a, exponent_a) = parts(a);
        let (sign_b, significand_b, exponent_b) = parts(b);
        let product = u128::from(significand_a) * u128::from(significand_b);
        if product == 0 {
            return;
        }
        let exponent = exponent_a + exponent_b - i32::from(halve);
        let shift = (exponent - BASE_EXPONENT) as usize;
        let magnitude = if sign_a ^ sign_b ^ negate {
            &mut self.negative
        } else {
            &mut self.positive
        };
        add_shifted(magnitude, product, shift);
    }

    pub(in crate::numeric) fn finish(mut self) -> f64 {
        match compare(&self.positive, &self.negative) {
            std::cmp::Ordering::Equal => 0.0,
            std::cmp::Ordering::Greater => {
                subtract(&mut self.positive, &self.negative);
                round(&self.positive, false)
            }
            std::cmp::Ordering::Less => {
                subtract(&mut self.negative, &self.positive);
                round(&self.negative, true)
            }
        }
    }
}
