//! Exact finite binary64 products for exceptional tensor dot-product replay.
//!
//! Every finite binary64 is an integer significand times at least 2^-1074.
//! Products therefore share a 2^-2148 unit and have at most 4,196 bits.
//! A pairwise difference may contribute two products for each of 65,536
//! terms. The extra 17 bits of carry room fit in the same 66 limbs.

use std::cmp::Ordering;

use crate::{
    diagnostics::{Diagnostic, Span},
    limits::Budget,
    numeric::compensated,
    value::MAX_VECTOR_LENGTH,
};

const LIMBS: usize = 66;
const FRACTION: u64 = (1 << 52) - 1;
type Magnitude = [u64; LIMBS];

fn parts(value: f64) -> (u64, usize) {
    let bits = value.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as usize;
    if exp == 0 {
        (bits & FRACTION, 0)
    } else {
        ((bits & FRACTION) | (1 << 52), exp - 1)
    }
}

fn add_word(dest: &mut Magnitude, mut index: usize, mut word: u64) {
    while word != 0 {
        let (sum, carry) = dest[index].overflowing_add(word);
        dest[index] = sum;
        index += 1;
        word = u64::from(carry);
    }
}

fn add_product(dest: &mut Magnitude, significand: u128, shift: usize) {
    let index = shift / 64;
    let shift = shift % 64;
    let lo = significand as u64;
    let hi = (significand >> 64) as u64;
    add_word(dest, index, lo << shift);
    if shift == 0 {
        add_word(dest, index + 1, hi);
    } else {
        add_word(dest, index + 1, (hi << shift) | (lo >> (64 - shift)));
        add_word(dest, index + 2, hi >> (64 - shift));
    }
}

fn subtract(dest: &mut Magnitude, smaller: &Magnitude) {
    let mut borrow = false;
    for (left, right) in dest.iter_mut().zip(smaller) {
        let (diff, first) = left.overflowing_sub(*right);
        let (diff, second) = diff.overflowing_sub(u64::from(borrow));
        *left = diff;
        borrow = first || second;
    }
    debug_assert!(!borrow);
}

fn round(magnitude: &[u64], negative: bool, min_discard: usize, remainder: bool) -> f64 {
    let Some(index) = magnitude.iter().rposition(|&word| word != 0) else {
        return 0.0;
    };
    let top_bit = 64 * index + 63 - magnitude[index].leading_zeros() as usize;
    let mut discard = top_bit.saturating_sub(52).max(min_discard);
    let limb = discard / 64;
    let bits = discard % 64;
    let mut significant = magnitude[limb] >> bits;
    if bits != 0 {
        significant |= magnitude.get(limb + 1).copied().unwrap_or(0) << (64 - bits);
    }

    let half = discard - 1;
    let half_limb = half / 64;
    let half_mask = 1_u64 << (half % 64);
    let halfway_bit = magnitude[half_limb] & half_mask != 0;
    let sticky = remainder
        || magnitude[half_limb] & (half_mask - 1) != 0
        || magnitude[..half_limb].iter().any(|&word| word != 0);
    if halfway_bit && (sticky || significant & 1 != 0) {
        significant += 1;
    }
    let sign = u64::from(negative) << 63;
    if significant < 1 << 52 {
        return f64::from_bits(sign | significant);
    }
    if significant == 1 << 53 {
        significant >>= 1;
        discard += 1;
    }
    let exponent = (discard - min_discard + 1).min(2047);
    let fraction = if exponent == 2047 {
        0
    } else {
        significant & FRACTION
    };
    f64::from_bits(sign | ((exponent as u64) << 52) | fraction)
}

pub(super) fn dot(
    left: &[crate::value::FiniteFloat],
    right: &[crate::value::FiniteFloat],
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    debug_assert_eq!(left.len(), right.len());
    dot_terms(
        left.iter().zip(right).map(|(a, b)| (a.get(), b.get())),
        budget,
    )
}

/// Replay a bounded iterator of pairs of finite binary64 inputs. The order
/// and strides are supplied by the caller, so no packed input is necessary.
pub(in crate::numeric::tensor) fn dot_terms(
    terms: impl ExactSizeIterator<Item = (f64, f64)>,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    let count = terms.len();
    bounded_dot_terms(terms, count, budget)
}

/// Replay a filtered or strided contraction. Geometry proves the upper
/// bound independent of the sample values; charge it before reading pairs.
pub(in crate::numeric::tensor) fn bounded_dot_terms(
    terms: impl Iterator<Item = (f64, f64)>,
    upper_bound: usize,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    exact_dot(terms, upper_bound, PostScale::Unscaled, budget)
}

/// Replay first, then multiply the exact dot magnitude by the given
/// binary64 scale. Rounding an unscaled dot could already yield infinity
/// or erase a remainder that the scaled result can represent.
pub(in crate::numeric::tensor) fn scaled_dot_terms(
    terms: impl ExactSizeIterator<Item = (f64, f64)>,
    scale: f64,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    debug_assert!(scale > 0.0 && scale <= 1.0);
    let count = terms.len();
    exact_dot(terms, count, PostScale::Binary(scale), budget)
}

/// Compute twice the exact dot of expanded (g*x, -g*y) terms.
/// One output cell may have at most two terms per bounded tensor cell.
pub(in crate::numeric::tensor) fn doubled_dot_terms(
    terms: impl Iterator<Item = (f64, f64)>,
    upper_bound: usize,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    exact_dot(terms, upper_bound, PostScale::Doubled, budget)
}

enum PostScale {
    Unscaled,
    Doubled,
    Binary(f64),
    IntegerDivisor(usize),
}

/// Return the correctly rounded exact average without dividing each term
/// first or requiring the unscaled sum to fit in a binary64 value.
pub(in crate::numeric::tensor) fn mean_terms(
    terms: impl ExactSizeIterator<Item = f64>,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    let count = terms.len();
    debug_assert!(count > 0);
    exact_dot(
        terms.map(|term| (term, 1.0)),
        count,
        PostScale::IntegerDivisor(count),
        budget,
    )
}

/// Preserve the ordinary compensated path for bounded grouped reductions.
/// On exceptional input, replay only the selected members with exact
/// rounding. The denominator is the actual member count, including repeats.
pub(in crate::numeric::tensor) fn grouped_sum_or_mean<I: Iterator<Item = f64>>(
    values: impl Fn() -> I,
    members: usize,
    mean: bool,
    span: Span,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    if members == 0 {
        return Ok(0.0);
    }
    if let Ok(sum) = compensated(values().map(Ok), span) {
        return Ok(if mean { sum / members as f64 } else { sum });
    }
    exact_dot(
        values().map(|value| (value, 1.0)),
        members,
        if mean {
            PostScale::IntegerDivisor(members)
        } else {
            PostScale::Unscaled
        },
        budget,
    )
}

/// A pooling adjoint can have at most one term for each window tap. Keep
/// ordinary divide-first arithmetic, but retry if dividing before combining
/// overlapping nonzero terms can lose subnormal information.
pub(in crate::numeric::tensor) fn pooling_adjoint_mean(
    terms: impl Iterator<Item = f64> + Clone,
    window: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<f64, Diagnostic> {
    debug_assert!((1..=MAX_VECTOR_LENGTH).contains(&window));
    let mut nonzero_terms = 0;
    let mut subnormal = false;
    let ordinary = compensated(
        terms.clone().map(|value| {
            let scaled = value / window as f64;
            if window > 1 && value != 0.0 {
                nonzero_terms += 1;
                subnormal |= !scaled.is_normal();
            }
            Ok(scaled)
        }),
        span,
    );
    if let Ok(sum) = ordinary {
        if !subnormal || nonzero_terms < 2 {
            return Ok(sum);
        }
    }
    exact_dot(
        terms.map(|x| (x, 1.0)),
        window,
        PostScale::IntegerDivisor(window),
        budget,
    )
}

fn exact_dot(
    terms: impl Iterator<Item = (f64, f64)>,
    upper_bound: usize,
    scale: PostScale,
    budget: &mut Budget,
) -> Result<f64, Diagnostic> {
    let terms_per_cell = if matches!(scale, PostScale::Doubled) {
        2
    } else {
        1
    };
    debug_assert!(upper_bound <= terms_per_cell * MAX_VECTOR_LENGTH);
    // Charge the bounded carry walks, accumulator initialization and final
    // comparison/subtraction/rounding before starting the exceptional replay.
    budget.charge(
        (upper_bound as u64 + 2 + u64::from(!matches!(scale, PostScale::Unscaled)))
            * (3 * LIMBS as u64 + 20),
        Span::default(),
    )?;
    let mut positive = [0; LIMBS];
    let mut negative = [0; LIMBS];
    for (index, (left, right)) in terms.enumerate() {
        debug_assert!(index < upper_bound);
        debug_assert!(left.is_finite() && right.is_finite());
        let (a, ea) = parts(left);
        let (b, eb) = parts(right);
        let dest = if left.is_sign_negative() ^ right.is_sign_negative() {
            &mut negative
        } else {
            &mut positive
        };
        add_product(dest, u128::from(a) * u128::from(b), ea + eb);
    }
    let (mut magnitude, negative) = match positive.iter().rev().cmp(negative.iter().rev()) {
        Ordering::Greater => {
            subtract(&mut positive, &negative);
            (positive, false)
        }
        Ordering::Less => {
            subtract(&mut negative, &positive);
            (negative, true)
        }
        Ordering::Equal => return Ok(0.0),
    };
    let scale = match scale {
        PostScale::Unscaled => return Ok(round(&magnitude, negative, 1074, false)),
        // Doubling changes the smallest representable unit by one bit in
        // this fixed-scale accumulator, without rounding at the old scale.
        PostScale::Doubled => return Ok(round(&magnitude, negative, 1073, false)),
        PostScale::Binary(scale) => scale,
        PostScale::IntegerDivisor(divisor) => {
            let divisor = divisor as u128;
            let mut carry = 0_u128;
            for word in magnitude.iter_mut().rev() {
                let combined = (carry << 64) | u128::from(*word);
                *word = (combined / divisor) as u64;
                carry = combined % divisor;
            }
            // Fractional magnitude units affect only the sticky bit:
            // binary64 always discards at least 1,074 of these units.
            return Ok(round(&magnitude, negative, 1074, carry != 0));
        }
    };
    let (sig, shift) = parts(scale);
    let mut scaled = [0; LIMBS + 1];
    // Multiplying a limb by ≤53 bits plus a ≤53-bit carry fits u128.
    // The exact scale representation contributes a factor 2^(shift-1074)
    // to the dot's existing 2^-2148. One additional limb is sufficient.
    let mut carry = 0_u128;
    for (out, word) in scaled.iter_mut().zip(magnitude) {
        let product = u128::from(word) * u128::from(sig) + carry;
        *out = product as u64;
        carry = product >> 64;
    }
    scaled[LIMBS] = carry as u64;
    Ok(round(&scaled, negative, 2148 - shift, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::FiniteFloat;

    fn run(left: &[f64], right: &[f64]) -> f64 {
        let finite = |values: &[f64]| {
            values
                .iter()
                .map(|&value| FiniteFloat::new(value).unwrap())
                .collect::<Vec<_>>()
        };
        let mut budget = crate::numeric::tensor::TensorLimits {
            max_steps: 30_000_000,
            max_vector_bytes: 0,
        }
        .budget();
        dot(&finite(left), &finite(right), &mut budget).unwrap()
    }

    #[test]
    fn exact_replay_retains_subnormal_after_wide_cancellation() {
        let tiny = f64::from_bits(1);
        let large = f64::MAX;
        assert_eq!(run(&[large, tiny, -large], &[2.0, 1.0, 2.0]), tiny);
        assert_eq!(run(&[-tiny], &[0.5]).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(run(&[-tiny, -tiny], &[0.5, 0.5]), -tiny);
    }

    #[test]
    fn doubled_replay_handles_maximum_product_count_and_rounds_once() {
        let count = 2 * MAX_VECTOR_LENGTH;
        let half = count / 2;
        let tiny = f64::from_bits(1);
        let terms = || {
            (0..count).map(|index| match index {
                i if i < half - 1 => (f64::MAX, f64::MAX),
                i if i < count - 2 => (-f64::MAX, f64::MAX),
                _ => (tiny, 0.25),
            })
        };
        let steps = (count as u64 + 3) * (3 * LIMBS as u64 + 20);
        for max_steps in [steps, steps - 1] {
            let mut budget = crate::numeric::tensor::TensorLimits {
                max_steps,
                max_vector_bytes: 0,
            }
            .budget();
            let result = doubled_dot_terms(terms(), count, &mut budget);
            if max_steps == steps {
                assert_eq!(result.unwrap().to_bits(), tiny.to_bits());
            } else {
                assert_eq!(
                    result.unwrap_err().kind,
                    crate::diagnostics::DiagnosticKind::ExecutionLimit,
                );
            }
        }
    }

    #[test]
    fn exact_replay_handles_carry_at_the_normal_and_overflow_boundaries() {
        let tiny = f64::from_bits(1);
        let largest_subnormal = f64::from_bits((1_u64 << 52) - 1);
        assert_eq!(
            run(&[largest_subnormal, tiny], &[1.0, 0.5]),
            f64::MIN_POSITIVE
        );
        let below_half_ulp = f64::from_bits((1023_u64 + 969) << 52);
        let half_ulp = f64::from_bits((1023_u64 + 970) << 52);
        assert_eq!(run(&[f64::MAX, below_half_ulp], &[1.0, 1.0]), f64::MAX);
        assert_eq!(run(&[f64::MAX, half_ulp], &[1.0, 1.0]), f64::INFINITY);
        assert_eq!(
            run(
                &vec![f64::MAX; MAX_VECTOR_LENGTH],
                &vec![f64::MAX; MAX_VECTOR_LENGTH]
            ),
            f64::INFINITY
        );
    }

    #[test]
    fn exact_scaled_replay_rounds_after_scaling_the_exact_magnitude() {
        let tiny = f64::from_bits(1);
        let large = f64::MAX;
        type Trial<'a> = (&'a [(f64, f64)], f64, f64);
        let trials: &[Trial<'_>] = &[
            (&[(large, 2.0)], 0.5, large),
            (&[(large, 2.0), (-large, 2.0), (6.0, 1.0)], 0.5, 3.0),
            (&[(large, 2.0), (-large, 2.0), (tiny, 3.0)], 0.5, 2.0 * tiny),
            (&[(-tiny, 2.0)], 0.25, -0.0),
            (&[(large, 4.0)], 0.5, f64::INFINITY),
        ];
        for &(terms, scale, expected) in trials {
            let mut budget = crate::numeric::tensor::TensorLimits {
                max_steps: 10_000,
                max_vector_bytes: 0,
            }
            .budget();
            let actual = scaled_dot_terms(terms.iter().copied(), scale, &mut budget).unwrap();
            assert_eq!(actual.to_bits(), expected.to_bits(), "{terms:?} * {scale}");
        }
    }

    #[test]
    fn exact_replay_agrees_bit_for_bit_with_hardware_fused_operations() {
        let mut state = 0xf86b_208d_331e_7fa1_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bits = if (state >> 52) & 0x7ff == 0x7ff {
                state ^ (1 << 52)
            } else {
                state
            };
            f64::from_bits(bits)
        };
        for _ in 0..4096 {
            let (left, right, addend) = (next(), next(), next());
            assert_eq!(
                run(&[left, addend], &[right, 1.0]).to_bits(),
                left.mul_add(right, addend).to_bits()
            );
        }
    }
}
