//! Retry an apparent zero covariance when pivoting lost an input bit.
//!
//! Work in integer units of 2^-1074 (2^-2148 for products). A binary64 value
//! needs at most 2098 bits; N <= 2^16, so a signed sum fits in 34 limbs and
//! N*sum(x*y) - sum(x)*sum(y) needs at most 4230 bits, within 67 limbs.
//! These arrays are stack scratch, independent of the BigInt quotas.

use super::*;

const SUM_LIMBS: usize = 34;
const PRODUCT_LIMBS: usize = 67;

#[derive(Clone)]
struct Mag<const N: usize>([u64; N]);

impl<const N: usize> Mag<N> {
    fn zero() -> Self {
        Self([0; N])
    }

    fn add_shifted(&mut self, bits: u128, shift: u32) {
        if bits == 0 {
            return;
        }
        let start = (shift / 64) as usize;
        let shift = shift % 64;
        let (low, high) = (bits as u64, (bits >> 64) as u64);
        let words = if shift == 0 {
            [low, high, 0]
        } else {
            [
                low << shift,
                (high << shift) | (low >> (64 - shift)),
                high >> (64 - shift),
            ]
        };
        let mut carry = 0_u128;
        for (i, word) in words.into_iter().enumerate() {
            carry += u128::from(word);
            if let Some(place) = self.0.get_mut(start + i) {
                carry += u128::from(*place);
                *place = carry as u64;
                carry >>= 64;
            } else {
                debug_assert_eq!(carry, 0);
            }
        }
        for place in self.0.iter_mut().skip(start + 3) {
            if carry == 0 {
                break;
            }
            carry += u128::from(*place);
            *place = carry as u64;
            carry >>= 64;
        }
        debug_assert_eq!(carry, 0);
    }

    fn times_count(&mut self, n: usize) {
        let mut carry = 0_u128;
        for word in &mut self.0 {
            carry += u128::from(*word) * n as u128;
            *word = carry as u64;
            carry >>= 64;
        }
        debug_assert_eq!(carry, 0);
    }

    fn add(mut self, other: &Self) -> Self {
        let mut carry = 0_u128;
        for (left, right) in self.0.iter_mut().zip(other.0.iter()) {
            carry += u128::from(*left) + u128::from(*right);
            *left = carry as u64;
            carry >>= 64;
        }
        debug_assert_eq!(carry, 0);
        self
    }

    fn subtract(mut self, other: &Self) -> Self {
        let mut borrow = false;
        for (left, right) in self.0.iter_mut().zip(other.0.iter()) {
            let (difference, first) = left.overflowing_sub(*right);
            let (difference, second) = difference.overflowing_sub(u64::from(borrow));
            *left = difference;
            borrow = first || second;
        }
        debug_assert!(!borrow);
        self
    }

    /// Return a rounded [1,2] mantissa and floor exponent before rounding.
    /// The guard and every discarded low word participate in ties to even.
    fn leading(&self) -> Option<(f64, i32)> {
        let word = self.0.iter().rposition(|&word| word != 0)?;
        let top = word * 64 + 63 - self.0[word].leading_zeros() as usize;
        let start = top.saturating_sub(52);
        let (i, offset) = (start / 64, start % 64);
        let mut leading = self.0[i] >> offset;
        if offset != 0 {
            leading |= self.0.get(i + 1).copied().unwrap_or(0) << (64 - offset);
        }
        if start != 0 {
            let discarded = start - 1;
            let (i, offset) = (discarded / 64, discarded % 64);
            let guard = self.0[i] >> offset & 1;
            let sticky = self.0[i] & ((1_u64 << offset) - 1) != 0
                || self.0[..i].iter().any(|&word| word != 0);
            if guard != 0 && (sticky || leading & 1 != 0) {
                leading += 1;
            }
        }
        Some((leading as f64 / power(top.min(52) as i32), top as i32))
    }
}

#[derive(Clone)]
struct Signed<const N: usize> {
    positive: Mag<N>,
    negative: Mag<N>,
}

impl<const N: usize> Signed<N> {
    fn zero() -> Self {
        Self {
            positive: Mag::zero(),
            negative: Mag::zero(),
        }
    }

    fn add(&mut self, negative: bool, bits: u128, shift: u32) {
        if negative {
            self.negative.add_shifted(bits, shift);
        } else {
            self.positive.add_shifted(bits, shift);
        }
    }

    fn collapse(self) -> (bool, Mag<N>) {
        if self
            .positive
            .0
            .iter()
            .rev()
            .cmp(self.negative.0.iter().rev())
            .is_lt()
        {
            (true, self.negative.subtract(&self.positive))
        } else {
            (false, self.positive.subtract(&self.negative))
        }
    }
}

fn multiply(left: &Mag<SUM_LIMBS>, right: &Mag<SUM_LIMBS>) -> Mag<PRODUCT_LIMBS> {
    let mut product = Mag::zero();
    for (i, &left) in left.0.iter().enumerate() {
        let mut carry = 0_u128;
        for (j, &right) in right.0.iter().enumerate() {
            carry += u128::from(left) * u128::from(right) + u128::from(product.0[i + j]);
            product.0[i + j] = carry as u64;
            carry >>= 64;
        }
        if let Some(word) = product.0.get_mut(i + SUM_LIMBS) {
            *word = carry as u64;
        } else {
            debug_assert_eq!(carry, 0);
        }
    }
    product
}

// Decode into sign, integer significand and shift above the minimum subnormal.
fn parts(value: f64) -> (bool, u64, u32) {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) as u32) & 0x7ff;
    let fraction = bits & ((1_u64 << 52) - 1);
    (
        value.is_sign_negative(),
        fraction | (u64::from(exponent != 0) << 52),
        exponent.saturating_sub(1),
    )
}

fn power(exponent: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&exponent));
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

// The value must be positive and finite.
fn normalized(value: f64) -> (f64, i32) {
    let (_, bits, shift) = parts(value);
    let top = 63 - bits.leading_zeros() as i32;
    (bits as f64 / power(top), top + shift as i32 - 1074)
}

fn scale(mantissa: f64, exponent: i32) -> f64 {
    match exponent {
        ..=-1076 => 0.0,
        -1075..=-1023 => (mantissa * power(exponent + 1022)) * f64::MIN_POSITIVE,
        -1022..=1023 => mantissa * power(exponent),
        _ => f64::INFINITY,
    }
}

pub(super) fn lost_pivot_bits(axis: &Centered<'_>) -> bool {
    let factor = if axis.half { 0.5 } else { 1.0 };
    let anchor = axis.anchor * factor;
    axis.values.iter().any(|value| {
        let value = value.get();
        let shifted = value * factor - anchor;
        (shifted + anchor) / factor != value
    })
}

pub(super) fn retry(
    x: &Centered<'_>,
    y: &Centered<'_>,
    norm: f64,
    budget: &mut Budget,
    span: Span,
) -> Result<f64, Diagnostic> {
    let n = x.values.len();
    // Prepay the worst per-lane carry scans and fixed-volume limb arithmetic.
    // This accounting is independent of sign, density and cancellation.
    budget.charge(200 * n as u64 + 12_000, span)?;
    let mut x_sum = Signed::<SUM_LIMBS>::zero();
    let mut y_sum = Signed::<SUM_LIMBS>::zero();
    let mut products = Signed::<PRODUCT_LIMBS>::zero();
    for (&left, &right) in x.values.iter().zip(y.values) {
        let (a, l, s) = parts(left.get());
        let (b, r, t) = parts(right.get());
        x_sum.add(a, u128::from(l), s);
        y_sum.add(b, u128::from(r), t);
        products.add(a ^ b, u128::from(l) * u128::from(r), s + t);
    }
    let (a, x_sum) = x_sum.collapse();
    let (b, y_sum) = y_sum.collapse();
    let bias = multiply(&x_sum, &y_sum);
    products.positive.times_count(n);
    products.negative.times_count(n);
    if a ^ b {
        products.positive = products.positive.add(&bias);
    } else {
        products.negative = products.negative.add(&bias);
    }
    let (negative, exact) = products.collapse();
    let Some((numerator, exponent)) = exact.leading() else {
        return Ok(0.0);
    };

    // Correlation uses the same approximate norm as the ordinary path. Keep
    // original axis scales as mantissa/exponent pairs so neither scale
    // product nor the centered covariance itself has to fit in binary64.
    let (x_scale, x_exp) = normalized(x.scale);
    let (y_scale, y_exp) = normalized(y.scale);
    let (mantissa, adjustment) = normalized(numerator / (n as f64 * x_scale * y_scale * norm));
    let scaled = scale(
        mantissa,
        exponent - 2148 - x_exp - y_exp - i32::from(x.half) - i32::from(y.half) + adjustment,
    );
    Ok(if negative { -scaled } else { scaled })
}
