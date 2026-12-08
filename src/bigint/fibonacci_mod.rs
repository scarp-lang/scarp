//! Exact modular Fibonacci via MSB-first fast doubling.
//!
//! The pair invariant is (F(k) mod m, F(k+1) mod m) for the index prefix.
//! No full Fibonacci number is constructed. Like the other modular BigInt
//! operations, this routine is variable-time and not intended for secret data.
use super::*;

impl BigInt {
    pub(crate) fn fibonacci_mod(
        index: i64,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
        [index_span, modulus_span]: [Span; 2],
    ) -> Result<Self, Diagnostic> {
        let n = u64::try_from(index).map_err(|_| {
            Diagnostic::new(
                DiagnosticKind::NumericDomain,
                index_span,
                "bigint_fibonacci_mod index must be nonnegative",
            )
        })?;
        validate_modulus(modulus, budget, span, modulus_span, "bigint_fibonacci_mod")?;
        Self::fibonacci_mod_native_index(u128::from(n), modulus, budget, span)
    }

    pub(crate) fn fibonacci_mod_big(
        index: &Self,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
        [index_span, modulus_span]: [Span; 2],
    ) -> Result<Self, Diagnostic> {
        if index.is_negative() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                index_span,
                "bigint_fibonacci_mod_big index must be nonnegative",
            ));
        }
        budget.check_bigint_digits(index.decimal_digits(), index_span)?;
        validate_modulus(
            modulus,
            budget,
            span,
            modulus_span,
            "bigint_fibonacci_mod_big",
        )?;
        if modulus.limbs.as_slice() == [1] {
            return Self::from_integer(0, budget, span);
        }
        if let Some(n) = index.magnitude_as_u128() {
            return Self::fibonacci_mod_native_index(n, modulus, budget, span);
        }

        let words = index.magnitude_words(budget, index_span)?;
        let (top, lower) = words.split_last().expect("large nonzero index");
        let lower_width = lower.len() * u32::BITS as usize;
        let top_width_below_leading_one = (u32::BITS - 1 - top.leading_zeros()) as usize;
        let bits = (0..lower_width + top_width_below_leading_one)
            .rev()
            .map(|shift| {
                words[shift / u32::BITS as usize] >> (shift % u32::BITS as usize) & 1 != 0
            });
        Self::fibonacci_mod_lower_bits(bits, modulus, budget, span)
    }

    fn fibonacci_mod_native_index(
        n: u128,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        if n == 0 || modulus.limbs.as_slice() == [1] {
            return Self::from_integer(0, budget, span);
        }
        if n == 1 {
            return Self::from_integer(1, budget, span);
        }
        let bits = (0..u128::BITS - 1 - n.leading_zeros())
            .rev()
            .map(|shift| (n >> shift) & 1 != 0);
        Self::fibonacci_mod_lower_bits(bits, modulus, budget, span)
    }

    fn fibonacci_mod_lower_bits(
        bits: impl ExactSizeIterator<Item = bool>,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        if let Some(native) = modulus.magnitude_as_u128() {
            if let Ok(word) = u64::try_from(native) {
                let residue = word_fibonacci_mod(bits, word, budget, span)?;
                return Self::from_word_magnitude(residue, false, budget, span);
            }
            let residue = wide_fibonacci_mod(bits, native, budget, span)?;
            return native_residue(residue, budget, span);
        }

        let one = Self::from_integer(1, budget, span)?;
        let (mut a, mut b) = (one.clone(), one);
        let count = bits.len();
        for (index, odd) in bits.enumerate() {
            budget.charge(1, span)?;
            let last = index + 1 == count;
            if last && odd {
                return odd_residue(&a, &b, modulus, budget, span);
            }
            // F(2k) = F(k) * (2 F(k+1) - F(k)). Every add/subtract
            // produces a canonical residue before the potentially wide product.
            let twice_b = add_residues(&b, &b, modulus, budget, span)?;
            let delta = sub_residues(&twice_b, &a, modulus, budget, span)?;
            let even = Self::modular_product(&a, &delta, modulus, budget, span)?;
            if last {
                return Ok(even);
            }
            let next = odd_residue(&a, &b, modulus, budget, span)?;
            (a, b) = if odd {
                let successor = add_residues(&even, &next, modulus, budget, span)?;
                (next, successor)
            } else {
                (even, next)
            };
        }
        unreachable!("n >= 2 has at least one bit after its leading one")
    }
}

fn validate_modulus(
    modulus: &BigInt,
    budget: &mut Budget,
    span: Span,
    modulus_span: Span,
    function: &str,
) -> Result<(), Diagnostic> {
    if modulus.is_zero() || modulus.is_negative() {
        return Err(Diagnostic::new(
            DiagnosticKind::NumericDomain,
            modulus_span,
            format!("{function} modulus must be positive"),
        ));
    }
    budget.check_bigint_digits(modulus.decimal_digits(), modulus_span)?;
    // A modulus that fits u128 has at most five decimal limbs.
    budget.charge(5, span)
}

fn word_fibonacci_mod(
    bits: impl ExactSizeIterator<Item = bool>,
    modulus: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<u64, Diagnostic> {
    // Prepay the bounded word multiplications, reductions and loop updates.
    budget.charge(bits.len() as u64 * 12, span)?;
    let m = u128::from(modulus);
    let (mut a, mut b) = (1_u128, 1_u128);
    for bit in bits {
        // Each individual product fits u128 even for u64::MAX, but their
        // sum might not, so reduce each square before adding.
        let even = a * ((2 * b + m - a) % m) % m;
        let odd = (a * a % m + b * b % m) % m;
        (a, b) = if bit {
            (odd, (even + odd) % m)
        } else {
            (even, odd)
        };
    }
    Ok(a as u64)
}

fn wide_fibonacci_mod(
    bits: impl ExactSizeIterator<Item = bool>,
    modulus: u128,
    budget: &mut Budget,
    span: Span,
) -> Result<u128, Diagnostic> {
    let (mut a, mut b) = (1, 1);
    for bit in bits {
        budget.charge(4, span)?;
        let twice_b = native_add_mod(b, b, modulus);
        let delta = if twice_b >= a {
            twice_b - a
        } else {
            modulus - (a - twice_b)
        };
        let even = native_mul_mod(a, delta, modulus, budget, span)?;
        let aa = native_mul_mod(a, a, modulus, budget, span)?;
        let bb = native_mul_mod(b, b, modulus, budget, span)?;
        let odd = native_add_mod(aa, bb, modulus);
        (a, b) = if bit {
            (odd, native_add_mod(even, odd, modulus))
        } else {
            (even, odd)
        };
    }
    Ok(a)
}

fn native_add_mod(a: u128, b: u128, modulus: u128) -> u128 {
    let gap = modulus - b;
    if a >= gap {
        a - gap
    } else {
        a + b
    }
}

fn native_mul_mod(
    a: u128,
    b: u128,
    modulus: u128,
    budget: &mut Budget,
    span: Span,
) -> Result<u128, Diagnostic> {
    budget.charge(1, span)?;
    if modulus.is_power_of_two() {
        return Ok(a.wrapping_mul(b) & (modulus - 1));
    }
    if let Some(product) = a.checked_mul(b) {
        return Ok(product % modulus);
    }
    // Scan the smaller residue's bits. Every addition/doubling remains
    // a reduced residue, so no 256-bit product or BigInt is needed.
    let (mut factor, mut multiplier) = (a.max(b), a.min(b));
    let width = u128::BITS - multiplier.leading_zeros();
    budget.charge(2 * u64::from(width), span)?;
    let mut product = 0;
    while multiplier != 0 {
        if multiplier & 1 != 0 {
            product = native_add_mod(product, factor, modulus);
        }
        multiplier >>= 1;
        if multiplier != 0 {
            factor = native_add_mod(factor, factor, modulus);
        }
    }
    Ok(product)
}

fn native_residue(mut value: u128, budget: &mut Budget, span: Span) -> Result<BigInt, Diagnostic> {
    // u128 has at most 39 decimal digits (five base-10^9 limbs).
    budget.charge(5, span)?;
    let mut digits = [0_u32; 5];
    let mut len = 0;
    let radix = u128::from(BASE);
    while value != 0 {
        digits[len] = (value % radix) as u32;
        value /= radix;
        len += 1;
    }
    let mut limbs = buffer(len, budget, span)?;
    limbs.extend_from_slice(&digits[..len]);
    finish(limbs, false, budget, span)
}

fn odd_residue(
    a: &BigInt,
    b: &BigInt,
    modulus: &BigInt,
    budget: &mut Budget,
    span: Span,
) -> Result<BigInt, Diagnostic> {
    // F(2k+1) = F(k)^2 + F(k+1)^2.
    let aa = BigInt::modular_product(a, a, modulus, budget, span)?;
    let bb = BigInt::modular_product(b, b, modulus, budget, span)?;
    add_residues(&aa, &bb, modulus, budget, span)
}

fn add_residues(
    a: &BigInt,
    b: &BigInt,
    modulus: &BigInt,
    budget: &mut Budget,
    span: Span,
) -> Result<BigInt, Diagnostic> {
    // Compare with m-a before summing so the stored answer never needs
    // another decimal digit solely to hold an unreduced sum.
    let gap = add(modulus, &a.negated(), budget, span)?;
    budget.charge(b.limbs.len().max(gap.limbs.len()) as u64, span)?;
    if b >= &gap {
        add(b, &gap.negated(), budget, span)
    } else {
        add(a, b, budget, span)
    }
}

fn sub_residues(
    a: &BigInt,
    b: &BigInt,
    modulus: &BigInt,
    budget: &mut Budget,
    span: Span,
) -> Result<BigInt, Diagnostic> {
    let diff = add(a, &b.negated(), budget, span)?;
    if diff.is_negative() {
        add(modulus, &diff, budget, span)
    } else {
        Ok(diff)
    }
}
