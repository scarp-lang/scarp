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
        if modulus.is_zero() || modulus.is_negative() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                modulus_span,
                "bigint_fibonacci_mod modulus must be positive",
            ));
        }
        budget.check_bigint_digits(modulus.decimal_digits(), modulus_span)?;
        // A modulus that fits a u64 has at most three decimal limbs.
        budget.charge(4, span)?;
        if n == 0 || modulus.limbs.as_slice() == [1] {
            return Self::from_integer(0, budget, span);
        }
        if n == 1 {
            return Self::from_integer(1, budget, span);
        }
        if modulus.limbs.len() <= 3 {
            if let Some(word) = modulus
                .magnitude_as_u128()
                .and_then(|m| u64::try_from(m).ok())
            {
                let residue = word_fibonacci_mod(n, word, budget, span)?;
                return Self::from_word_magnitude(residue, false, budget, span);
            }
        }

        let one = Self::from_integer(1, budget, span)?;
        let (mut a, mut b) = (one.clone(), one);
        for shift in (0..lower_bits(n)).rev() {
            budget.charge(1, span)?;
            let odd = (n >> shift) & 1 != 0;
            if shift == 0 && odd {
                return odd_residue(&a, &b, modulus, budget, span);
            }
            // F(2k) = F(k) * (2 F(k+1) - F(k)). Every add/subtract
            // produces a canonical residue before the potentially wide product.
            let twice_b = add_residues(&b, &b, modulus, budget, span)?;
            let delta = sub_residues(&twice_b, &a, modulus, budget, span)?;
            let even = Self::modular_product(&a, &delta, modulus, budget, span)?;
            if shift == 0 {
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

fn lower_bits(n: u64) -> u32 {
    debug_assert!(n >= 2);
    u64::BITS - 1 - n.leading_zeros()
}

fn word_fibonacci_mod(
    n: u64,
    modulus: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<u64, Diagnostic> {
    let steps = lower_bits(n);
    // Prepay the bounded word multiplications, reductions and loop updates.
    budget.charge(u64::from(steps) * 12, span)?;
    let m = u128::from(modulus);
    let (mut a, mut b) = (1_u128, 1_u128);
    for shift in (0..steps).rev() {
        // Each individual product fits u128 even for u64::MAX, but their
        // sum might not, so reduce each square before adding.
        let even = a * ((2 * b + m - a) % m) % m;
        let odd = (a * a % m + b * b % m) % m;
        (a, b) = if (n >> shift) & 1 != 0 {
            (odd, (even + odd) % m)
        } else {
            (even, odd)
        };
    }
    Ok(a as u64)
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
