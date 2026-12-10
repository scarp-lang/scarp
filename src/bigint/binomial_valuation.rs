//! Exact p-adic valuations of binomial coefficients, without expansion.
use super::{utilities::prime_u64, *};

impl BigInt {
    /// Kummer: the exponent of the prime p in C(n, k) is the number
    /// of base-p borrows in n-k, equivalently the carries in k+(n-k).
    pub(crate) fn binomial_prime_valuation(
        n: &Self,
        k: &Self,
        prime: i64,
        budget: &mut Budget,
        span: Span,
        [n_span, k_span, prime_span]: [Span; 3],
    ) -> Result<i64, Diagnostic> {
        if n.is_negative() {
            return Err(domain(n_span, "binomial valuation requires nonnegative n"));
        }
        if k.is_negative() {
            return Err(domain(k_span, "binomial valuation requires nonnegative k"));
        }
        budget.check_bigint_digits(n.decimal_digits(), n_span)?;
        budget.check_bigint_digits(k.decimal_digits(), k_span)?;
        budget.charge(n.limbs.len().max(k.limbs.len()) as u64 + 1, span)?;
        let comparison = n.cmp(k);
        if comparison == Ordering::Less {
            return Err(domain(k_span, "binomial valuation requires k <= n"));
        }

        let prime = u64::try_from(prime).unwrap_or_default();
        if !prime_u64(prime, budget, prime_span)? {
            return Err(domain(
                prime_span,
                "binomial valuation requires a prime radix",
            ));
        }
        if comparison == Ordering::Equal || k.is_zero() {
            return Ok(0);
        }

        let (radix, width) = radix_chunk(prime, budget, span)?;
        let mut n = RadixDigits::new(n, budget, n_span)?;
        let mut k = RadixDigits::new(k, budget, k_span)?;
        let mut borrow = false;
        let mut count = 0_i64;
        while !k.is_empty() || borrow {
            let mut nd = n.take(radix, budget, n_span)?;
            let mut kd = k.take(radix, budget, k_span)?;
            for _ in 0..width {
                if kd == 0 && !borrow {
                    break;
                }
                budget.charge(1, span)?;
                let n_digit = nd % prime;
                let k_digit = kd % prime;
                // Comparing incoming borrow on ties avoids digit+1 overflow.
                borrow = n_digit < k_digit || n_digit == k_digit && borrow;
                count += i64::from(borrow);
                nd /= prime;
                kd /= prime;
            }
        }
        // At most four base-2 positions per admitted decimal digit, so
        // all admitted digit limits (even on 64-bit) fit the i64 counter.
        Ok(count)
    }
}

fn domain(span: Span, message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::NumericDomain, span, message)
}

/// Use the largest word-sized power of p to inspect several digits per
/// decimal-limb pass. For example, division by 2^63 extracts 63 bits at once.
pub(super) fn radix_chunk(
    prime: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<(u64, u32), Diagnostic> {
    let mut radix = prime;
    let mut width = 1;
    loop {
        budget.charge(1, span)?;
        let Some(next) = radix.checked_mul(prime) else {
            return Ok((radix, width));
        };
        radix = next;
        width += 1;
    }
}

enum RadixDigits {
    Word(u128),
    Limbs(Vec<u32>),
}

impl RadixDigits {
    fn new(input: &BigInt, budget: &mut Budget, span: Span) -> Result<Self, Diagnostic> {
        let limbs = &input.limbs;
        budget.charge(limbs.len() as u64 + 1, span)?;
        if let Some(value) = input.magnitude_u128() {
            return Ok(Self::Word(value));
        }
        let mut copy = buffer(limbs.len(), budget, span)?;
        copy.extend_from_slice(limbs);
        Ok(Self::Limbs(copy))
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::Word(value) => *value == 0,
            Self::Limbs(limbs) => limbs.is_empty(),
        }
    }

    fn take(&mut self, radix: u64, budget: &mut Budget, span: Span) -> Result<u64, Diagnostic> {
        match self {
            Self::Word(value) => {
                budget.charge(1, span)?;
                let radix = u128::from(radix);
                let out = (*value % radix) as u64;
                *value /= radix;
                Ok(out)
            }
            Self::Limbs(limbs) => take_limb_chunk(limbs, radix, budget, span),
        }
    }
}

/// Divide a mutable decimal-limb magnitude by a nonzero word, returning
/// the remainder and retaining the same normalized quotient buffer.
pub(super) fn take_limb_chunk(
    limbs: &mut Vec<u32>,
    radix: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<u64, Diagnostic> {
    let radix = u128::from(radix);
    budget.charge(limbs.len() as u64 + 1, span)?;
    let mut carry = 0;
    for limb in limbs.iter_mut().rev() {
        // carry < radix <= u64::MAX, BASE < 2^30. The
        // quotient digit remains strictly below BASE.
        let wide = carry * u128::from(BASE) + u128::from(*limb);
        *limb = (wide / radix) as u32;
        carry = wide % radix;
    }
    normalize(limbs);
    Ok(carry as u64)
}
