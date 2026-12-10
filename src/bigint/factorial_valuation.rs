//! Exact valuation of n! without multiplying its factors.
use super::{
    binomial_valuation::{radix_chunk, take_limb_chunk},
    utilities::prime_u64,
    *,
};

impl BigInt {
    pub(crate) fn factorial_prime_valuation(
        &self,
        prime: i64,
        budget: &mut Budget,
        span: Span,
        n_span: Span,
        prime_span: Span,
    ) -> Result<Self, Diagnostic> {
        if self.is_negative() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                n_span,
                "factorial valuation requires a nonnegative index",
            ));
        }
        budget.check_bigint_digits(self.decimal_digits(), n_span)?;
        let prime = u64::try_from(prime).unwrap_or_default();
        if !prime_u64(prime, budget, prime_span)? {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                prime_span,
                "factorial valuation requires a prime radix",
            ));
        }

        budget.charge(self.limbs.len() as u64 + 1, span)?;
        if let Some(mut word) = self.magnitude_u128() {
            let valuation = if prime == 2 {
                word - u128::from(word.count_ones())
            } else {
                // Legendre's floor sum is cheap and allocation-free when
                // all quotients fit a word. The sum is no larger than n.
                let prime = u128::from(prime);
                let mut value = 0;
                while word >= prime {
                    budget.charge(1, span)?;
                    word /= prime;
                    value += word;
                }
                value
            };
            return valuation_from_word(valuation, budget, span);
        }

        // Legendre's alternative formula: v_p(n!) = (n - s_p(n))/(p-1).
        // Read s_p(n) in blocks of digits, then reuse the same scratch
        // storage for subtraction, final division and the returned value.
        let (radix, _) = radix_chunk(prime, budget, span)?;
        let mut output = buffer(self.limbs.len(), budget, n_span)?;
        output.extend_from_slice(&self.limbs);
        let mut sum = 0_u128;
        while !output.is_empty() {
            let mut block = take_limb_chunk(&mut output, radix, budget, span)?;
            if prime == 2 {
                budget.charge(1, span)?;
                sum += u128::from(block.count_ones());
            } else {
                while block != 0 {
                    budget.charge(1, span)?;
                    sum += u128::from(block % prime);
                    block /= prime;
                }
            }
        }
        // There are fewer than 4e9 digits even in base 2. Each digit is
        // below 2^63, so the unreduced digit sum fits safely in u128.
        budget.charge(self.limbs.len() as u64, span)?;
        output.extend_from_slice(&self.limbs);
        subtract_digit_sum(&mut output, sum, budget, span)?;
        if prime != 2 {
            let remainder = take_limb_chunk(&mut output, prime - 1, budget, span)?;
            debug_assert_eq!(remainder, 0, "Legendre numerator divides exactly");
        }
        finish(output, false, budget, span)
    }
}

fn valuation_from_word(
    mut value: u128,
    budget: &mut Budget,
    span: Span,
) -> Result<BigInt, Diagnostic> {
    if let Ok(value) = u64::try_from(value) {
        return BigInt::from_word_magnitude(value, false, budget, span);
    }
    let digits = value.ilog10() as usize + 1;
    budget.check_bigint_digits(digits, span)?;
    let count = digits.div_ceil(9);
    budget.charge(count as u64, span)?;
    let mut limbs = buffer(count, budget, span)?;
    let base = u128::from(BASE);
    while value != 0 {
        limbs.push((value % base) as u32);
        value /= base;
    }
    finish(limbs, false, budget, span)
}

fn subtract_digit_sum(
    limbs: &mut Vec<u32>,
    mut remaining: u128,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    budget.charge(limbs.len() as u64, span)?;
    let base = u128::from(BASE);
    for limb in limbs.iter_mut() {
        if remaining == 0 {
            break;
        }
        let low = (remaining % base) as u32;
        remaining /= base;
        if *limb < low {
            *limb += BASE as u32 - low;
            remaining += 1;
        } else {
            *limb -= low;
        }
    }
    debug_assert_eq!(remaining, 0, "any positive integer dominates its digit sum");
    normalize(limbs);
    Ok(())
}
