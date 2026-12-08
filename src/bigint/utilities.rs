//! Bounded integer predicates, decimal inspection and number theory utilities.
use super::*;

impl BigInt {
    pub(crate) fn is_even(&self) -> bool {
        self.limbs.first().map_or(true, |x| x % 2 == 0)
    }

    pub(crate) fn digit_sum(&self, budget: &mut Budget, span: Span) -> Result<i64, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(self.decimal_digits() as u64, span)?;
        let mut sum = 0_i64;
        for &limb in self.limbs.iter() {
            let mut digit = limb;
            while digit != 0 {
                sum += i64::from(digit % 10);
                digit /= 10;
            }
        }
        Ok(sum)
    }

    /// Decimal trailing zero count; zero itself has no finite valuation.
    pub(crate) fn trailing_zeros(
        &self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<i64, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        if self.is_zero() {
            return Err(domain(
                span,
                "bigint_trailing_zeros requires a nonzero bigint",
            ));
        }
        let mut count = 0_i64;
        for &limb in self.limbs.iter() {
            budget.charge(9, span)?;
            if limb == 0 {
                count += 9;
                continue;
            }
            let mut value = limb;
            while value % 10 == 0 {
                count += 1;
                value /= 10;
            }
            break;
        }
        Ok(count)
    }

    /// Balanced product tree; each node and every limb operation is charged.
    pub(crate) fn factorial(n: i64, budget: &mut Budget, span: Span) -> Result<Self, Diagnostic> {
        if n < 0 {
            return Err(domain(
                span,
                "bigint_factorial requires a nonnegative integer",
            ));
        }
        if n < 2 {
            return Self::from_integer(1, budget, span);
        }
        // For n >= 20 the upper half of factors are >= 10.
        if n >= 20 {
            budget.check_bigint_digits(usize::try_from(n / 2 + 1).unwrap_or(usize::MAX), span)?;
        }
        product_range(2, n, budget, span)
    }

    /// Floor(log2(|n|)); unlike bit_length, zero is outside the domain.
    pub(crate) fn log2(&self, budget: &mut Budget, span: Span) -> Result<i64, Diagnostic> {
        if self.is_zero() {
            return Err(domain(span, "bigint_log2 requires a nonzero bigint"));
        }
        self.bit_length(budget, span).map(|bits| bits - 1)
    }

    /// Floor of the real nonnegative nth root, using a bounded binary search.
    pub(crate) fn integer_root(
        &self,
        degree: i64,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        if degree <= 0 || self.is_negative() {
            return Err(domain(
                span,
                "bigint_root requires a nonnegative bigint and positive integer degree",
            ));
        }
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if degree == 1 || self.is_zero() {
            return Ok(self.clone());
        }
        if degree == 2 {
            return self.integer_sqrt(budget, span);
        }
        let one = Self::from_integer(1, budget, span)?;
        if self == &one || degree as u64 >= (self.decimal_digits() as u64) * 4 {
            return Ok(one);
        }
        let two = Self::from_integer(2, budget, span)?;
        let mut low = one;
        let mut high = self.clone();
        // A decimal upper bound much smaller than n for higher roots.
        if self.decimal_digits() > 1 {
            let d = (self.decimal_digits() as u64).div_ceil(degree as u64);
            let ten = Self::from_integer(10, budget, span)?;
            high = ten.pow(d as i64, budget, span)?;
        }
        loop {
            let delta = add(&high, &low.negated(), budget, span)?;
            if delta.is_zero() || (delta.limbs.len() == 1 && delta.limbs[0] == 1) {
                return Ok(low);
            }
            let half = quotient(&delta, &two, budget, span)?;
            let mid = add(&low, &half, budget, span)?;
            if power_at_most(&mid, degree as u64, self, budget, span)? {
                low = mid;
            } else {
                high = mid;
            }
        }
    }

    /// Exact primality on all successful returns. The large-number proof
    /// path can exhaust the work quota; it must never return a guess.
    pub(crate) fn is_prime(&self, budget: &mut Budget, span: Span) -> Result<bool, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if self.negative || self.is_zero() {
            return Ok(false);
        }
        if let Some(n) = self.as_u64() {
            return prime_u64(n, budget, span);
        }
        if let Some(n) = self.magnitude_u128() {
            if n < FIRST_THIRTEEN_BASE_PSEUDOPRIME {
                return prime_below_first_thirteen_base_pseudoprime(n, budget, span);
            }
            if n == FIRST_THIRTEEN_BASE_PSEUDOPRIME {
                // The boundary itself is a known composite, not a prime.
                return Ok(false);
            }
        }
        if !self.is_probable_prime(budget, span)? {
            return Ok(false);
        }
        let mut divisor = Self::from_integer(3, budget, span)?;
        let two = Self::from_integer(2, budget, span)?;
        loop {
            budget.charge(1, span)?;
            let (q, r) = divmod(self, &divisor, budget, span)?;
            budget.charge(divisor.limbs.len().max(q.limbs.len()) as u64, span)?;
            if divisor > q {
                return Ok(true);
            }
            if r.is_zero() {
                return Ok(false);
            }
            divisor = add(&divisor, &two, budget, span)?;
        }
    }

    /// Fixed-base strong probable-prime screen. Above u64, a true result
    /// is not a proof, and the bases are not randomized.
    pub(crate) fn is_probable_prime(
        &self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<bool, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if self.negative || self.is_zero() {
            return Ok(false);
        }
        if let Some(n) = self.as_u64() {
            return prime_u64(n, budget, span);
        }
        if self.is_even() {
            return Ok(false);
        }
        if let Some(n) = self.magnitude_u128() {
            if n < WIDE_MODULUS_LIMIT {
                return passes_wide_prime_witnesses(n, &WIDE_PRIME_BASES[..12], budget, span);
            }
        }
        let one = Self::from_integer(1, budget, span)?;
        let two = Self::from_integer(2, budget, span)?;
        let minus_one = add(self, &one.negated(), budget, span)?;
        let mut d = minus_one.clone();
        let mut s = 0_u64;
        while d.is_even() {
            d = quotient(&d, &two, budget, span)?;
            s += 1;
        }
        for base in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
            let a = Self::from_integer(base, budget, span)?;
            let mut x = pow_mod_big_exponent(&a, &d, self, &one, &two, budget, span)?;
            budget.charge(self.limbs.len() as u64 + 1, span)?;
            if x == one || x == minus_one {
                continue;
            }
            let mut passed = false;
            for _ in 1..s {
                x = remainder(&multiply(&x, &x, budget, span)?, self, budget, span)?;
                budget.charge(self.limbs.len() as u64 + 1, span)?;
                if x == minus_one {
                    passed = true;
                    break;
                }
                if x == one {
                    return Ok(false);
                }
            }
            if !passed {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn as_u64(&self) -> Option<u64> {
        if self.negative || self.limbs.len() > 3 {
            return None;
        }
        self.limbs.iter().rev().try_fold(0_u64, |acc, &limb| {
            acc.checked_mul(BASE)?.checked_add(u64::from(limb))
        })
    }
}

fn domain(span: Span, message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::NumericDomain, span, message)
}

/// Balanced product tree shared by factorial and permutation. Small
/// ranges become one native word before materializing any BigInt limbs.
pub(super) fn product_range(
    lo: i64,
    hi: i64,
    budget: &mut Budget,
    span: Span,
) -> Result<BigInt, Diagnostic> {
    debug_assert!(lo > 0 && lo <= hi);
    budget.charge(1, span)?;
    let width = (hi - lo + 1) as u64;
    let factor_bits = u64::BITS - (hi as u64).leading_zeros();
    if width <= u64::from(u64::BITS / factor_bits) {
        // Every factor is strictly below 2^factor_bits, so the
        // product is strictly below 2^64, including the equality case
        // of the exponent bound. Reserve the complete scan first.
        budget.charge(width, span)?;
        let mut product = 1_u64;
        for factor in lo..=hi {
            product *= factor as u64;
        }
        return BigInt::from_word_magnitude(product, false, budget, span);
    }
    let mid = lo + (hi - lo) / 2;
    let left = product_range(lo, mid, budget, span)?;
    let right = product_range(mid + 1, hi, budget, span)?;
    multiply(&left, &right, budget, span)
}

// Return a product only if it fits the mathematical bound. Division is
// used only for ambiguous digit sizes, preventing oversized intermediates.
pub(super) fn bounded_product(
    a: &BigInt,
    b: &BigInt,
    limit: &BigInt,
    budget: &mut Budget,
    span: Span,
) -> Result<Option<BigInt>, Diagnostic> {
    budget.charge(1, span)?;
    if a.is_zero() || b.is_zero() {
        return Ok(Some(BigInt::from_integer(0, budget, span)?));
    }
    let digits = a.decimal_digits() + b.decimal_digits();
    let max_digits = limit.decimal_digits();
    if digits - 1 > max_digits {
        return Ok(None);
    }
    if digits >= max_digits {
        let bound = quotient(limit, b, budget, span)?;
        budget.charge(a.limbs.len().max(bound.limbs.len()) as u64, span)?;
        if a > &bound {
            return Ok(None);
        }
    }
    multiply(a, b, budget, span).map(Some)
}

fn power_at_most(
    base: &BigInt,
    mut exponent: u64,
    limit: &BigInt,
    budget: &mut Budget,
    span: Span,
) -> Result<bool, Diagnostic> {
    let mut result = BigInt::from_integer(1, budget, span)?;
    let mut factor = base.clone();
    while exponent != 0 {
        if exponent & 1 != 0 {
            let Some(next) = bounded_product(&result, &factor, limit, budget, span)? else {
                return Ok(false);
            };
            result = next;
        }
        exponent >>= 1;
        if exponent != 0 {
            let Some(next) = bounded_product(&factor, &factor, limit, budget, span)? else {
                return Ok(false);
            };
            factor = next;
        }
    }
    Ok(true)
}

fn pow_mod_big_exponent(
    base: &BigInt,
    exponent: &BigInt,
    modulus: &BigInt,
    one: &BigInt,
    two: &BigInt,
    budget: &mut Budget,
    span: Span,
) -> Result<BigInt, Diagnostic> {
    let mut result = one.clone();
    let mut factor = remainder(base, modulus, budget, span)?;
    let mut e = exponent.clone();
    while !e.is_zero() {
        if !e.is_even() {
            result = remainder(
                &multiply(&result, &factor, budget, span)?,
                modulus,
                budget,
                span,
            )?;
        }
        e = quotient(&e, two, budget, span)?;
        if !e.is_zero() {
            factor = remainder(
                &multiply(&factor, &factor, budget, span)?,
                modulus,
                budget,
                span,
            )?;
        }
    }
    Ok(result)
}

// Sorenson and Webster, Theorem 1.1 (https://doi.org/10.1090/mcom/3134):
// the smallest strong pseudoprime to the first 13 prime bases. Passing
// those bases proves primality strictly below this value, not above it.
pub(super) const FIRST_THIRTEEN_BASE_PSEUDOPRIME: u128 = 3_317_044_064_679_887_385_961_981;
// Three 32-bit digits cover every residue, while adding two products
// of a <95-bit residue and a 32-bit digit still fits in u128.
const WIDE_MODULUS_LIMIT: u128 = 1_u128 << 95;
const WIDE_PRIME_BASES: [u128; 13] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41];

pub(super) fn prime_below_first_thirteen_base_pseudoprime(
    n: u128,
    budget: &mut Budget,
    span: Span,
) -> Result<bool, Diagnostic> {
    debug_assert!(n < FIRST_THIRTEEN_BASE_PSEUDOPRIME);
    passes_wide_prime_witnesses(n, &WIDE_PRIME_BASES, budget, span)
}

fn passes_wide_prime_witnesses(
    n: u128,
    bases: &[u128],
    budget: &mut Budget,
    span: Span,
) -> Result<bool, Diagnostic> {
    debug_assert!(n > u128::from(u64::MAX) && n < WIDE_MODULUS_LIMIT);
    // All inputs exceed every small divisor tested here.
    budget.charge(bases.len() as u64, span)?;
    if bases.iter().any(|a| n % a == 0) {
        return Ok(false);
    }

    let s = (n - 1).trailing_zeros();
    let d = (n - 1) >> s;
    let bits = u128::BITS - d.leading_zeros();
    // Each witness performs at most two products per exponent bit plus
    // s-1 squarings. Prepay before each witness, so an early rejection
    // need not spend the quota for later witnesses.
    let witness_cost = 16 * u64::from(2 * bits + s);
    'witness: for &base in bases {
        budget.charge(witness_cost, span)?;
        let mut x = pow_mod_wide_prime(base, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod_wide_prime(x, x, n);
            if x == n - 1 {
                continue 'witness;
            }
            if x == 1 {
                return Ok(false);
            }
        }
        return Ok(false);
    }
    Ok(true)
}

fn mul_mod_wide_prime(a: u128, b: u128, modulus: u128) -> u128 {
    debug_assert!(a < modulus && b < modulus && modulus < WIDE_MODULUS_LIMIT);
    if let Some(product) = a.checked_mul(b) {
        return product % modulus;
    }

    // Three base-2^32 digits cover residues below 2^95. After
    // each reduction, residue < modulus, so residue*2^32 plus
    // a*digit is below 2^128 and fits in u128.
    let mask = u128::from(u32::MAX);
    let high = (a * (b >> 64)) % modulus;
    let middle = ((high << 32) + a * ((b >> 32) & mask)) % modulus;
    ((middle << 32) + a * (b & mask)) % modulus
}

fn pow_mod_wide_prime(mut base: u128, mut exponent: u128, modulus: u128) -> u128 {
    let mut result = 1;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = mul_mod_wide_prime(result, base, modulus);
        }
        exponent >>= 1;
        if exponent != 0 {
            base = mul_mod_wide_prime(base, base, modulus);
        }
    }
    result
}

fn mul_mod_u64(a: u64, b: u64, modulus: u64) -> u64 {
    ((u128::from(a) * u128::from(b)) % u128::from(modulus)) as u64
}

fn pow_mod_u64(mut base: u64, mut exponent: u64, modulus: u64) -> u64 {
    let mut result = 1;
    base %= modulus;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = mul_mod_u64(result, base, modulus);
        }
        exponent >>= 1;
        if exponent != 0 {
            base = mul_mod_u64(base, base, modulus);
        }
    }
    result
}

// Deterministic Miller-Rabin for every u64, using the proven seven-base set.
// Prepay a conservative bound for all modular squarings and products.
pub(super) fn prime_u64(n: u64, budget: &mut Budget, span: Span) -> Result<bool, Diagnostic> {
    budget.charge(12, span)?;
    if n < 2 {
        return Ok(false);
    }
    for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n % p == 0 {
            return Ok(n == p);
        }
    }
    let s = (n - 1).trailing_zeros();
    let d = (n - 1) >> s;
    budget.charge(7 * 192, span)?;
    'bases: for a in [2, 325, 9375, 28178, 450775, 9780504, 1795265022] {
        if a % n == 0 {
            continue;
        }
        let mut x = pow_mod_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod_u64(x, x, n);
            if x == n - 1 {
                continue 'bases;
            }
        }
        return Ok(false);
    }
    Ok(true)
}

#[cfg(test)]
mod wide_prime_tests {
    use super::*;

    fn repeated_add_mod(a: u128, mut b: u128, n: u128) -> u128 {
        let mut addend = a;
        let mut result = 0;
        while b != 0 {
            if b & 1 != 0 {
                result += addend;
                if result >= n {
                    result -= n;
                }
            }
            addend *= 2;
            if addend >= n {
                addend -= n;
            }
            b >>= 1;
        }
        result
    }

    #[test]
    fn wide_modular_products_match_independent_addition() {
        let limit = FIRST_THIRTEEN_BASE_PSEUDOPRIME;
        let mut state = 42_u128;
        let mut sample = || {
            state = state
                .wrapping_mul(47_026_247_687_942_121_848_144_207_491_837_523_525)
                .wrapping_add(11);
            state
        };
        let mut wide_products = 0;
        for n in [
            1_u128 << 64 | 13,
            1_u128 << 72 | 3,
            1_u128 << 80 | 13,
            limit - 168,
            limit,
            WIDE_MODULUS_LIMIT - 19,
            WIDE_MODULUS_LIMIT - 1,
        ] {
            for a in [0, 1, u128::from(u64::MAX), n / 2, n - 2, n - 1] {
                for b in [0, 1, 1 << 32, 1 << 64, n / 2, n - 1] {
                    assert_eq!(mul_mod_wide_prime(a, b, n), repeated_add_mod(a, b, n));
                }
            }
            for _ in 0..100 {
                let (a, b) = (sample() % n, sample() % n);
                wide_products += usize::from(a.checked_mul(b).is_none());
                assert_eq!(mul_mod_wide_prime(a, b, n), repeated_add_mod(a, b, n));
            }
        }
        assert!(
            wide_products >= 400,
            "wide path rarely exercised: {wide_products}"
        );
    }
}
