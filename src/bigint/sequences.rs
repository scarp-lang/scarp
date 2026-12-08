//! Exact sequences, combinatorics and additional integer operations.
use super::*;

// 64 divides the decimal limb radix, so this first test reads only the
// lowest limb. 4095 = 9 * 5 * 7 * 13 combines four coprime residue tests
// in one high-to-low pass. The bitsets are generated from the definition
// at compile time; a survivor is not necessarily an integer square.
const SQUARES_MOD_64: [u64; 1] = square_residues::<1>(64);
const SQUARES_MOD_4095: [u64; 64] = square_residues::<64>(4095);

const fn square_residues<const WORDS: usize>(modulus: usize) -> [u64; WORDS] {
    let mut bits = [0; WORDS];
    let mut n = 0;
    while n < modulus {
        let square = n * n % modulus;
        bits[square / 64] |= 1_u64 << (square % 64);
        n += 1;
    }
    bits
}

fn is_square_residue(bits: &[u64], residue: usize) -> bool {
    bits[residue / 64] & (1_u64 << (residue % 64)) != 0
}

impl BigInt {
    pub(crate) fn fibonacci(n: i64, budget: &mut Budget, span: Span) -> Result<Self, Diagnostic> {
        if n < 0 {
            return Err(domain(
                span,
                "bigint_fibonacci requires a nonnegative index",
            ));
        }
        if n == 0 {
            return Self::from_integer(0, budget, span);
        }
        if n == 1 {
            return Self::from_integer(1, budget, span);
        }
        // F(n) >= 2^floor((n-2)/2), and log10(2) > 0.3.
        let lower = ((n as u64 - 2) / 2).saturating_mul(3) / 10 + 1;
        budget.check_bigint_digits(usize::try_from(lower).unwrap_or(usize::MAX), span)?;
        let (a, b) = fib_pair(n as u64 / 2, budget, span)?;
        if n % 2 == 0 {
            let twice = add(&b, &b, budget, span)?;
            multiply(&a, &add(&twice, &a.negated(), budget, span)?, budget, span)
        } else {
            let aa = multiply(&a, &a, budget, span)?;
            let bb = multiply(&b, &b, budget, span)?;
            add(&aa, &bb, budget, span)
        }
    }

    pub(crate) fn binomial(
        n: i64,
        k: i64,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        validate_selection(n, k, span)?;
        let k = k.min(n - k) as u64;
        // C(n,k) >= C(2k,k) >= 2^k after symmetry. A conservative
        // decimal bound cheaply rejects unrepresentably large selections.
        let lower_digits = k * 3 / 10 + 1;
        budget.check_bigint_digits(usize::try_from(lower_digits).unwrap_or(usize::MAX), span)?;
        if (1024..=8192).contains(&n) && k >= n as u64 / 4 {
            let n = n as usize;
            let bitmap_words = n / u32::BITS as usize + 1;
            // C(n,k) <= 2^n and log10(2) < 30103 / 100000.
            let result_limbs = (n * 30_103 / 100_000 + 1).div_ceil(9);
            let bytes = (bitmap_words + result_limbs) * std::mem::size_of::<u32>();
            if budget.check_bigint_allocation(bytes, span).is_ok() {
                return binomial_prime_factors(
                    n,
                    k as usize,
                    bitmap_words,
                    result_limbs,
                    budget,
                    span,
                );
            }
        }
        let mut result = buffer(1, budget, span)?;
        result.push(1);
        let base = n as u64 - k;
        for i in 1..=k {
            budget.charge(1, span)?;
            let numerator = base + i;
            let common = bounded_word_gcd(numerator, i, budget, span)?;
            let divisor = i / common;
            // C(base+i,i) is integral. After reducing numerator and
            // denominator to coprime words, divisor divides the old
            // C(base+i-1,i-1) exactly, before any multiplication.
            if divisor != 1 {
                divide_selection_limb_buffer(&mut result, divisor, budget, span)?;
            }
            multiply_selection_limb_buffer(&mut result, numerator / common, budget, span)?;
            budget.check_bigint_digits(digits(&result), span)?;
        }
        finish(result, false, budget, span)
    }

    /// Exact combinations with an arbitrarily wide nonnegative upper argument.
    pub(crate) fn binomial_big(
        &self,
        k: i64,
        budget: &mut Budget,
        span: Span,
        [n_span, k_span]: [Span; 2],
    ) -> Result<Self, Diagnostic> {
        if self.is_negative() {
            return Err(domain(
                n_span,
                "bigint_binomial_big requires a nonnegative upper argument",
            ));
        }
        let mut k = u64::try_from(k)
            .map_err(|_| domain(k_span, "bigint_binomial_big requires 0 <= k <= n"))?;
        let upper_digits = self.decimal_digits();
        budget.check_bigint_digits(upper_digits, n_span)?;
        budget.charge(self.limbs.len() as u64 + 1, n_span)?;
        if let Some(n) = self.magnitude_u64() {
            if k > n {
                return Err(domain(k_span, "bigint_binomial_big requires 0 <= k <= n"));
            }
            if let Ok(n) = i64::try_from(n) {
                return Self::binomial(n, k as i64, budget, span);
            }
            k = k.min(n - k);
        }
        // If n does not fit in u64, 2k <= 2*i64::MAX < n, so k is
        // already the smaller wing. Avoid constructing its wide complement.
        match k {
            0 => return Self::from_integer(1, budget, span),
            1 => return Ok(self.clone()),
            _ => {}
        }

        // C(n,k) >= (n/k)^k: every factor (n-k+i)/i is at least n/k.
        // Since n >= 2k, use 2^k as a second bound (log10(2) > 0.3).
        let gap = upper_digits.saturating_sub(k.ilog10() as usize + 2);
        let lower = k
            .saturating_mul(gap as u64)
            .max((k / 10) * 3 + (k % 10) * 3 / 10)
            .saturating_add(1);
        budget.check_bigint_digits(usize::try_from(lower).unwrap_or(usize::MAX), span)?;

        let mut rising = buffer(self.limbs.len(), budget, span)?;
        let mut scratch = Vec::new();
        budget.charge(self.limbs.len() as u64, span)?;
        rising.extend_from_slice(&self.limbs);
        decrement_to_rising_start(&mut rising, k - 1, budget, span)?;
        let mut choose = buffer(1, budget, span)?;
        choose.push(1);
        for i in 1..=k {
            let residue = selection_word_remainder(&rising, i, budget, span)?;
            let common = bounded_word_gcd(i, residue, budget, span)?;
            let divisor = i / common;
            // As in the scalar form, choose*factor is integral. Divide
            // both coprime-reduced operands first, never forming a product
            // larger than the coefficient (which cannot exceed the answer).
            if divisor != 1 {
                divide_selection_limb_buffer(&mut choose, divisor, budget, span)?;
            }
            let factor = if common == 1 {
                rising.as_slice()
            } else {
                if scratch.capacity() == 0 {
                    scratch = buffer(self.limbs.len(), budget, span)?;
                }
                budget.charge(rising.len() as u64, span)?;
                scratch.clear();
                scratch.extend_from_slice(&rising);
                divide_selection_limb_buffer(&mut scratch, common, budget, span)?;
                scratch.as_slice()
            };
            budget.check_bigint_digits(digits(&choose) + digits(factor) - 1, span)?;
            choose = multiply_limbs(&choose, factor, budget, span)?;
            budget.check_bigint_digits(digits(&choose), span)?;
            if i != k {
                advance_rising_factor(&mut rising, budget, span)?;
            }
        }
        finish(choose, false, budget, span)
    }

    pub(crate) fn permutation(
        n: i64,
        k: i64,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        validate_selection(n, k, span)?;
        if k == 0 {
            return Self::from_integer(1, budget, span);
        }
        super::utilities::product_range(n - k + 1, n, budget, span)
    }

    /// Ordered selections from an arbitrary nonnegative upper argument.
    pub(crate) fn permutation_big(
        &self,
        k: i64,
        budget: &mut Budget,
        span: Span,
        [n_span, k_span]: [Span; 2],
    ) -> Result<Self, Diagnostic> {
        if self.is_negative() {
            return Err(domain(
                n_span,
                "bigint_permutation_big requires a nonnegative upper argument",
            ));
        }
        let bounds_error = || domain(k_span, "bigint_permutation_big requires 0 <= k <= n");
        let k = u64::try_from(k).map_err(|_| bounds_error())?;
        budget.check_bigint_digits(self.decimal_digits(), n_span)?;
        budget.charge(self.limbs.len().min(3) as u64 + 1, n_span)?;
        let upper_word = if self.limbs.len() <= 3 {
            self.magnitude_u64()
        } else {
            None
        };
        if upper_word.is_some_and(|n| k > n) {
            return Err(bounds_error());
        }
        match k {
            0 => return Self::from_integer(1, budget, span),
            1 => return Ok(self.clone()),
            _ => {}
        }
        if let Some(n) = upper_word.and_then(|n| i64::try_from(n).ok()) {
            return Self::permutation(n, k as i64, budget, span);
        }

        // The arbitrary-width lane has n > i64::MAX >= k, so every
        // factor is >= 2. Reject provably oversized work before recursing.
        let two_power_lower = (k / 10) * 3 + (k % 10) * 3 / 10 + 1;
        budget.check_bigint_digits(usize::try_from(two_power_lower).unwrap_or(usize::MAX), span)?;
        let mut rising = buffer(self.limbs.len(), budget, span)?;
        budget.charge(self.limbs.len() as u64, span)?;
        rising.extend_from_slice(&self.limbs);
        decrement_to_rising_start(&mut rising, k - 1, budget, span)?;
        let decimal_lower = k
            .saturating_mul((digits(&rising) - 1) as u64)
            .saturating_add(1);
        budget.check_bigint_digits(usize::try_from(decimal_lower).unwrap_or(usize::MAX), span)?;

        finish(
            product_rising(&mut rising, k, false, budget, span)?,
            false,
            budget,
            span,
        )
    }

    pub(crate) fn next_prime(&self, budget: &mut Budget, span: Span) -> Result<Self, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if self.is_negative() || self.is_zero() || self.limbs.as_slice() == [1] {
            return Self::from_integer(2, budget, span);
        }
        let mut start = self.clone();
        if self.limbs.len() <= 3 {
            budget.charge(self.limbs.len() as u64, span)?;
            let mut word = self.magnitude_u128().expect("three limbs fit in u128");
            if let Ok(narrow) = u64::try_from(word) {
                if let Some(prime) = next_prime_word(narrow, budget, span)? {
                    return Self::from_word_magnitude(prime, false, budget, span);
                }
                // All remaining u64 candidates have been ruled out.
                word = u128::from(u64::MAX);
            }
            let wide_limit = super::utilities::FIRST_THIRTEEN_BASE_PSEUDOPRIME;
            if word < wide_limit {
                if let Some(prime) = next_prime_wide_word(word, budget, span)? {
                    return prime_search_word_to_bigint(prime, budget, span);
                }
                // All candidates below the proven limit were ruled out,
                // including wheel omissions. The limit itself is composite.
                start = prime_search_word_to_bigint(wide_limit, budget, span)?;
            }
        }
        let one = Self::from_integer(1, budget, span)?;
        let two = Self::from_integer(2, budget, span)?;
        let mut candidate = add(&start, &one, budget, span)?;
        if candidate.is_even() {
            candidate = add(&candidate, &one, budget, span)?;
        }
        loop {
            budget.charge(1, span)?;
            if candidate.is_prime(budget, span)? {
                return Ok(candidate);
            }
            candidate = add(&candidate, &two, budget, span)?;
        }
    }

    pub(crate) fn is_perfect_square(
        &self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<bool, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if self.is_negative() {
            return Ok(false);
        }
        let Some(&lowest) = self.limbs.first() else {
            return Ok(true);
        };
        if !is_square_residue(&SQUARES_MOD_64, (lowest % 64) as usize) {
            return Ok(false);
        }

        // Prepay for every limb before scanning. The accumulator is below
        // 4095 and each limb below BASE, so the recurrence fits in u64.
        budget.charge(self.limbs.len() as u64, span)?;
        let residue = self.limbs.iter().rev().fold(0_u64, |residue, &limb| {
            (residue * BASE + u64::from(limb)) % 4095
        });
        if !is_square_residue(&SQUARES_MOD_4095, residue as usize) {
            return Ok(false);
        }

        if let Some(magnitude) = self.bounded_binary_magnitude(budget, span)? {
            let root = u128::from(super::number_theory::square_root_word(
                magnitude, budget, span,
            )?);
            // The floor root of any u128 is at most u64::MAX. Neither the
            // predicate's root nor its check square needs a BigInt payload.
            budget.charge(1, span)?;
            return Ok(root * root == magnitude);
        }
        let root = self.integer_sqrt(budget, span)?;
        let square = multiply(&root, &root, budget, span)?;
        budget.charge(self.limbs.len() as u64 + 1, span)?;
        Ok(&square == self)
    }

    pub(crate) fn is_power_of_two(
        &self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<bool, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if self.is_negative() || self.is_zero() || !self.is_even() {
            return Ok(!self.is_negative() && self.limbs.as_slice() == [1]);
        }
        if let Some(magnitude) = self.bounded_binary_magnitude(budget, span)? {
            return Ok(magnitude.is_power_of_two());
        }
        // Modulo 2^31 - 1, every 2^k reduces to 2^(k % 31), so
        // a different residue proves this is not a power of two.
        // A surviving residue is necessary, not sufficient.
        const MODULUS: u64 = (1_u64 << 31) - 1;
        budget.charge(self.limbs.len() as u64, span)?;
        let residue = self.limbs.iter().rev().fold(0_u64, |value, &limb| {
            (value * BASE + u64::from(limb)) % MODULUS
        });
        if !residue.is_power_of_two() {
            return Ok(false);
        }
        let words = self.magnitude_words(budget, span)?;
        budget.charge(words.len() as u64, span)?;
        let mut seen = false;
        for word in words {
            if word != 0 {
                if seen || !word.is_power_of_two() {
                    return Ok(false);
                }
                seen = true;
            }
        }
        Ok(seen)
    }

    /// Reverse the decimal magnitude without allocating a text value.
    pub(crate) fn reverse_digits(
        &self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        let digits = self.decimal_digits();
        budget.check_bigint_digits(digits, span)?;
        budget.charge(self.limbs.len().max(1) as u64, span)?;
        let Some(first) = self.limbs.iter().position(|&limb| limb != 0) else {
            return Ok(self.clone());
        };
        // Trailing base-10^9 zero groups would become leading zeroes in
        // the reversal. Omit them before charging the output allocation.
        let active = &self.limbs[first..];
        let active_digits = (digits - first * 9) as u64;
        budget.charge(
            active_digits.saturating_add((active.len() as u64).saturating_mul(3)),
            span,
        )?;
        let mut limbs = buffer(active.len(), budget, span)?;
        let (leading, rest) = active.split_last().expect("nonzero magnitude");
        let width = (digits - 1) % 9 + 1;
        let scale = 10_u64.pow(width as u32);
        let mut carry = u64::from(reverse_decimal_block(*leading, width));
        for &limb in rest.iter().rev() {
            // The reversed partial leading group is the least-significant
            // part of the output. Each following full block is offset by
            // that width, so one carry assembles adjacent reversed blocks.
            let column = u64::from(reverse_decimal_block(limb, 9)) * scale + carry;
            limbs.push((column % BASE) as u32);
            carry = column / BASE;
        }
        if carry != 0 {
            limbs.push(carry as u32);
        }
        finish(limbs, self.is_negative(), budget, span)
    }

    pub(crate) fn is_palindrome(
        &self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<bool, Diagnostic> {
        let digits = self.decimal_digits();
        budget.check_bigint_digits(digits, span)?;
        budget.charge(1, span)?;
        if self.is_negative() || digits == 1 {
            return Ok(!self.is_negative());
        }
        let mut leading = self.limbs.iter().rev();
        let mut trailing = self.limbs.iter();
        let mut high = *leading.next().expect("nonzero magnitude");
        let mut low = *trailing.next().expect("nonzero magnitude");
        // The high limb is just its significant decimal digits. Every
        // other limb is zero-padded to exactly nine digits in the value.
        let mut place = 10_u32.pow(((digits - 1) % 9) as u32);
        let mut low_digits = 9;
        for _ in 0..digits / 2 {
            budget.charge(1, span)?;
            if high / place != low % 10 {
                return Ok(false);
            }
            high %= place;
            low /= 10;
            low_digits -= 1;
            if place == 1 {
                high = *leading
                    .next()
                    .expect("more high digits before the midpoint");
                place = (BASE / 10) as u32;
            } else {
                place /= 10;
            }
            if low_digits == 0 {
                low = *trailing
                    .next()
                    .expect("more low digits before the midpoint");
                low_digits = 9;
            }
        }
        Ok(true)
    }

    /// Extended Euclidean algorithm. Return the least nonnegative inverse.
    pub(crate) fn mod_inverse(
        &self,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.check_bigint_digits(modulus.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if modulus.is_negative() || modulus.is_zero() || modulus.limbs.as_slice() == [1] {
            return Err(domain(
                span,
                "bigint_mod_inverse requires a modulus greater than one",
            ));
        }
        if modulus.limbs.len() <= 3 {
            budget.charge(modulus.limbs.len() as u64, span)?;
            if let Some(word) = modulus.magnitude_u64() {
                return self.mod_inverse_word(word, budget, span);
            }
        }
        let mut old_r = modulus.clone();
        let mut r = remainder(self, modulus, budget, span)?;
        if r.is_negative() {
            r = add(&r, modulus, budget, span)?;
        }
        if r.is_zero() {
            return Err(domain(span, "bigint_mod_inverse requires coprime operands"));
        }
        if r.limbs.as_slice() == [1] {
            // The reduced operand is already its own inverse.
            return Ok(r);
        }
        let mut old_t = Self::from_integer(0, budget, span)?;
        let mut t = Self::from_integer(1, budget, span)?;
        loop {
            budget.charge(1, span)?;
            let (q, next_r) = divmod(&old_r, &r, budget, span)?;
            if next_r.is_zero() {
                // We never process a row whose remainder is one; a zero
                // successor therefore proves the operands are not coprime.
                return Err(domain(span, "bigint_mod_inverse requires coprime operands"));
            }
            let product = multiply(&q, &t, budget, span)?;
            let next_t = add(&old_t, &product.negated(), budget, span)?;
            if next_r.limbs.as_slice() == [1] {
                // Before the zero row, absolute Euclid coefficients are
                // strictly below m (the zero row has magnitude m when
                // gcd = 1). The current coefficient is already reduced in
                // magnitude, so only a negative one needs canonicalizing.
                return if next_t.is_negative() {
                    add(&next_t, modulus, budget, span)
                } else {
                    Ok(next_t)
                };
            }
            (old_r, r) = (r, next_r);
            (old_t, t) = (t, next_t);
        }
    }

    /// Run Euclid on fixed-width remainders with coefficients modulo m,
    /// avoiding large intermediate coefficients even near the u64 limit.
    fn mod_inverse_word(
        &self,
        modulus: u64,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        let m = u128::from(modulus);
        budget.charge(self.limbs.len() as u64, span)?;
        let residue = self.limbs.iter().rev().fold(0_u128, |residue, &limb| {
            (residue * u128::from(BASE) + u128::from(limb)) % m
        });
        let canonical = if self.is_negative() && residue != 0 {
            m - residue
        } else {
            residue
        };
        let inverse = inverse_word(canonical as u64, modulus, budget, span)?;
        Self::from_word_magnitude(inverse, false, budget, span)
    }
}

/// Reuse the bounded word Euclid core without materializing an intermediate.
pub(super) fn inverse_word(
    residue: u64,
    modulus: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<u64, Diagnostic> {
    let m = u128::from(modulus);
    let (mut old_r, mut r) = (m, u128::from(residue));
    let (mut old_t, mut t) = (0, 1);
    while r != 0 {
        budget.charge(1, span)?;
        // old_r <= m and t < m fit a double-width product.
        let correction = (old_r / r) * t % m;
        (old_r, r) = (r, old_r % r);
        (old_t, t) = (t, (old_t + m - correction) % m);
    }
    if old_r != 1 {
        return Err(domain(span, "bigint_mod_inverse requires coprime operands"));
    }
    Ok(old_t as u64)
}

/// Exhaust exactly the remaining native-width candidates. The digit
/// quota also applies to candidates, as in the arbitrary-width search.
fn next_prime_word(n: u64, budget: &mut Budget, span: Span) -> Result<Option<u64>, Diagnostic> {
    let Some(next) = n.checked_add(1) else {
        return Ok(None);
    };
    let mut word = next | 1; // first odd number strictly larger than n
    loop {
        budget.charge(1, span)?;
        budget.check_bigint_digits(word.ilog10() as usize + 1, span)?;
        // Every prime above seven avoids these small factors. Keep the
        // original deterministic test as the only source of a true result.
        if (word <= 7 || (word % 3 != 0 && word % 5 != 0 && word % 7 != 0))
            && super::utilities::prime_u64(word, budget, span)?
        {
            return Ok(Some(word));
        }
        let Some(next) = word.checked_add(2) else {
            return Ok(None);
        };
        word = next;
    }
}

// All primes in this lane exceed 5 and are therefore in a residue class
// coprime to 30.
const MOD_30_PRIME_RESIDUES: [u128; 8] = [1, 7, 11, 13, 17, 19, 23, 29];

fn next_prime_wide_word(
    n: u128,
    budget: &mut Budget,
    span: Span,
) -> Result<Option<u128>, Diagnostic> {
    use super::utilities::{
        prime_below_first_thirteen_base_pseudoprime, FIRST_THIRTEEN_BASE_PSEUDOPRIME,
    };
    debug_assert!(n >= u128::from(u64::MAX) && n < FIRST_THIRTEEN_BASE_PSEUDOPRIME);
    let mut block = n - n % 30;
    let mut residues =
        &MOD_30_PRIME_RESIDUES[MOD_30_PRIME_RESIDUES.partition_point(|&r| r <= n - block)..];
    loop {
        for &residue in residues {
            let candidate = block + residue;
            if candidate >= FIRST_THIRTEEN_BASE_PSEUDOPRIME {
                return Ok(None);
            }
            budget.charge(1, span)?;
            budget.check_bigint_digits(candidate.ilog10() as usize + 1, span)?;
            if prime_below_first_thirteen_base_pseudoprime(candidate, budget, span)? {
                return Ok(Some(candidate));
            }
        }
        block += 30;
        residues = &MOD_30_PRIME_RESIDUES;
    }
}

fn prime_search_word_to_bigint(
    mut n: u128,
    budget: &mut Budget,
    span: Span,
) -> Result<BigInt, Diagnostic> {
    let digits = n.ilog10() as usize + 1;
    budget.check_bigint_digits(digits, span)?;
    let count = digits.div_ceil(9);
    budget.charge(count as u64, span)?;
    let mut limbs = buffer(count, budget, span)?;
    while n != 0 {
        limbs.push((n % u128::from(BASE)) as u32);
        n /= u128::from(BASE);
    }
    finish(limbs, false, budget, span)
}

fn reverse_decimal_block(mut limb: u32, width: usize) -> u32 {
    let mut reversed = 0;
    for _ in 0..width {
        reversed = reversed * 10 + limb % 10;
        limb /= 10;
    }
    reversed
}

fn domain(span: Span, message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::NumericDomain, span, message)
}

fn validate_selection(n: i64, k: i64, span: Span) -> Result<(), Diagnostic> {
    if n < 0 || k < 0 || k > n {
        return Err(domain(span, "combinatorics requires 0 <= k <= n"));
    }
    Ok(())
}

/// Construct C(n,k) from prime powers. Unlike multiply-then-divide,
/// every partial product divides the final exact result.
fn binomial_prime_factors(
    n: usize,
    k: usize,
    bitmap_words: usize,
    result_limbs: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<BigInt, Diagnostic> {
    let word_bits = u32::BITS as usize;
    budget.charge(bitmap_words as u64, span)?;
    let mut composite = buffer(bitmap_words, budget, span)?;
    composite.resize(bitmap_words, 0);
    let mut result = buffer(result_limbs, budget, span)?;
    result.push(1);
    for prime in 2..=n {
        budget.charge(1, span)?;
        if composite[prime / word_bits] & (1 << (prime % word_bits)) != 0 {
            continue;
        }
        if prime <= n / prime {
            let first = prime * prime;
            budget.charge(((n - first) / prime + 1) as u64, span)?;
            for multiple in (first..=n).step_by(prime) {
                composite[multiple / word_bits] |= 1 << (multiple % word_bits);
            }
        }
        let mut power = 1_u64;
        let (mut total, mut left, mut right) = (n, k, n - k);
        while total >= prime {
            budget.charge(1, span)?;
            total /= prime;
            left /= prime;
            right /= prime;
            // For every prime power, floor(n/p^i) minus the floors
            // of the parts is zero or one. Hence power never exceeds n.
            if total > left + right {
                power *= prime as u64;
            }
        }
        if power != 1 {
            multiply_selection_limb_buffer(&mut result, power, budget, span)?;
            budget.check_bigint_digits(digits(&result), span)?;
        }
    }
    finish(result, false, budget, span)
}

/// Subtract a word once to get n-k+1. Carry is the remaining word plus
/// at most one borrow, and n >= k proves that every requested limb exists.
// A balanced product tree keeps intermediate multiplications comparable
// in width and recursion logarithmic in k. Traverse left to right to share
// one ascending factor buffer, never incrementing past the final factor.
fn product_rising(
    rising: &mut Vec<u32>,
    k: u64,
    advance_after: bool,
    budget: &mut Budget,
    span: Span,
) -> Result<Vec<u32>, Diagnostic> {
    debug_assert!(k > 0);
    budget.charge(1, span)?;
    if k == 1 {
        budget.charge(rising.len() as u64, span)?;
        let mut leaf = buffer(rising.len(), budget, span)?;
        leaf.extend_from_slice(rising);
        if advance_after {
            advance_rising_factor(rising, budget, span)?;
        }
        return Ok(leaf);
    }
    let half = k / 2;
    let a = product_rising(rising, half, true, budget, span)?;
    let b = product_rising(rising, k - half, advance_after, budget, span)?;
    budget.check_bigint_digits(digits(&a) + digits(&b) - 1, span)?;
    let product = multiply_limbs(&a, &b, budget, span)?;
    budget.check_bigint_digits(digits(&product), span)?;
    Ok(product)
}

fn decrement_to_rising_start(
    limbs: &mut Vec<u32>,
    mut amount: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    budget.charge(limbs.len() as u64 + 3, span)?;
    let mut index = 0;
    while amount != 0 {
        let part = amount % BASE;
        amount /= BASE;
        let value = u64::from(limbs[index]);
        limbs[index] = if value < part {
            amount += 1;
            (value + BASE - part) as u32
        } else {
            (value - part) as u32
        };
        index += 1;
    }
    normalize(limbs);
    Ok(())
}

fn advance_rising_factor(
    limbs: &mut Vec<u32>,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    for limb in limbs.iter_mut() {
        budget.charge(1, span)?;
        if u64::from(*limb) + 1 < BASE {
            *limb += 1;
            return Ok(());
        }
        *limb = 0;
    }
    // The vector reserved n's complete width before the initial decrement,
    // and no intermediate factor exceeds n.
    debug_assert!(limbs.len() < limbs.capacity());
    budget.charge(1, span)?;
    limbs.push(1);
    Ok(())
}

fn selection_word_remainder(
    limbs: &[u32],
    modulus: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<u64, Diagnostic> {
    if modulus == 1 {
        return Ok(0);
    }
    budget.charge(limbs.len() as u64 * 3, span)?;
    let m = u128::from(modulus);
    let radix = u128::from(BASE);
    let residue = limbs.iter().rev().fold(0_u128, |carry, &limb| {
        (carry * radix + u128::from(limb)) % m
    });
    Ok(residue as u64)
}

fn bounded_word_gcd(
    mut a: u64,
    mut b: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<u64, Diagnostic> {
    while b != 0 {
        budget.charge(1, span)?;
        (a, b) = (b, a % b);
    }
    Ok(a)
}

fn divide_selection_limb_buffer(
    limbs: &mut Vec<u32>,
    divisor: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    // The carry is below a positive i64-sized divisor; widening keeps
    // carry * BASE + limb exact even for the largest scalar operands.
    budget.charge(limbs.len() as u64 * 3, span)?;
    let mut carry = 0_u128;
    let radix = u128::from(BASE);
    let divisor = u128::from(divisor);
    for limb in limbs.iter_mut().rev() {
        let column = carry * radix + u128::from(*limb);
        *limb = (column / divisor) as u32;
        carry = column % divisor;
    }
    debug_assert_eq!(carry, 0, "a reduced binomial divisor is exact");
    normalize(limbs);
    Ok(())
}

fn multiply_selection_limb_buffer(
    limbs: &mut Vec<u32>,
    factor: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    if factor == 1 {
        return Ok(());
    }
    // Reserve work for the whole scan and up to three new base-10^9
    // columns from the i64-sized carry.
    budget.charge(limbs.len() as u64 * 3 + 3, span)?;
    let radix = u128::from(BASE);
    let factor = u128::from(factor);
    let mut carry = 0_u128;
    for limb in limbs.iter_mut() {
        let column = u128::from(*limb) * factor + carry;
        *limb = (column % radix) as u32;
        carry = column / radix;
    }
    if carry != 0 {
        let extra = if carry < radix {
            1
        } else if carry < radix * radix {
            2
        } else {
            3
        };
        let needed = limbs
            .len()
            .checked_add(extra)
            .ok_or_else(|| allocation(span))?;
        if needed > limbs.capacity() {
            // Count the complete replacement allocation up front. Try the
            // exact requirement if geometric growth would exceed the limit.
            let grown = limbs.capacity().saturating_mul(2).max(needed);
            let width = std::mem::size_of::<u32>();
            let bytes = |count: usize| count.checked_mul(width).ok_or_else(|| allocation(span));
            let capacity = if budget.check_bigint_allocation(bytes(grown)?, span).is_ok() {
                grown
            } else {
                needed
            };
            budget.charge_bigint_allocation(bytes(capacity)?, span)?;
            limbs
                .try_reserve_exact(capacity - limbs.len())
                .map_err(|_| allocation(span))?;
        }
    }
    while carry != 0 {
        limbs.push((carry % radix) as u32);
        carry /= radix;
    }
    Ok(())
}

// Size-decreasing recursion: at most 63 frames for an i64 index.
fn fib_pair(n: u64, budget: &mut Budget, span: Span) -> Result<(BigInt, BigInt), Diagnostic> {
    budget.charge(1, span)?;
    if n == 0 {
        return Ok((
            BigInt::from_integer(0, budget, span)?,
            BigInt::from_integer(1, budget, span)?,
        ));
    }
    let (a, b) = fib_pair(n / 2, budget, span)?;
    let twice = add(&b, &b, budget, span)?;
    let c = multiply(&a, &add(&twice, &a.negated(), budget, span)?, budget, span)?;
    let aa = multiply(&a, &a, budget, span)?;
    let bb = multiply(&b, &b, budget, span)?;
    let d = add(&aa, &bb, budget, span)?;
    if n % 2 == 0 {
        Ok((c, d))
    } else {
        let e = add(&c, &d, budget, span)?;
        Ok((d, e))
    }
}
