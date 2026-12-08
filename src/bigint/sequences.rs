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
        selection_digit_bound(k, budget, span)?;
        let mut result = buffer(1, budget, span)?;
        result.push(1);
        multiply_by_binomial(&mut result, n as u64, k, budget, span)?;
        finish(result, false, budget, span)
    }

    /// Count words with prescribed nonnegative multiplicities.
    pub(crate) fn multinomial(
        groups: &[i64],
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        // Validate the whole input before forming any potentially large
        // exact count. Charge for both linear passes, including empty groups.
        budget.charge((groups.len() as u64) * 2, span)?;
        let mut total = 0_i64;
        let mut largest = (0_i64, None);
        for (index, &count) in groups.iter().enumerate() {
            if count < 0 {
                return Err(domain(
                    span,
                    "bigint_multinomial requires nonnegative counts",
                ));
            }
            total = total.checked_add(count).ok_or_else(|| {
                domain(
                    span,
                    "bigint_multinomial total must fit a nonnegative integer",
                )
            })?;
            if count > largest.0 {
                largest = (count, Some(index));
            }
        }
        if largest.0 == total {
            return Self::from_integer(1, budget, span);
        }
        // Put the largest group first: thereafter the growing prefix
        // dominates each inserted group so the sum of the symmetric
        // binomial loop lengths is exactly total - largest.
        selection_digit_bound((total - largest.0) as u64, budget, span)?;
        let mut prefix = largest.0 as u64;
        let mut result = buffer(1, budget, span)?;
        result.push(1);
        for (index, &count) in groups.iter().enumerate() {
            if count == 0 || largest.1 == Some(index) {
                continue;
            }
            let k = count as u64;
            prefix += k; // bounded by the validated total.
            multiply_by_binomial(&mut result, prefix, k, budget, span)?;
        }
        finish(result, false, budget, span)
    }

    /// The nth Catalan number, without forming C(2n,n) or a factorial.
    pub(crate) fn catalan(n: i64, budget: &mut Budget, span: Span) -> Result<Self, Diagnostic> {
        let n = u64::try_from(n)
            .map_err(|_| domain(span, "bigint_catalan requires a nonnegative index"))?;
        if n < 2 {
            return Self::from_integer(1, budget, span);
        }

        // C(4)=14, and C(i)/C(i-1) >= 3 for i >= 5. Since 3^20 > 10^9,
        // floor(9*(n-4)/20)+2 is a conservative digit bound for n >= 4.
        // Evaluate the bound at full word width before forming 4*i-2.
        let lower = if n >= 4 {
            u128::from(n - 4) * 9 / 20 + 2
        } else {
            1
        };
        let lower = usize::try_from(lower).unwrap_or(usize::MAX);
        budget.check_bigint_digits(lower, span)?;
        let minimum_payload = lower
            .div_ceil(9)
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| allocation(span))?;
        budget.check_bigint_allocation(minimum_payload, span)?;

        // Passing the digit ceiling above implies n < 2^32 on every
        // supported host. Neither denominator nor numerator can overflow.
        let mut result = buffer(1, budget, span)?;
        result.push(1);
        for i in 2..=n {
            budget.charge(4, span)?;
            let denominator = i + 1;
            let numerator = 4 * i - 2;
            // gcd(4*i-2,i+1) = gcd(6,i+1). Cancel these word factors
            // first. Integrality then forces the residual denominator
            // to divide the old Catalan number, not the larger product.
            let common = (if denominator % 2 == 0 { 2 } else { 1 })
                * if denominator % 3 == 0 { 3 } else { 1 };
            let divisor = denominator / common;
            if divisor != 1 {
                divide_selection_limb_buffer(&mut result, divisor, budget, span)?;
            }
            multiply_selection_limb_buffer(&mut result, numerator / common, budget, span)?;
            budget.check_bigint_digits(digits(&result), span)?;
        }
        finish(result, false, budget, span)
    }

    /// Number of permutations of n distinct items that move every item.
    pub(crate) fn derangements(
        n: i64,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        let n = u64::try_from(n)
            .map_err(|_| domain(span, "derangements require a nonnegative index"))?;
        if n <= 2 {
            return Self::from_integer(i64::from(n != 1), budget, span);
        }

        // D(n) = (n - 1)(D(n - 1) + D(n - 2)), and D(4) = 9.
        // For n >= 4, D(n) >= 9*4^(n-4); since 4^5 > 10^3,
        // floor(3*(n-4)/5)+1 lower-bounds the decimal digit count.
        let lower = u128::from(n.saturating_sub(4)) * 3 / 5 + 1;
        let lower = usize::try_from(lower).unwrap_or(usize::MAX);
        budget.check_bigint_digits(lower, span)?;
        budget.check_bigint_allocation(
            lower
                .div_ceil(9)
                .checked_mul(std::mem::size_of::<u32>())
                .ok_or_else(|| allocation(span))?,
            span,
        )?;
        budget.charge(n - 2, span)?;

        // Equivalent single-row recurrence D(i) = i*D(i-1) + (-1)^i.
        // D(i) increases for i >= 2, so no completed intermediate is
        // bigger than the answer. No factorial or signed BigInt temporary
        // is constructed; the work and reallocations are budgeted.
        let mut limbs = buffer(1, budget, span)?;
        limbs.push(1);
        for i in 3..=n {
            multiply_selection_limb_buffer(&mut limbs, i, budget, span)?;
            if i % 2 == 0 {
                // The low limb of this even product is even because BASE
                // is even, so adding one cannot carry out of it.
                limbs[0] += 1;
            } else {
                // The product is positive. Borrow across any zero limbs,
                // paying for the scan before modifying the magnitude.
                budget.charge(limbs.len() as u64, span)?;
                subtract_one(&mut limbs);
            }
            budget.check_bigint_digits(digits(&limbs), span)?;
        }
        finish(limbs, false, budget, span)
    }

    /// Choose fixed positions, then derange only the remaining positions.
    pub(crate) fn fixed_point_permutations(
        n: i64,
        fixed: i64,
        budget: &mut Budget,
        span: Span,
        [n_span, fixed_span]: [Span; 2],
    ) -> Result<Self, Diagnostic> {
        if n < 0 {
            return Err(domain(
                n_span,
                "fixed-point permutations require nonnegative n",
            ));
        }
        if fixed < 0 || fixed > n {
            return Err(domain(
                fixed_span,
                "fixed-point permutations require 0 <= fixed <= n",
            ));
        }
        let displaced = n - fixed;
        match (fixed, displaced) {
            (0, _) => Self::derangements(n, budget, n_span),
            (_, 0) => Self::from_integer(1, budget, span),
            (_, 1) => Self::from_integer(0, budget, span),
            (_, 2) => Self::binomial(n, 2, budget, span),
            _ => {
                let derangements = Self::derangements(displaced, budget, span)?;
                let choices = Self::binomial(n, fixed, budget, span)?;
                multiply(&derangements, &choices, budget, span)
            }
        }
    }

    /// Count partitions of a labeled set into unordered nonempty lists.
    pub(crate) fn lah(
        n: i64,
        k: i64,
        budget: &mut Budget,
        span: Span,
        [n_span, k_span]: [Span; 2],
    ) -> Result<Self, Diagnostic> {
        if n < 0 {
            return Err(domain(n_span, "Lah numbers require nonnegative n"));
        }
        if k < 0 || k > n {
            return Err(domain(k_span, "Lah numbers require 0 <= k <= n"));
        }
        if n == k {
            return Self::from_integer(1, budget, span);
        }
        if k == 0 {
            return Self::from_integer(0, budget, span);
        }
        let (n, k) = (n as u64, k as u64);
        // Permute all elements, cut into k lists, then divide by the
        // k! orders of those lists. Cancel k! before touching the limbs.
        // Each of the n-k remaining factors is >=2, so this shared
        // lower bound applies even when the binomial factor equals one.
        budget.charge(n - k, span)?;
        selection_digit_bound(n - k, budget, span)?;
        let mut limbs = buffer(1, budget, span)?;
        limbs.push(1);
        multiply_by_binomial(&mut limbs, n - 1, (k - 1).min(n - k), budget, span)?;
        for factor in k + 1..=n {
            multiply_selection_limb_buffer(&mut limbs, factor, budget, span)?;
            budget.check_bigint_digits(digits(&limbs), span)?;
        }
        finish(limbs, false, budget, span)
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
        range_product(n - k + 1, n, budget, span)
    }

    pub(crate) fn next_prime(&self, budget: &mut Budget, span: Span) -> Result<Self, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if self.is_negative() || self.is_zero() || self.limbs.as_slice() == [1] {
            return Self::from_integer(2, budget, span);
        }
        let one = Self::from_integer(1, budget, span)?;
        let two = Self::from_integer(2, budget, span)?;
        let mut candidate = add(self, &one, budget, span)?;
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
        budget.charge((digits as u64).saturating_mul(3), span)?;
        if self.is_zero() {
            return Ok(self.clone());
        }
        let mut limbs = buffer(digits.div_ceil(9), budget, span)?;
        limbs.resize(digits.div_ceil(9), 0);
        let mut position = digits;
        for &limb in self.limbs.iter() {
            let mut value = limb;
            for _ in 0..9.min(position) {
                position -= 1;
                limbs[position / 9] += (value % 10) * 10_u32.pow((position % 9) as u32);
                value /= 10;
            }
        }
        finish(limbs, self.is_negative(), budget, span)
    }

    pub(crate) fn is_palindrome(
        &self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<bool, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if self.is_negative() {
            return Ok(false);
        }
        let reversed = self.reverse_digits(budget, span)?;
        budget.charge(self.limbs.len() as u64 + 1, span)?;
        Ok(&reversed == self)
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
        let zero = Self::from_integer(0, budget, span)?;
        let one = Self::from_integer(1, budget, span)?;
        let mut old_r = modulus.clone();
        let mut r = remainder(self, modulus, budget, span)?;
        if r.is_negative() {
            r = add(&r, modulus, budget, span)?;
        }
        let mut old_t = zero;
        let mut t = one.clone();
        while !r.is_zero() {
            budget.charge(1, span)?;
            let (q, next_r) = divmod(&old_r, &r, budget, span)?;
            let product = multiply(&q, &t, budget, span)?;
            let next_t = add(&old_t, &product.negated(), budget, span)?;
            old_r = r;
            r = next_r;
            old_t = t;
            t = next_t;
        }
        if old_r != one {
            return Err(domain(span, "bigint_mod_inverse requires coprime operands"));
        }
        let inverse = remainder(&old_t, modulus, budget, span)?;
        if inverse.is_negative() {
            add(&inverse, modulus, budget, span)
        } else {
            Ok(inverse)
        }
    }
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

fn selection_digit_bound(k: u64, budget: &mut Budget, span: Span) -> Result<(), Diagnostic> {
    // C(n,k) >= C(2k,k) >= 2^k after symmetry. For a product,
    // the factors' exponents add before applying the decimal bound.
    let lower_digits = u128::from(k) * 3 / 10 + 1;
    budget.check_bigint_digits(usize::try_from(lower_digits).unwrap_or(usize::MAX), span)
}

/// Multiply an exact existing product by C(n,k), with k <= n-k.
fn multiply_by_binomial(
    result: &mut Vec<u32>,
    n: u64,
    k: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    let base = n - k;
    for i in 1..=k {
        budget.charge(1, span)?;
        let numerator = base + i;
        let common = bounded_word_gcd(numerator, i, budget, span)?;
        let divisor = i / common;
        // After canceling coprime words, the divisor divides the
        // previous C(base+i-1,i-1), hence also the running product.
        if divisor != 1 {
            divide_selection_limb_buffer(result, divisor, budget, span)?;
        }
        multiply_selection_limb_buffer(result, numerator / common, budget, span)?;
        budget.check_bigint_digits(digits(result), span)?;
    }
    Ok(())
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

fn subtract_one(limbs: &mut Vec<u32>) {
    for limb in limbs.iter_mut() {
        if *limb == 0 {
            *limb = (BASE - 1) as u32;
        } else {
            *limb -= 1;
            break;
        }
    }
    normalize(limbs);
}

fn range_product(lo: i64, hi: i64, budget: &mut Budget, span: Span) -> Result<BigInt, Diagnostic> {
    budget.charge(1, span)?;
    if lo == hi {
        return BigInt::from_integer(lo, budget, span);
    }
    let mid = lo + (hi - lo) / 2;
    let a = range_product(lo, mid, budget, span)?;
    let b = range_product(mid + 1, hi, budget, span)?;
    multiply(&a, &b, budget, span)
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
