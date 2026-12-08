//! Bounded modular exponentiation over signed, base-10^9 BigInts.
//! Variable-time algorithm: NOT constant-time and NOT suitable as a
//! side-channel-resistant cryptographic primitive.
use super::*;

pub(super) enum ModularExponent<'a> {
    Small(u128),
    Limbs(&'a [u32]),
}

impl BigInt {
    /// Return (base^count, 1 + base + ... + base^(count-1)) modulo m.
    /// Compose blocks, rather than dividing by base-1 (which might
    /// have no modular inverse). Count may have arbitrarily many limbs.
    pub(crate) fn geometric_mod(
        &self,
        count: &Self,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
        [base_span, count_span, modulus_span]: [Span; 3],
    ) -> Result<(Self, Self), Diagnostic> {
        if count.is_negative() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                count_span,
                "bigint_geometric_mod requires a nonnegative term count",
            ));
        }
        if modulus.is_zero() || modulus.is_negative() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                modulus_span,
                "bigint_geometric_mod requires a positive modulus",
            ));
        }
        for (operand, at) in [
            (self, base_span),
            (count, count_span),
            (modulus, modulus_span),
        ] {
            budget.check_bigint_digits(operand.decimal_digits(), at)?;
        }
        budget.charge(5, span)?;
        if modulus.limbs.as_slice() == [1] {
            let zero = Self::from_integer(0, budget, span)?;
            return Ok((zero.clone(), zero));
        }
        if count.is_zero() {
            return Ok((
                Self::from_integer(1, budget, span)?,
                Self::from_integer(0, budget, span)?,
            ));
        }
        let parity = count.limbs[0] & 1;
        let count_one = count.limbs.as_slice() == [1];
        let exponent = |budget: &mut Budget| -> Result<_, Diagnostic> {
            budget.charge(count.limbs.len().min(5) as u64, count_span)?;
            Ok(count
                .magnitude_as_u128()
                .map_or(ModularExponent::Limbs(&count.limbs), ModularExponent::Small))
        };
        budget.charge(modulus.limbs.len().min(3) as u64, modulus_span)?;
        if let Some(m) = (modulus.limbs.len() <= 3)
            .then(|| modulus.magnitude_u64())
            .flatten()
        {
            let q = word_residue(self, m, budget, base_span)?;
            let pair = match q {
                q if count_one => (q, 1),
                0 => (0, 1),
                1 => (1, word_residue(count, m, budget, count_span)?),
                q if q == m - 1 => {
                    if parity == 0 {
                        (1, 0)
                    } else {
                        (q, 1)
                    }
                }
                q => {
                    let m = u128::from(m);
                    let (power, series) = modular_power(
                        (u128::from(q), 1),
                        exponent(budget)?,
                        budget,
                        span,
                        |&(left_p, left_s), &(right_p, right_s), budget| {
                            budget.charge(9, span)?;
                            let cross = (left_p * right_s) % m;
                            Ok(((left_p * right_p) % m, (left_s + cross) % m))
                        },
                    )?;
                    (power as u64, series as u64)
                }
            };
            let power = Self::from_word_magnitude(pair.0, false, budget, span)?;
            let series = if pair.0 == pair.1 {
                power.clone()
            } else {
                Self::from_word_magnitude(pair.1, false, budget, span)?
            };
            return Ok((power, series));
        }

        let negative_unit = self.is_negative() && self.limbs.as_slice() == [1];
        if negative_unit && parity == 0 {
            return Ok((
                Self::from_integer(1, budget, span)?,
                Self::from_integer(0, budget, span)?,
            ));
        }
        let q = Self::modular_remainder(self, modulus, budget, base_span)?;
        if count_one || q.is_zero() {
            return Ok((q, Self::from_integer(1, budget, span)?));
        }
        if q.limbs.as_slice() == [1] {
            return Ok((
                q,
                Self::modular_remainder(count, modulus, budget, count_span)?,
            ));
        }
        if negative_unit {
            return Ok((q, Self::from_integer(1, budget, span)?));
        }
        // Concatenating lengths l and r gives P(l+r)=P(l)*P(r)
        // and S(l+r)=S(l)+P(l)*S(r). Decimal-limb grouping in
        // modular_power permits arbitrarily wide counts without bit copies.
        modular_power(
            (q, Self::from_integer(1, budget, span)?),
            exponent(budget)?,
            budget,
            span,
            |(left_p, left_s), (right_p, right_s), budget| {
                let power = left_p.multiply_mod(right_p, modulus, budget, span, [span; 3])?;
                let cross = left_p.multiply_mod(right_s, modulus, budget, span, [span; 3])?;
                let series = add_canonical_residues(left_s, &cross, modulus, budget, span)?;
                Ok((power, series))
            },
        )
    }

    /// Merge two congruences and return their canonical residue and period.
    pub(crate) fn merge_congruences(
        a: &Self,
        m: &Self,
        b: &Self,
        n: &Self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<(Self, Self), Diagnostic> {
        if m.is_negative() || m.is_zero() || n.is_negative() || n.is_zero() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                span,
                "bigint_crt requires strictly positive moduli",
            ));
        }
        for value in [a, m, b, n] {
            budget.check_bigint_digits(value.decimal_digits(), span)?;
        }
        budget.charge(m.limbs.len().max(n.limbs.len()) as u64, span)?;
        // Put the larger modulus first so products of two residues mod
        // n/g fit within the final period m*(n/g).
        let periods = m.cmp(n);
        let (a, m, b, n) = if periods == Ordering::Less {
            (b, n, a, m)
        } else {
            (a, m, b, n)
        };
        if let (Some(m_word), Some(n_word)) = (m.magnitude_u64(), n.magnitude_u64()) {
            let (solution, period) =
                merge_word_congruences([a, b], [m_word, n_word], budget, span)?;
            let period = if period == u128::from(m_word) {
                m.clone()
            } else {
                Self::from_u128_magnitude(period, budget, span)?
            };
            return Ok((Self::from_u128_magnitude(solution, budget, span)?, period));
        }
        let a = Self::modular_remainder(a, m, budget, span)?;
        if n.limbs.as_slice() == [1] {
            // Every integer meets the unit congruence.
            return Ok((a, m.clone()));
        }
        let b = Self::modular_remainder(b, n, budget, span)?;
        if periods == Ordering::Equal {
            check_crt_residues(&a, &b, budget, span)?;
            return Ok((a, m.clone()));
        }

        let g = m.gcd(n, budget, span)?;
        if g.limbs.len() == n.limbs.len() {
            budget.charge(n.limbs.len() as u64, span)?;
            if &g == n {
                // n divides m, so a (mod m) already fixes the residue
                // modulo n. Compare directly without creating b-a.
                let residue = Self::modular_remainder(&a, n, budget, span)?;
                check_crt_residues(&residue, &b, budget, span)?;
                return Ok((a, m.clone()));
            }
        }
        let delta = add(&b, &a.negated(), budget, span)?;
        let (rhs, incompatible) = divmod(&delta, &g, budget, span)?;
        if !incompatible.is_zero() {
            return Err(inconsistent_crt(span));
        }
        let reduced_n = quotient(n, &g, budget, span)?;
        let period = multiply(m, &reduced_n, budget, span)?;
        let reduced_m = quotient(m, &g, budget, span)?;
        let inverse = reduced_m.mod_inverse(&reduced_n, budget, span)?;
        let rhs = Self::modular_remainder(&rhs, &reduced_n, budget, span)?;
        let product = multiply(&rhs, &inverse, budget, span)?;
        let t = remainder(&product, &reduced_n, budget, span)?;
        // 0 <= a < m and 0 <= t < n/g, so a+m*t is canonical.
        let offset = multiply(m, &t, budget, span)?;
        let solution = add(&a, &offset, budget, span)?;
        Ok((solution, period))
    }

    /// Solve a*x = b mod m. If d = gcd(a,m) divides b, exactly one
    /// residue modulo m/d represents every integer solution.
    pub(crate) fn solve_linear_congruence(
        &self,
        rhs: &Self,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
        modulus_span: Span,
    ) -> Result<(Self, Self), Diagnostic> {
        if modulus.is_negative() || modulus.is_zero() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                modulus_span,
                "bigint_solve_linear_congruence requires a positive modulus",
            ));
        }
        for operand in [self, rhs, modulus] {
            budget.check_bigint_digits(operand.decimal_digits(), span)?;
        }
        budget.charge(modulus.limbs.len().min(3) as u64 + 1, span)?;
        if modulus.limbs.as_slice() == [1] {
            return Ok((Self::from_integer(0, budget, span)?, modulus.clone()));
        }
        if let Some(m) = modulus.magnitude_u64() {
            let a = word_residue(self, m, budget, span)?;
            let b = word_residue(rhs, m, budget, span)?;
            let divisor = number_theory::word_gcd(a, m, budget, span)?;
            if b % divisor != 0 {
                return Err(inconsistent_linear_congruence(span));
            }
            let period = m / divisor;
            let residue = if period == 1 || b == 0 {
                0
            } else {
                let inverse = sequences::inverse_word(a / divisor, period, budget, span)?;
                budget.charge(4, span)?;
                (u128::from(b / divisor) * u128::from(inverse) % u128::from(period)) as u64
            };
            let period = if period == m {
                modulus.clone()
            } else {
                Self::from_word_magnitude(period, false, budget, span)?
            };
            return Ok((
                Self::from_word_magnitude(residue, false, budget, span)?,
                period,
            ));
        }

        // Reduce first, so even a wide signed caller coefficient cannot
        // force a Euclidean iteration with values larger than the modulus.
        let a = Self::modular_remainder(self, modulus, budget, span)?;
        let b = Self::modular_remainder(rhs, modulus, budget, span)?;
        if a.is_zero() {
            return if b.is_zero() {
                Ok((b, Self::from_integer(1, budget, span)?))
            } else {
                Err(inconsistent_linear_congruence(span))
            };
        }
        let divisor = a.gcd(modulus, budget, span)?;
        let (a, b, period) = if divisor.limbs.as_slice() == [1] {
            (a, b, modulus.clone())
        } else {
            let (reduced_b, leftover) = divmod(&b, &divisor, budget, span)?;
            if !leftover.is_zero() {
                return Err(inconsistent_linear_congruence(span));
            }
            (
                quotient(&a, &divisor, budget, span)?,
                reduced_b,
                quotient(modulus, &divisor, budget, span)?,
            )
        };
        if b.is_zero() || a.limbs.as_slice() == [1] {
            return Ok((b, period));
        }
        let inverse = a.mod_inverse(&period, budget, span)?;
        // Even though the final residue fits in m/d, the full product
        // need not fit the configured digit quota.
        let residue = b.multiply_mod(&inverse, &period, budget, span, [span; 3])?;
        Ok((residue, period))
    }

    /// Return the nonnegative residue of a signed integer modulo a positive
    /// modulus, with truncating division internally.
    pub(super) fn modular_remainder(
        value: &Self,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        let remainder = remainder(value, modulus, budget, span)?;
        if remainder.is_negative() {
            add(&remainder, modulus, budget, span)
        } else {
            Ok(remainder)
        }
    }

    /// Jacobi symbol for a signed numerator and a positive odd denominator.
    /// Strip powers of two, apply quadratic reciprocity, and reduce; the
    /// denominator strictly decreases at each reciprocity step. No prime
    /// factorization is needed, including when the denominator is composite.
    pub(crate) fn jacobi(
        &self,
        denominator: &Self,
        budget: &mut Budget,
        span: Span,
        denominator_span: Span,
    ) -> Result<i64, Diagnostic> {
        if denominator.is_negative() || !denominator.limbs.first().is_some_and(|low| low & 1 == 1) {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                denominator_span,
                "bigint_jacobi denominator must be positive and odd",
            ));
        }
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.check_bigint_digits(denominator.decimal_digits(), denominator_span)?;
        budget.charge(1, span)?;
        if let Some(modulus) = denominator.magnitude_u64() {
            if modulus == 1 {
                return Ok(1);
            }
            let magnitude = number_theory::remainder_by_word(&self.limbs, modulus, budget, span)?;
            // Reduce the sign without negating an unsigned residue or
            // constructing the arbitrary-width positive remainder.
            let residue = if self.is_negative() && magnitude != 0 {
                modulus - magnitude
            } else {
                magnitude
            };
            return jacobi_word(residue, modulus, budget, span);
        }
        let mut n = denominator.clone();
        let mut a = Self::modular_remainder(self, &n, budget, span)?;
        let mut sign = 1;
        while !a.is_zero() {
            budget.charge(1, span)?;
            // BASE is divisible by 8, so the low limb determines n mod 8.
            let n_low = n.limbs[0];
            let flip_on_two = matches!(n_low & 7, 3 | 5);
            while a.limbs[0] & 1 == 0 {
                let shift = even_magnitude_chunk(&a.limbs, budget, span)?;
                shift_even_magnitude(&mut a, shift, budget, span)?;
                if flip_on_two && shift & 1 == 1 {
                    sign = -sign;
                }
            }
            if a.limbs.as_slice() == [1] {
                return Ok(sign);
            }
            if a.limbs[0] & 3 == 3 && n_low & 3 == 3 {
                sign = -sign;
            }
            let next = remainder(&n, &a, budget, span)?;
            (a, n) = (next, a);
        }
        Ok(if n.limbs.as_slice() == [1] { sign } else { 0 })
    }

    /// Compute a canonical signed product modulo a positive BigInt.
    /// Unlike multiplying before reduction, a small digit cap need not
    /// admit the unchecked full product.
    pub(crate) fn multiply_mod(
        &self,
        right: &Self,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
        [left_span, right_span, m_span]: [Span; 3],
    ) -> Result<Self, Diagnostic> {
        if modulus.is_negative() || modulus.is_zero() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                m_span,
                "bigint_mul_mod requires a positive modulus",
            ));
        }
        for (value, at) in [(self, left_span), (right, right_span), (modulus, m_span)] {
            budget.check_bigint_digits(value.decimal_digits(), at)?;
        }
        budget.charge(modulus.limbs.len().min(3) as u64 + 1, span)?;
        if let Some(m) = (modulus.limbs.len() <= 3)
            .then(|| modulus.magnitude_u64())
            .flatten()
        {
            if m == 1 {
                return Self::from_integer(0, budget, span);
            }
            let a = word_residue(self, m, budget, left_span)?;
            let b = word_residue(right, m, budget, right_span)?;
            budget.charge(4, span)?;
            let residue = u128::from(a) * u128::from(b) % u128::from(m);
            return Self::from_word_magnitude(residue as u64, false, budget, span);
        }

        let left = Self::modular_remainder(self, modulus, budget, left_span)?;
        let right = Self::modular_remainder(right, modulus, budget, right_span)?;
        if left.is_zero() || right.is_zero() {
            return Self::from_integer(0, budget, span);
        }
        if left.limbs.as_slice() == [1] {
            return Ok(right);
        }
        if right.limbs.as_slice() == [1] {
            return Ok(left);
        }
        if budget
            .check_bigint_digits(left.decimal_digits() + right.decimal_digits(), span)
            .is_ok()
        {
            return Self::modular_product(&left, &right, modulus, budget, span);
        }

        // Scan the narrower residue to minimize bit conversion and modular
        // additions. Only the accumulator has a mutable modulus-width buffer.
        let (factor, addend) = if left.decimal_digits() <= right.decimal_digits() {
            (left, right)
        } else {
            (right, left)
        };
        let words = factor.magnitude_words(budget, span)?;
        let mut acc = buffer(modulus.limbs.len(), budget, span)?;
        budget.charge(modulus.limbs.len() as u64, span)?;
        acc.resize(modulus.limbs.len(), 0);
        for (index, &word) in words.iter().rev().enumerate() {
            let first = if index == 0 { word.leading_zeros() } else { 0 };
            for bit in (0..u32::BITS - first).rev() {
                add_reduced_limbs(&mut acc, None, &modulus.limbs, budget, span)?;
                if word & (1 << bit) != 0 {
                    add_reduced_limbs(&mut acc, Some(&addend.limbs), &modulus.limbs, budget, span)?;
                }
            }
        }
        finish(acc, false, budget, span)
    }

    /// Compute n! modulo a positive BigInt without expanding n!.
    pub(crate) fn factorial_mod(
        n: i64,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
        [n_span, m_span]: [Span; 2],
    ) -> Result<Self, Diagnostic> {
        let n = u64::try_from(n).map_err(|_| {
            Diagnostic::new(
                DiagnosticKind::NumericDomain,
                n_span,
                "bigint_factorial_mod requires a nonnegative index",
            )
        })?;
        if modulus.is_negative() || modulus.is_zero() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                m_span,
                "bigint_factorial_mod requires a positive modulus",
            ));
        }
        budget.check_bigint_digits(modulus.decimal_digits(), m_span)?;
        budget.charge(modulus.limbs.len().min(3) as u64 + 1, span)?;
        if let Some(m) = (modulus.limbs.len() <= 3)
            .then(|| modulus.magnitude_u64())
            .flatten()
        {
            // A factor of m appears in n! whenever m <= n. Include the
            // modulus-one edge independently, because 0! is also 0 mod 1.
            if m == 1 || n >= m {
                return Self::from_integer(0, budget, span);
            }
            let mut product = 1_u128;
            for i in 2..=n {
                budget.charge(4, span)?;
                product = product * u128::from(i) % u128::from(m);
                if product == 0 {
                    return Self::from_integer(0, budget, span);
                }
            }
            return Self::from_word_magnitude(product as u64, false, budget, span);
        }

        if n < 2 {
            return Self::from_integer(1, budget, span);
        }
        let upper = n.saturating_mul(u64::from(n.ilog10() + 1));
        if upper < modulus.decimal_digits() as u64 {
            // Every factor is < 10^digits(n), so the full factorial is
            // provably smaller than the modulus. Avoid full-width scratch.
            return Self::factorial(n as i64, budget, span);
        }

        let width = modulus.limbs.len();
        let mut product = buffer(width, budget, span)?;
        let mut staging = buffer(width, budget, span)?;
        budget.charge(width as u64 * 2, span)?;
        product.resize(width, 0);
        staging.resize(width, 0);
        product[0] = 1;
        for i in 2..=n {
            budget.charge(width as u64 * 4 + 1, span)?;
            if !multiply_word_below_modulus(&product, i, &modulus.limbs, &mut staging) {
                // Start with the leading one and fold the remaining
                // digits of i. Both working buffers stay the same size.
                staging.copy_from_slice(&product);
                for bit in (0..i.ilog2()).rev() {
                    add_reduced_limbs(&mut staging, None, &modulus.limbs, budget, span)?;
                    if i & (1 << bit) != 0 {
                        add_reduced_limbs(
                            &mut staging,
                            Some(&product),
                            &modulus.limbs,
                            budget,
                            span,
                        )?;
                    }
                }
            }
            std::mem::swap(&mut product, &mut staging);
            if product.iter().all(|&limb| limb == 0) {
                break;
            }
        }
        finish(product, false, budget, span)
    }

    /// Exact base^exponent mod modulus with repeated squaring and reduction
    /// after *each* product; the full base^exponent is never materialized.
    ///
    /// Intermediate products may need roughly twice the modulus digits and
    /// are subject to the same configured digit/limb/work limits. No unsafe,
    /// floating-point, or external big-integer implementation is involved.
    pub(crate) fn pow_mod(
        &self,
        exponent: i64,
        modulus: &Self,
        budget: &mut Budget,
        exponent_span: Span,
        modulus_span: Span,
    ) -> Result<Self, Diagnostic> {
        let exponent =
            u128::try_from(exponent).map_err(|_| modular_exponent_error(exponent_span))?;
        self.pow_mod_checked(
            ModularExponent::Small(exponent),
            modulus,
            budget,
            exponent_span,
            modulus_span,
        )
    }

    pub(crate) fn pow_mod_big(
        &self,
        exponent: &Self,
        modulus: &Self,
        budget: &mut Budget,
        exponent_span: Span,
        modulus_span: Span,
    ) -> Result<Self, Diagnostic> {
        if exponent.is_negative() {
            return Err(modular_exponent_error(exponent_span));
        }
        budget.check_bigint_digits(exponent.decimal_digits(), exponent_span)?;
        let exponent = exponent.magnitude_as_u128().map_or(
            ModularExponent::Limbs(&exponent.limbs),
            ModularExponent::Small,
        );
        self.pow_mod_checked(exponent, modulus, budget, exponent_span, modulus_span)
    }

    fn pow_mod_checked(
        &self,
        exponent: ModularExponent<'_>,
        modulus: &Self,
        budget: &mut Budget,
        exponent_span: Span,
        modulus_span: Span,
    ) -> Result<Self, Diagnostic> {
        if modulus.is_negative() || modulus.is_zero() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                modulus_span,
                "bigint_pow_mod modulus must be positive",
            )
            .with_help("provide a strictly positive bigint modulus"));
        }
        budget.check_bigint_digits(self.decimal_digits(), exponent_span)?;
        budget.check_bigint_digits(modulus.decimal_digits(), modulus_span)?;
        budget.charge(1, exponent_span)?;

        // For a modulus of 1 every residue, including 0^0, is zero.
        if modulus.limbs.len() == 1 && modulus.limbs[0] == 1 {
            return Self::from_integer(0, budget, modulus_span);
        }

        if matches!(exponent, ModularExponent::Small(0)) {
            return Self::from_integer(1, budget, exponent_span);
        }
        let factor = Self::modular_remainder(self, modulus, budget, modulus_span)?;
        if factor.is_zero()
            || factor.limbs.as_slice() == [1]
            || matches!(exponent, ModularExponent::Small(1))
        {
            return Ok(factor);
        }
        // Two reduced u64 residues always multiply exactly in u128. Use
        // the word path only when every such product fits the configured
        // digit cap; the ordinary path preserves product-specific failures
        // when that guarantee cannot be made.
        let word = (modulus.limbs.len() <= 3)
            .then(|| modulus.magnitude_as_u128().expect("three limbs fit u128"))
            .and_then(|m| u64::try_from(m).ok());
        if let Some(word) = word {
            let max_residue = u128::from(word - 1);
            let product_digits = (max_residue * max_residue).ilog10() as usize + 1;
            if budget
                .check_bigint_digits(product_digits, exponent_span)
                .is_ok()
            {
                let base = factor
                    .magnitude_as_u128()
                    .expect("reduced residue fits a word");
                let modulus = u128::from(word);
                let value =
                    modular_power(base, exponent, budget, exponent_span, |a, b, budget| {
                        // Bounded word multiplication and remainder; no limb
                        // buffers are created for intermediate residues.
                        budget.charge(4, exponent_span)?;
                        Ok(a * b % modulus)
                    })?;
                return Self::from_word_magnitude(value as u64, false, budget, exponent_span);
            }
        }
        modular_power(factor, exponent, budget, exponent_span, |a, b, budget| {
            Self::modular_product(a, b, modulus, budget, exponent_span)
        })
    }

    pub(super) fn modular_product(
        left: &Self,
        right: &Self,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        let product = multiply(left, right, budget, span)?;
        remainder(&product, modulus, budget, span)
    }
}

// Add reduced magnitudes without allocating a temporary carry limb
// whose digits can exceed the caller's cap even when both residues fit.
pub(super) fn add_canonical_residues(
    a: &BigInt,
    b: &BigInt,
    modulus: &BigInt,
    budget: &mut Budget,
    span: Span,
) -> Result<BigInt, Diagnostic> {
    budget.charge(1, span)?;
    if a.is_zero() {
        return Ok(b.clone());
    }
    if b.is_zero() {
        return Ok(a.clone());
    }
    let width = modulus.limbs.len();
    if a.limbs.len().max(b.limbs.len()) + 1 < width {
        return add(a, b, budget, span);
    }
    let mut sum = buffer(width, budget, span)?;
    budget.charge(width as u64, span)?;
    sum.extend_from_slice(&a.limbs);
    sum.resize(width, 0);
    add_reduced_limbs(&mut sum, Some(&b.limbs), &modulus.limbs, budget, span)?;
    finish(sum, false, budget, span)
}

pub(super) fn word_residue(
    value: &BigInt,
    modulus: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<u64, Diagnostic> {
    budget.charge(value.limbs.len() as u64 * 3 + 1, span)?;
    let m = u128::from(modulus);
    let residue = value.limbs.iter().rev().fold(0_u128, |carry, &limb| {
        (carry * u128::from(BASE) + u128::from(limb)) % m
    }) as u64;
    Ok(if value.is_negative() && residue != 0 {
        modulus - residue
    } else {
        residue
    })
}

// Add residues in place (or double when no operand is supplied). Represent
// the possible extra limb as a single carry bit, not an out-of-quota BigInt.
// Since both operands are < modulus, one conditional reduction is enough.
fn add_reduced_limbs(
    acc: &mut [u32],
    addend: Option<&[u32]>,
    modulus: &[u32],
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    debug_assert_eq!(acc.len(), modulus.len());
    budget.charge(acc.len() as u64 * 4 + 1, span)?;
    let mut carry = 0_u64;
    for (i, limb) in acc.iter_mut().enumerate() {
        let right = match addend {
            Some(right) => right.get(i).copied().unwrap_or(0),
            None => *limb,
        };
        let sum = u64::from(*limb) + u64::from(right) + carry;
        *limb = (sum % BASE) as u32;
        carry = sum / BASE;
    }
    if carry != 0 || acc.iter().rev().cmp(modulus.iter().rev()) != Ordering::Less {
        let mut borrow = 0_u64;
        for (limb, &sub) in acc.iter_mut().zip(modulus) {
            let value = u64::from(*limb);
            let sub = u64::from(sub) + borrow;
            let needed = u64::from(value < sub);
            *limb = (value + needed * BASE - sub) as u32;
            borrow = needed;
        }
        debug_assert_eq!(carry, borrow);
    }
    Ok(())
}

// Try one exact schoolbook column pass before falling back to modular
// doubling. A top carry remains unmaterialized, so a failed probe does not
// allocate an oversized BigInt or charge its digit quota.
fn multiply_word_below_modulus(
    value: &[u32],
    factor: u64,
    modulus: &[u32],
    destination: &mut [u32],
) -> bool {
    debug_assert_eq!(value.len(), destination.len());
    debug_assert_eq!(value.len(), modulus.len());
    let radix = u128::from(BASE);
    let factor = u128::from(factor);
    let mut carry = 0_u128;
    for (&digit, out) in value.iter().zip(destination.iter_mut()) {
        let column = u128::from(digit) * factor + carry;
        *out = (column % radix) as u32;
        carry = column / radix;
    }
    carry == 0 && destination.iter().rev().cmp(modulus.iter().rev()) == Ordering::Less
}

fn inconsistent_linear_congruence(span: Span) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::NumericDomain,
        span,
        "bigint_solve_linear_congruence has no integer solution",
    )
    .with_help("the right-hand side must be divisible by gcd(coefficient, modulus)")
}

fn inconsistent_crt(span: Span) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::NumericDomain,
        span,
        "bigint_crt congruences are inconsistent",
    )
    .with_help("the residue difference must be divisible by the moduli's gcd")
}

fn check_crt_residues(
    left: &BigInt,
    right: &BigInt,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    budget.charge(left.limbs.len().max(right.limbs.len()) as u64, span)?;
    if left == right {
        Ok(())
    } else {
        Err(inconsistent_crt(span))
    }
}

/// With word moduli the canonical period and residue both fit in a u128,
/// even for coprime moduli immediately below 2^64.
fn merge_word_congruences(
    [a, b]: [&BigInt; 2],
    [m, n]: [u64; 2],
    budget: &mut Budget,
    span: Span,
) -> Result<(u128, u128), Diagnostic> {
    // Fixed arithmetic, with residue scans and variable Euclid iterations
    // charged separately by their respective word kernels.
    budget.charge(10, span)?;
    let canonical = |value: &BigInt, modulus, budget: &mut Budget| {
        if modulus == 1 {
            return Ok(0);
        }
        let magnitude = number_theory::remainder_by_word(&value.limbs, modulus, budget, span)?;
        Ok(if value.is_negative() && magnitude != 0 {
            modulus - magnitude
        } else {
            magnitude
        })
    };
    let a = canonical(a, m, budget)?;
    let b = canonical(b, n, budget)?;
    let gcd = number_theory::word_gcd(m, n, budget, span)?;
    // Subtract in i128: each residue may exceed i64::MAX.
    let delta = i128::from(b) - i128::from(a);
    if delta % i128::from(gcd) != 0 {
        return Err(Diagnostic::new(
            DiagnosticKind::NumericDomain,
            span,
            "bigint_crt congruences are inconsistent",
        )
        .with_help("the residue difference must be divisible by the moduli's gcd"));
    }
    let factor = n / gcd;
    let period = u128::from(m) * u128::from(factor);
    if factor == 1 {
        return Ok((u128::from(a), period));
    }
    let inverse = sequences::inverse_word((m / gcd) % factor, factor, budget, span)?;
    let rhs = (delta / i128::from(gcd)).rem_euclid(i128::from(factor)) as u64;
    let step = u128::from(rhs) * u128::from(inverse) % u128::from(factor);
    // a < m and step < factor, so no final reduction or overflow is needed.
    Ok((u128::from(a) + u128::from(m) * step, period))
}

/// Binary Jacobi after signed reduction, with no temporary BigInt limbs.
fn jacobi_word(mut a: u64, mut n: u64, budget: &mut Budget, span: Span) -> Result<i64, Diagnostic> {
    debug_assert!(n > 1 && n & 1 == 1 && a < n);
    let mut sign = 1;
    while a != 0 {
        // Each iteration uses bounded word operations and at most one
        // remainder, but multiple iterations must still spend work.
        budget.charge(4, span)?;
        let shift = a.trailing_zeros();
        a >>= shift;
        if shift & 1 == 1 && matches!(n & 7, 3 | 5) {
            sign = -sign;
        }
        if a == 1 {
            return Ok(sign);
        }
        if a & n & 3 == 3 {
            sign = -sign;
        }
        (a, n) = (n % a, a);
    }
    // Reaching zero without first reducing to 1 means gcd(a_original, n) > 1.
    Ok(0)
}

/// For each exponent limb extend the processed prefix from e to
/// e*BASE + digit. Both representations share the same operation schedule.
pub(super) fn modular_power<T: Clone>(
    factor: T,
    exponent: ModularExponent<'_>,
    budget: &mut Budget,
    span: Span,
    mut product: impl FnMut(&T, &T, &mut Budget) -> Result<T, Diagnostic>,
) -> Result<T, Diagnostic> {
    match exponent {
        ModularExponent::Small(exponent) => reduced_power(factor, exponent, budget, &mut product),
        ModularExponent::Limbs(limbs) => {
            budget.charge(limbs.len() as u64, span)?;
            let (top, lower) = limbs.split_last().expect("wide exponent has limbs");
            let mut result = reduced_power(factor.clone(), u128::from(*top), budget, &mut product)?;
            for &limb in lower.iter().rev() {
                result = reduced_power(result, u128::from(BASE), budget, &mut product)?;
                if limb != 0 {
                    let digit =
                        reduced_power(factor.clone(), u128::from(limb), budget, &mut product)?;
                    result = product(&result, &digit, budget)?;
                }
            }
            Ok(result)
        }
    }
}

fn reduced_power<T: Clone>(
    mut factor: T,
    mut exponent: u128,
    budget: &mut Budget,
    product: &mut impl FnMut(&T, &T, &mut Budget) -> Result<T, Diagnostic>,
) -> Result<T, Diagnostic> {
    debug_assert_ne!(exponent, 0);
    let mut result = None;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = Some(match result {
                Some(previous) => product(&previous, &factor, budget)?,
                None => factor.clone(),
            });
        }
        exponent >>= 1;
        if exponent != 0 {
            factor = product(&factor, &factor, budget)?;
        }
    }
    Ok(result.expect("nonzero exponent has a set bit"))
}

fn modular_exponent_error(span: Span) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::NumericDomain,
        span,
        "bigint modular exponent must be nonnegative",
    )
    .with_help("provide a nonnegative exponent")
}

// At most this many remainder bits fit alongside a full decimal limb
// in the u64 dividend used by shift_even_magnitude.
const EVEN_SHIFT_BITS: u32 = BASE.leading_zeros();

/// Determine min(v2(magnitude), EVEN_SHIFT_BITS) without scanning all
/// limbs. BASE is divisible by 2^9, so four least-significant limbs
/// determine the required 34 bits, regardless of the total digit count.
fn even_magnitude_chunk(limbs: &[u32], budget: &mut Budget, span: Span) -> Result<u32, Diagnostic> {
    let low = limbs[0].trailing_zeros();
    if low < BASE.trailing_zeros() || limbs.len() == 1 {
        return Ok(low);
    }
    let width = limbs
        .len()
        .min(EVEN_SHIFT_BITS.div_ceil(BASE.trailing_zeros()) as usize);
    budget.charge(width as u64, span)?;
    let residue = limbs[..width].iter().rev().fold(0_u64, |value, &limb| {
        value.wrapping_mul(BASE).wrapping_add(u64::from(limb))
    });
    // Deliberate wrapping preserves all low 64 bits, including the bits
    // of interest. A zero residue simply means we may strip a full chunk.
    Ok(residue.trailing_zeros().min(EVEN_SHIFT_BITS))
}

/// Divide a nonzero nonnegative magnitude by an exact power of two. Reuse
/// uniquely owned reduction scratch. When a remainder aliases an input, make
/// a charged copy on the first write without changing the input's value.
fn shift_even_magnitude(
    value: &mut BigInt,
    shift: u32,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    debug_assert!((1..=EVEN_SHIFT_BITS).contains(&shift));
    budget.charge(value.limbs.len() as u64, span)?;
    if Arc::get_mut(&mut value.limbs).is_none() {
        let mut copy = buffer(value.limbs.len(), budget, span)?;
        copy.extend_from_slice(&value.limbs);
        value.limbs = Arc::new(copy);
    }
    let limbs = Arc::get_mut(&mut value.limbs).expect("unique magnitude storage");
    let mut remainder = 0;
    let mask = (1_u64 << shift) - 1;
    for limb in limbs.iter_mut().rev() {
        let wide = remainder * BASE + u64::from(*limb);
        *limb = (wide >> shift) as u32;
        remainder = wide & mask;
    }
    debug_assert_eq!(remainder, 0);
    normalize(limbs);
    Ok(())
}
