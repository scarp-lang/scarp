//! Bounded modular exponentiation over signed, base-10^9 BigInts.
//! Variable-time algorithm: NOT constant-time and NOT suitable as a
//! side-channel-resistant cryptographic primitive.
use super::*;

enum ModularExponent<'a> {
    Small(u128),
    Limbs(&'a [u32]),
}

impl BigInt {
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
                from_crt_magnitude(period, budget, span)?
            };
            return Ok((from_crt_magnitude(solution, budget, span)?, period));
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

    /// Return the nonnegative residue of a signed integer modulo a positive
    /// modulus, with truncating division internally.
    fn modular_remainder(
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

fn from_crt_magnitude(
    mut magnitude: u128,
    budget: &mut Budget,
    span: Span,
) -> Result<BigInt, Diagnostic> {
    if let Ok(word) = u64::try_from(magnitude) {
        return BigInt::from_word_magnitude(word, false, budget, span);
    }
    // A u128 requires at most five base-10^9 limbs. Use stack scratch and
    // charge allocation only for the exact canonical output limb count.
    budget.charge(5, span)?;
    let mut stack = [0_u32; 5];
    let mut count = 0;
    while magnitude != 0 {
        stack[count] = (magnitude % u128::from(BASE)) as u32;
        magnitude /= u128::from(BASE);
        count += 1;
    }
    let digits = &stack[..count];
    budget.check_bigint_digits(super::digits(digits), span)?;
    let mut limbs = buffer(count, budget, span)?;
    limbs.extend_from_slice(digits);
    finish(limbs, false, budget, span)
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
fn modular_power<T: Clone>(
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
