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
        let (a, m, b, n) = if m < n { (b, n, a, m) } else { (a, m, b, n) };
        let a = Self::modular_remainder(a, m, budget, span)?;
        let b = Self::modular_remainder(b, n, budget, span)?;
        let g = m.gcd(n, budget, span)?;
        let delta = add(&b, &a.negated(), budget, span)?;
        let (rhs, incompatible) = divmod(&delta, &g, budget, span)?;
        if !incompatible.is_zero() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                span,
                "bigint_crt congruences are inconsistent",
            )
            .with_help("the residue difference must be divisible by the moduli's gcd"));
        }
        let reduced_n = quotient(n, &g, budget, span)?;
        if reduced_n.limbs.as_slice() == [1] {
            return Ok((a, m.clone()));
        }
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
        self.jacobi_positive_odd(denominator.clone(), budget, span)
    }

    /// Kronecker's extension of Jacobi to every signed denominator.
    /// Split n into sign, a power of two, and a positive odd part. The
    /// first two factors are determined without materializing any powers.
    pub(crate) fn kronecker(
        &self,
        denominator: &Self,
        budget: &mut Budget,
        span: Span,
        numerator_span: Span,
        denominator_span: Span,
    ) -> Result<i64, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), numerator_span)?;
        budget.check_bigint_digits(denominator.decimal_digits(), denominator_span)?;
        budget.charge(1, span)?;
        if denominator.is_zero() {
            return Ok(i64::from(self.limbs.as_slice() == [1]));
        }

        let mut sign = if denominator.is_negative() && self.is_negative() {
            -1
        } else {
            1
        };
        let mut odd_part = denominator.absolute();
        if odd_part.limbs[0] & 1 == 0 {
            // BASE is a multiple of 8, and {3,5} is symmetric under
            // negation mod 8, so the numerator's magnitude suffices.
            let low = self.limbs.first().copied().unwrap_or_default();
            if low & 1 == 0 {
                return Ok(0);
            }
            let flip = matches!(low & 7, 3 | 5);
            while odd_part.limbs[0] & 1 == 0 {
                let shift = dyadic_window(&odd_part.limbs, budget, denominator_span)?;
                shift_even_magnitude(&mut odd_part, shift, budget, denominator_span)?;
                if flip && shift & 1 == 1 {
                    sign = -sign;
                }
            }
        }
        self.jacobi_positive_odd(odd_part, budget, span)
            .map(|odd_symbol| sign * odd_symbol)
    }

    fn jacobi_positive_odd(
        &self,
        mut n: Self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<i64, Diagnostic> {
        debug_assert!(!n.is_negative() && n.limbs[0] & 1 == 1);
        if n.limbs.as_slice() == [1] {
            return Ok(1);
        }
        let mut a = Self::modular_remainder(self, &n, budget, span)?;
        let mut sign = 1;
        while !a.is_zero() {
            budget.charge(1, span)?;
            // BASE is divisible by 8, so the low limb determines n mod 8.
            let n_low = n.limbs[0];
            let flip_on_two = matches!(n_low & 7, 3 | 5);
            while a.limbs[0] & 1 == 0 {
                // BASE is divisible by 2^9. A low limb divisible by 2^9
                // guarantees only that many bits, so inspect again after
                // dividing instead of using higher low-limb zero bits.
                let shift = a.limbs[0].trailing_zeros().min(BASE.trailing_zeros());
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
        if factor.is_zero() || factor.limbs.as_slice() == [1] {
            return Ok(factor);
        }
        match exponent {
            ModularExponent::Small(exponent) => {
                Self::pow_mod_reduced(factor, exponent, modulus, budget, exponent_span)
            }
            ModularExponent::Limbs(limbs) => {
                // For each exponent digit, update the power from e to
                // e*BASE + digit, without converting the exponent to binary.
                budget.charge(limbs.len() as u64, exponent_span)?;
                let (top, lower) = limbs.split_last().expect("wide exponent has limbs");
                let mut result = Self::pow_mod_reduced(
                    factor.clone(),
                    u128::from(*top),
                    modulus,
                    budget,
                    exponent_span,
                )?;
                for &limb in lower.iter().rev() {
                    result = Self::pow_mod_reduced(
                        result,
                        u128::from(BASE),
                        modulus,
                        budget,
                        exponent_span,
                    )?;
                    if limb != 0 {
                        let digit_power = Self::pow_mod_reduced(
                            factor.clone(),
                            u128::from(limb),
                            modulus,
                            budget,
                            exponent_span,
                        )?;
                        result = Self::modular_product(
                            &result,
                            &digit_power,
                            modulus,
                            budget,
                            exponent_span,
                        )?;
                    }
                }
                Ok(result)
            }
        }
    }

    fn pow_mod_reduced(
        mut factor: Self,
        mut exponent: u128,
        modulus: &Self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        debug_assert_ne!(exponent, 0);
        let mut result = None;
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = Some(match result {
                    Some(previous) => {
                        Self::modular_product(&previous, &factor, modulus, budget, span)?
                    }
                    None => factor.clone(),
                });
            }
            exponent >>= 1;
            if exponent != 0 {
                factor = Self::modular_product(&factor, &factor, modulus, budget, span)?;
            }
        }
        Ok(result.expect("nonzero exponent has a set bit"))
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

fn modular_exponent_error(span: Span) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::NumericDomain,
        span,
        "bigint modular exponent must be nonnegative",
    )
    .with_help("provide a nonnegative exponent")
}

// Three base-10^9 limbs reveal the low 27 binary bits: all omitted
// terms are multiples of 2^27. Wrapping the decimal fold modulo 2^64
// preserves those bits. A shift this wide still keeps the long-division
// carry times BASE inside u64 even in the highest possible limb.
const MAX_DYADIC_SHIFT: u32 = 3 * BASE.trailing_zeros();

fn dyadic_window(limbs: &[u32], budget: &mut Budget, span: Span) -> Result<u32, Diagnostic> {
    let low = &limbs[..limbs.len().min(3)];
    budget.charge(low.len() as u64, span)?;
    let window = low.iter().rev().fold(0_u64, |value, &limb| {
        value.wrapping_mul(BASE).wrapping_add(u64::from(limb))
    });
    Ok(window.trailing_zeros().min(MAX_DYADIC_SHIFT))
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
    debug_assert!((1..=MAX_DYADIC_SHIFT).contains(&shift));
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
