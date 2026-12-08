//! Exact ratio ordering using bounded integer division, not cross products.
use super::*;

impl BigInt {
    /// Compare a/b and c/d without constructing either cross product.
    pub(crate) fn compare_ratios(
        a: &Self,
        b: &Self,
        c: &Self,
        d: &Self,
        budget: &mut Budget,
        span: Span,
        denominator_spans: [Span; 2],
    ) -> Result<Ordering, Diagnostic> {
        for (denominator, span) in [(b, denominator_spans[0]), (d, denominator_spans[1])] {
            if denominator.is_zero() {
                return Err(Diagnostic::new(
                    DiagnosticKind::NumericDomain,
                    span,
                    "bigint_ratio_cmp requires a nonzero denominator",
                ));
            }
        }
        for value in [a, b, c, d] {
            budget.check_bigint_digits(value.decimal_digits(), span)?;
        }
        budget.charge(1, span)?;
        let sign = |numerator: &Self, denominator: &Self| {
            if numerator.is_zero() {
                0
            } else if numerator.is_negative() != denominator.is_negative() {
                -1
            } else {
                1
            }
        };
        let (left_sign, right_sign) = (sign(a, b), sign(c, d));
        if left_sign != right_sign || left_sign == 0 {
            return Ok(left_sign.cmp(&right_sign));
        }
        // Work with positive magnitudes once the signs are resolved.
        // A larger numerator and a smaller denominator both increase the
        // value; if these comparisons agree, no long division is needed.
        // One equal operand pair also makes the other comparison decisive.
        let comparison_work =
            a.limbs.len().max(c.limbs.len()) as u64 + b.limbs.len().max(d.limbs.len()) as u64;
        budget.charge(comparison_work, span)?;
        let numerator = magnitude_cmp(&a.limbs, &c.limbs);
        let denominator = magnitude_cmp(&d.limbs, &b.limbs);
        let decisive = if numerator == Ordering::Equal {
            Some(denominator)
        } else if denominator == Ordering::Equal || denominator == numerator {
            Some(numerator)
        } else {
            None
        };
        if let Some(order) = decisive {
            return Ok(if left_sign < 0 {
                order.reverse()
            } else {
                order
            });
        }
        let (mut a, mut b, mut c, mut d) = (a.absolute(), b.absolute(), c.absolute(), d.absolute());
        // For two negatives, greater magnitude means lesser value. Each
        // reciprocal in the shared continued fraction reverses order again.
        let mut reverse = left_sign < 0;
        loop {
            budget.charge(1, span)?;
            let (q1, r1) = divmod(&a, &b, budget, span)?;
            let (q2, r2) = divmod(&c, &d, budget, span)?;
            budget.charge(q1.limbs.len().max(q2.limbs.len()) as u64, span)?;
            let order = q1.cmp(&q2);
            if order != Ordering::Equal {
                return Ok(if reverse { order.reverse() } else { order });
            }
            if r1.is_zero() || r2.is_zero() {
                let order = r2.is_zero().cmp(&r1.is_zero());
                return Ok(if reverse { order.reverse() } else { order });
            }
            (a, b, c, d) = (b, r1, d, r2);
            reverse = !reverse;
        }
    }
}

impl BigInt {
    /// Recover reduced n/d with |n| <= A, 1 <= d <= B and n ≡ residue*d (mod m).
    /// Insist on 2*A*B < m so that the answer, when it exists, is unique.
    pub(crate) fn reconstruct_ratio(
        residue: &Self,
        modulus: &Self,
        numerator_bound: &Self,
        denominator_bound: &Self,
        budget: &mut Budget,
        span: Span,
        bound_spans: [Span; 3],
    ) -> Result<(Self, Self), Diagnostic> {
        for (value, site, role) in [
            (modulus, bound_spans[0], "modulus"),
            (numerator_bound, bound_spans[1], "numerator bound"),
            (denominator_bound, bound_spans[2], "denominator bound"),
        ] {
            if value.is_zero() || value.is_negative() {
                return Err(reconstruction_error(
                    site,
                    format!("bigint_reconstruct_ratio requires a positive {role}"),
                ));
            }
        }
        for value in [residue, modulus, numerator_bound, denominator_bound] {
            budget.check_bigint_digits(value.decimal_digits(), span)?;
        }
        budget.charge(1, span)?;
        // Divide instead of building a candidate product, which may exceed
        // the digit cap by almost a factor of two for invalid bounds.
        let two = Self::from_integer(2, budget, span)?;
        let half = quotient(modulus, &two, budget, span)?;
        let (max_denominator, bound_remainder) = divmod(&half, numerator_bound, budget, span)?;
        budget.charge(
            max_denominator
                .limbs
                .len()
                .max(denominator_bound.limbs.len()) as u64,
            span,
        )?;
        match denominator_bound.cmp(&max_denominator) {
            Ordering::Greater => return Err(reconstruction_bound_error(span)),
            Ordering::Equal if modulus.limbs[0] % 2 == 0 && bound_remainder.is_zero() => {
                return Err(reconstruction_bound_error(span));
            }
            _ => {}
        }

        let current = Self::modular_remainder(residue, modulus, budget, span)?;
        let one = Self::from_integer(1, budget, span)?;
        if current.is_zero() {
            return Ok((current, one));
        }
        // If n/d is valid, then (residue*d - n)/m is integral, and its
        // quotient by d approximates residue/m within 1/(2*d^2). Thus it
        // is a continued-fraction convergent; only Euclid's coefficient of
        // the residue is needed. At the first admissible remainder, uniqueness
        // follows because any competing cross determinant has |det| < m.
        let (mut previous, mut current) = (modulus.clone(), current);
        let (mut previous_t, mut t) = (Self::from_integer(0, budget, span)?, one.clone());
        loop {
            budget.charge(
                current.limbs.len().max(numerator_bound.limbs.len()) as u64
                    + t.limbs.len().max(denominator_bound.limbs.len()) as u64,
                span,
            )?;
            // |t| cannot decrease as the remainders decrease. Later rows
            // cannot repair an oversized denominator.
            if magnitude_cmp(&t.limbs, &denominator_bound.limbs) == Ordering::Greater {
                return Err(no_reconstruction(span));
            }
            if current <= *numerator_bound {
                let denominator = t.absolute();
                // With 2*A*B < m any valid reduced answer must be this row,
                // up to sign. Dividing a nonprimitive row could destroy its
                // congruence, especially when the modulus is composite.
                if current.gcd(&denominator, budget, span)? != one {
                    return Err(no_reconstruction(span));
                }
                let numerator = if t.is_negative() {
                    current.negated()
                } else {
                    current
                };
                return Ok((numerator, denominator));
            }
            let (q, next) = divmod(&previous, &current, budget, span)?;
            if next.is_zero() {
                return Err(no_reconstruction(span));
            }
            let product = multiply(&q, &t, budget, span)?;
            let next_t = add(&previous_t, &product.negated(), budget, span)?;
            (previous, current) = (current, next);
            (previous_t, t) = (t, next_t);
        }
    }
}

fn reconstruction_error(span: Span, detail: impl Into<String>) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::NumericDomain, span, detail)
}

fn reconstruction_bound_error(span: Span) -> Diagnostic {
    reconstruction_error(
        span,
        "bigint_reconstruct_ratio requires 2 * numerator_bound * denominator_bound < modulus",
    )
}

fn no_reconstruction(span: Span) -> Diagnostic {
    reconstruction_error(
        span,
        "no reduced rational reconstruction exists within the specified bounds",
    )
}

impl BigInt {
    /// Closest reduced rational with a positive denominator at most the cap.
    /// Exact ties favor a smaller denominator, then a smaller magnitude.
    pub(crate) fn best_ratio(
        numerator: &Self,
        denominator: &Self,
        cap: &Self,
        budget: &mut Budget,
        span: Span,
        [denominator_span, cap_span]: [Span; 2],
    ) -> Result<(Self, Self), Diagnostic> {
        if denominator.is_zero() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                denominator_span,
                "bigint_best_ratio requires a nonzero denominator",
            ));
        }
        if cap.is_negative() || cap.is_zero() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                cap_span,
                "bigint_best_ratio requires a positive denominator cap",
            ));
        }
        for value in [numerator, denominator, cap] {
            budget.check_bigint_digits(value.decimal_digits(), span)?;
        }
        budget.charge(
            cap.limbs.len().max(denominator.limbs.len()) as u64 + 1,
            span,
        )?;
        let negative = numerator.is_negative() != denominator.is_negative();
        let n = numerator.absolute();
        let d = denominator.absolute();
        let restore = |value: Self| if negative { value.negated() } else { value };
        let one = Self::from_integer(1, budget, span)?;
        if n.is_zero() || d == one {
            return Ok((restore(n), one));
        }
        if d <= *cap {
            let gcd = n.gcd(&d, budget, span)?;
            if gcd == one {
                return Ok((restore(n), d));
            }
            let reduced_n = quotient(&n, &gcd, budget, span)?;
            let reduced_d = quotient(&d, &gcd, budget, span)?;
            return Ok((restore(reduced_n), reduced_d));
        }

        let (whole, rem) = divmod(&n, &d, budget, span)?;
        if rem.is_zero() {
            return Ok((restore(whole), one));
        }
        let zero = Self::from_integer(0, budget, span)?;
        let (mut previous, mut current) = (Convergent(one.clone(), zero), Convergent(whole, one));
        let (mut r0, mut r1) = (d, rem);
        loop {
            budget.charge(1, span)?;
            let (coefficient, next_rem) = divmod(&r0, &r1, budget, span)?;
            // Compare the coefficient before multiplying out the next
            // denominator. An inadmissible convergent is never constructed.
            let room = if previous.1.is_zero() {
                cap.clone()
            } else {
                add(cap, &previous.1.negated(), budget, span)?
            };
            let allowed = quotient(&room, &current.1, budget, span)?;
            budget.charge(
                allowed.limbs.len().max(coefficient.limbs.len()) as u64,
                span,
            )?;
            if coefficient > allowed {
                // If the next convergent is out of bounds, the current
                // convergent and last admissible semiconvergent are the
                // bounding fractions. Their determinant has magnitude one,
                // and the sum of their denominators exceeds the cap;
                // any reduced fraction lying between needs at least that sum.
                let candidate = previous.advance(&current, &allowed, budget, span)?;
                // |n*q-d*p| equals the retained Euclidean remainder for
                // convergents. Adjacent signs alternate, so the candidate
                // residual is r0 - allowed*r1. The common factor d cancels.
                let multiple = multiply(&allowed, &r1, budget, span)?;
                let error = add(&r0, &multiple.negated(), budget, span)?;
                let relation = Self::compare_ratios(
                    &error,
                    &candidate.1,
                    &r1,
                    &current.1,
                    budget,
                    span,
                    [span, span],
                )?;
                let chosen = match relation {
                    Ordering::Less => candidate,
                    Ordering::Greater => current,
                    Ordering::Equal => {
                        budget.charge(
                            candidate.1.limbs.len().max(current.1.limbs.len()) as u64
                                + candidate.0.limbs.len().max(current.0.limbs.len()) as u64,
                            span,
                        )?;
                        if (&candidate.1, &candidate.0) < (&current.1, &current.0) {
                            candidate
                        } else {
                            current
                        }
                    }
                };
                return Ok((restore(chosen.0), chosen.1));
            }
            let next = previous.advance(&current, &coefficient, budget, span)?;
            if next_rem.is_zero() {
                return Ok((restore(next.0), next.1));
            }
            (previous, current) = (current, next);
            (r0, r1) = (r1, next_rem);
        }
    }
}

struct Convergent(BigInt, BigInt);

impl Convergent {
    fn advance(
        &self,
        other: &Self,
        coefficient: &BigInt,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        budget.charge(1, span)?;
        if coefficient.is_zero() {
            return Ok(Self(self.0.clone(), self.1.clone()));
        }
        if coefficient.limbs.as_slice() == [1] {
            return Ok(Self(
                add(&self.0, &other.0, budget, span)?,
                add(&self.1, &other.1, budget, span)?,
            ));
        }
        let n = multiply(&other.0, coefficient, budget, span)?;
        let d = multiply(&other.1, coefficient, budget, span)?;
        Ok(Self(
            add(&self.0, &n, budget, span)?,
            add(&self.1, &d, budget, span)?,
        ))
    }
}
