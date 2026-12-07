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
