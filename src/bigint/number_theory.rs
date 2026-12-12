//! Exact GCD/LCM and integer square root, sharing the bounded limb engine.
//! These algorithms never depend on floating-point estimates.
use super::*;

impl BigInt {
    /// Returns (g, x, y), with g nonnegative and self*x + other*y = g.
    pub(crate) fn extended_gcd(
        &self,
        other: &Self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<(Self, Self, Self), Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits().max(other.decimal_digits()), span)?;
        budget.charge(1, span)?;
        let zero = Self::from_integer(0, budget, span)?;
        if self.is_zero() && other.is_zero() {
            return Ok((zero.clone(), zero.clone(), zero));
        }
        let one = Self::from_integer(1, budget, span)?;
        if other.is_zero() {
            return Ok((
                self.absolute(),
                if self.is_negative() {
                    one.negated()
                } else {
                    one
                },
                zero,
            ));
        }
        let (mut previous, mut current) = (self.absolute(), other.absolute());
        let (mut previous_x, mut x) = (one.clone(), zero.clone());
        let (mut previous_y, mut y) = (zero, one);
        loop {
            budget.charge(1, span)?;
            let (quotient, next) = divmod(&previous, &current, budget, span)?;
            if next.is_zero() {
                // The current row is the answer; computing coefficients
                // for the final zero row would spend budget needlessly.
                return Ok((
                    current,
                    if self.is_negative() { x.negated() } else { x },
                    if other.is_negative() { y.negated() } else { y },
                ));
            }
            let qx = multiply(&quotient, &x, budget, span)?;
            let qy = multiply(&quotient, &y, budget, span)?;
            let next_x = add(&previous_x, &qx.negated(), budget, span)?;
            let next_y = add(&previous_y, &qy.negated(), budget, span)?;
            (previous, current) = (current, next);
            (previous_x, x) = (x, next_x);
            (previous_y, y) = (y, next_y);
        }
    }

    /// Euclid's algorithm on nonnegative magnitudes. gcd(0,0) = 0.
    pub(crate) fn gcd(
        &self,
        other: &Self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.check_bigint_digits(other.decimal_digits(), span)?;
        budget.charge(1, span)?;
        let mut a = self.absolute();
        let mut b = other.absolute();
        while !b.is_zero() {
            let remainder = remainder(&a, &b, budget, span)?;
            a = b;
            b = remainder;
        }
        Ok(a)
    }

    /// Reduced multiplication avoids multiplying the two full inputs first.
    pub(crate) fn lcm(
        &self,
        other: &Self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.check_bigint_digits(other.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if self.is_zero() || other.is_zero() {
            return Self::from_integer(0, budget, span);
        }
        // A unit needs no Euclid/division/multiplication intermediates.
        // Shared limbs also prove equal magnitudes, even for opposite signs.
        if self.limbs.as_slice() == [1] {
            return Ok(other.absolute());
        }
        if other.limbs.as_slice() == [1] || Arc::ptr_eq(&self.limbs, &other.limbs) {
            return Ok(self.absolute());
        }
        let a = self.absolute();
        let b = other.absolute();
        let divisor = a.gcd(&b, budget, span)?;
        let quotient = quotient(&a, &divisor, budget, span)?;
        multiply(&quotient, &b, budget, span)
    }

    /// Return floor(sqrt(n)) using descending integer Newton iterations.
    /// Initial guess 10^ceil(d/2) is strictly above sqrt(n) for d decimal
    /// digits. The single-digit case avoids an oversized intermediate when
    /// the configured BigInt limit is itself only one digit.
    pub(crate) fn integer_sqrt(&self, budget: &mut Budget, span: Span) -> Result<Self, Diagnostic> {
        if self.is_negative() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                span,
                "bigint_sqrt requires a nonnegative bigint",
            )
            .with_help("use bigint_abs first if the magnitude is intended"));
        }
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if self.is_zero() {
            return Ok(self.clone());
        }
        if self.decimal_digits() == 1 {
            let digit = self.limbs[0];
            let root = if digit >= 9 {
                3
            } else if digit >= 4 {
                2
            } else {
                1
            };
            return Self::from_integer(root, budget, span);
        }

        let half = self.decimal_digits().div_ceil(2);
        let shift = half / 9;
        let capacity = shift.checked_add(1).ok_or_else(|| allocation(span))?;
        budget.charge(capacity as u64, span)?;
        let mut limbs = buffer(capacity, budget, span)?;
        limbs.resize(capacity, 0);
        limbs[shift] = 10_u32.pow((half % 9) as u32);
        let mut current = finish(limbs, false, budget, span)?;
        let two = Self::from_integer(2, budget, span)?;

        loop {
            let ratio = quotient(self, &current, budget, span)?;
            let sum = add(&current, &ratio, budget, span)?;
            let next = quotient(&sum, &two, budget, span)?;
            if next >= current {
                return Ok(current);
            }
            current = next;
        }
    }
}
