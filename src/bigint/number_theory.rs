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
        if a.is_zero() {
            return Ok(b);
        }
        if !b.is_zero() {
            budget.charge(a.limbs.len().max(b.limbs.len()) as u64, span)?;
            if a < b {
                std::mem::swap(&mut a, &mut b);
            }
        }
        // Nonzero b is at most a, and each remainder is strictly below b.
        while !b.is_zero() {
            budget.charge(1, span)?;
            if b.limbs.len() <= 3 {
                budget.charge(b.limbs.len() as u64, span)?;
                if let Some(divisor) = b.magnitude_u64() {
                    if divisor == 1 {
                        return Ok(b);
                    }
                    let residue = remainder_by_word(&a.limbs, divisor, budget, span)?;
                    if residue == 0 {
                        return Ok(b);
                    }
                    let (mut x, mut y) = (divisor, residue);
                    while y != 0 {
                        budget.charge(1, span)?;
                        (x, y) = (y, x % y);
                    }
                    return Self::from_word_magnitude(x, false, budget, span);
                }
            }
            if quotient_is_one(&a.limbs, &b.limbs) {
                // Subtract once in place. Two passes cover subtraction and
                // normalization; an aliased operand needs a separate copy.
                let count = a.limbs.len();
                budget.charge((count as u64).saturating_mul(2), span)?;
                if Arc::get_mut(&mut a.limbs).is_none() {
                    budget.charge(count as u64, span)?;
                    let mut copy = buffer(count, budget, span)?;
                    copy.extend_from_slice(&a.limbs);
                    a.limbs = Arc::new(copy);
                }
                let magnitude = Arc::get_mut(&mut a.limbs).expect("unique remainder scratch");
                subtract_magnitude(magnitude, &b.limbs);
                std::mem::swap(&mut a, &mut b);
            } else {
                let rest = remainder(&a, &b, budget, span)?;
                a = b;
                b = rest;
            }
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
        // Divide the word operand by gcd before multiplying. Dividing the
        // arbitrary-width operand would materialize a large intermediate
        // even when the surviving multiplier is exactly one.
        if let Some((wide, small, modulus)) = other
            .magnitude_u64()
            .map(|word| (self, other, word))
            .or_else(|| self.magnitude_u64().map(|word| (other, self, word)))
        {
            if modulus == 1 {
                return Ok(wide.absolute());
            }
            let residue = remainder_by_word(&wide.limbs, modulus, budget, span)?;
            if residue == 0 {
                return Ok(wide.absolute());
            }
            let divisor = word_gcd(modulus, residue, budget, span)?;
            let factor = if divisor == 1 {
                small.absolute()
            } else {
                Self::from_word_magnitude(modulus / divisor, false, budget, span)?
            };
            return multiply(&wide.absolute(), &factor, budget, span);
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

        if self.limbs.len() <= 5 {
            if let Some(word) = self.magnitude_as_u128() {
                let root = square_root_word(word, budget, span)?;
                return Self::from_word_magnitude(root, false, budget, span);
            }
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

/// An exact remainder scan without materializing a quotient or remainder
/// magnitude. Each base-10^9 column is below BASE * divisor.
pub(super) fn remainder_by_word(
    limbs: &[u32],
    divisor: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<u64, Diagnostic> {
    budget.charge(limbs.len() as u64, span)?;
    let divisor = u128::from(divisor);
    let mut remainder = 0_u128;
    for &limb in limbs.iter().rev() {
        remainder = (remainder * u128::from(BASE) + u128::from(limb)) % divisor;
    }
    Ok(remainder as u64)
}

// Let T = BASE^(b.len()-2), a = A*T + x and b = B*T + y,
// where 0 <= x,y < T. A < 2B implies a < 2B*T <= 2b, so
// with the caller's ordering invariant the quotient is exactly one.
// Test at most three high limbs on either side and fall back whenever
// the prefix is inconclusive. One-limb divisors have cheap long division.
fn quotient_is_one(a: &[u32], b: &[u32]) -> bool {
    if b.len() < 2 || a.len() > b.len() + 1 {
        return false;
    }
    let low = b.len() - 2;
    let prefix = |limbs: &[u32]| {
        limbs[low..].iter().rev().fold(0_u128, |value, &limb| {
            value * u128::from(BASE) + u128::from(limb)
        })
    };
    prefix(a) < 2 * prefix(b)
}

/// Floor sqrt of a nonzero u128, seeded by its exact bit width.
pub(super) fn square_root_word(
    n: u128,
    budget: &mut Budget,
    span: Span,
) -> Result<u64, Diagnostic> {
    debug_assert_ne!(n, 0);
    let width = u128::BITS - n.leading_zeros();
    let mut guess = 1_u128 << width.div_ceil(2);
    loop {
        budget.charge(4, span)?;
        // This descending sequence stays at or above floor(sqrt(n)).
        // Until the stopping step, n/guess <= guess; the first guess is
        // at most 2^64 so their sum always fits u128.
        let next = (guess + n / guess) / 2;
        if next >= guess {
            return Ok(guess as u64);
        }
        guess = next;
    }
}

/// Meter each word remainder in Euclid's algorithm.
pub(super) fn word_gcd(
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
