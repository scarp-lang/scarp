//! Exact integer logarithm and its fitting power, without floating point.
use super::{utilities::bounded_product, *};

impl BigInt {
    /// Return (e, base^e), where base^e <= x < base^(e+1).
    pub(crate) fn log_split(
        x: &Self,
        base: &Self,
        budget: &mut Budget,
        span: Span,
        [x_span, base_span]: [Span; 2],
    ) -> Result<(Self, Self), Diagnostic> {
        if x.is_zero() || x.is_negative() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                x_span,
                "bigint_log_split requires a positive value",
            ));
        }
        if base.is_zero() || base.is_negative() || base.limbs.as_slice() == [1] {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                base_span,
                "bigint_log_split requires a base of at least two",
            ));
        }
        budget.check_bigint_digits(x.decimal_digits(), x_span)?;
        budget.check_bigint_digits(base.decimal_digits(), base_span)?;
        budget.charge(x.limbs.len().max(base.limbs.len()) as u64, span)?;
        match x.cmp(base) {
            Ordering::Less => {
                return Ok((
                    Self::from_integer(0, budget, span)?,
                    Self::from_integer(1, budget, span)?,
                ));
            }
            Ordering::Equal => {
                return Ok((Self::from_integer(1, budget, span)?, x.clone()));
            }
            Ordering::Greater => {}
        }

        if base.limbs.as_slice() == [10] {
            let exponent = x.decimal_digits() - 1;
            let shift = exponent / 9;
            let width = shift + 1;
            budget.charge(width as u64, span)?;
            let mut limbs = buffer(width, budget, span)?;
            limbs.resize(width, 0);
            limbs[shift] = 10_u32.pow((exponent % 9) as u32);
            return Ok((
                Self::from_word_magnitude(exponent as u64, false, budget, span)?,
                finish(limbs, false, budget, span)?,
            ));
        }

        budget.charge(10, span)?;
        if let (Some(x), Some(base)) = (x.magnitude_as_u128(), base.magnitude_as_u128()) {
            let (exponent, power) = if base.is_power_of_two() {
                let bits_per_digit = base.trailing_zeros();
                let exponent = (u128::BITS - 1 - x.leading_zeros()) / bits_per_digit;
                (u64::from(exponent), 1_u128 << (exponent * bits_per_digit))
            } else {
                fitting_power(base, budget, span, |a, b, budget| {
                    budget.charge(2, span)?;
                    Ok(a.checked_mul(*b).filter(|&p| p <= x))
                })?
            };
            return Ok((
                Self::from_word_magnitude(exponent, false, budget, span)?,
                Self::from_u128_magnitude(power, budget, span)?,
            ));
        }

        let (exponent, power) = fitting_power(base.clone(), budget, span, |a, b, budget| {
            bounded_product(a, b, x, budget, span)
        })?;
        Ok((
            Self::from_word_magnitude(exponent, false, budget, span)?,
            power,
        ))
    }
}

/// Once base <= x, build b^(1), b^(2), b^(4), ... until the next square
/// exceeds x. The exponent is below 4 * MAX_BIGINT_DIGITS, so it fits u64
/// and the table cannot fill. Retain powers once so every lower exponent
/// bit needs at most one bounded product instead of re-exponentiating.
fn fitting_power<T>(
    base: T,
    budget: &mut Budget,
    span: Span,
    mut product: impl FnMut(&T, &T, &mut Budget) -> Result<Option<T>, Diagnostic>,
) -> Result<(u64, T), Diagnostic> {
    let mut powers: [Option<T>; u64::BITS as usize] = std::array::from_fn(|_| None);
    powers[0] = Some(base);
    let mut top = 0;
    loop {
        budget.charge(1, span)?;
        let current = powers[top].as_ref().expect("initialized power");
        let Some(squared) = product(current, current, budget)? else {
            break;
        };
        top += 1;
        powers[top] = Some(squared);
    }
    let mut exponent = 1_u64 << top;
    let mut power = powers[top].take().expect("highest fitting power");
    // Feasible exponents form an initial interval, so selecting each bit
    // from high to low produces its maximum member.
    for (bit, next) in powers.into_iter().enumerate().take(top).rev() {
        budget.charge(1, span)?;
        if let Some(fits) = product(&power, &next.expect("initialized lower power"), budget)? {
            exponent += 1_u64 << bit;
            power = fits;
        }
    }
    Ok((exponent, power))
}
