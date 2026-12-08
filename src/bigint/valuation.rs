//! Exact factor valuations without factorizing either integer.
use super::{utilities::bounded_product, *};

impl BigInt {
    /// Largest e such that factor^e divides |self|. The positive factor
    /// may be composite; zero has no finite valuation.
    pub(crate) fn factor_valuation(
        &self,
        factor: &Self,
        budget: &mut Budget,
        span: Span,
        value_span: Span,
        factor_span: Span,
    ) -> Result<i64, Diagnostic> {
        if self.is_zero() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                value_span,
                "bigint_factor_valuation requires a nonzero value",
            ));
        }
        if factor.is_negative() || factor.is_zero() || factor.limbs.as_slice() == [1] {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                factor_span,
                "bigint_factor_valuation requires a factor greater than one",
            ));
        }
        budget.check_bigint_digits(self.decimal_digits(), value_span)?;
        budget.check_bigint_digits(factor.decimal_digits(), factor_span)?;
        budget.charge(1, span)?;

        // Decimal trailing zeros already have a streaming implementation.
        if factor.limbs.as_slice() == [10] {
            return self.trailing_zeros(budget, span);
        }

        let mut value = self.absolute();
        budget.charge(value.limbs.len().max(factor.limbs.len()) as u64, span)?;
        match magnitude_cmp(&value.limbs, &factor.limbs) {
            Ordering::Less => return Ok(0),
            Ordering::Equal => return Ok(1),
            Ordering::Greater => {}
        }
        if let Some(value) = value.magnitude_u128() {
            // The magnitude comparison above ensures the smaller factor fits.
            return word_factor_valuation(
                value,
                factor.magnitude_u128().expect("smaller magnitude fits"),
                budget,
                span,
            );
        }

        // For d decimal digits, value < 10^d < 2^(4d). Because factor >= 2,
        // the exponent is below 4 * MAX_BIGINT_DIGITS, so 33 entries are
        // sufficient on both supported digit ceilings. Stack slots hold
        // shared handles; all actual limb allocation is charged by BigInt.
        const LEVELS: usize = 33;
        let mut powers: [Option<BigInt>; LEVELS] = std::array::from_fn(|_| None);
        let mut level = 0;
        let mut exponent = 0;
        let mut power = factor.clone();

        // Extract blocks of size 1, 2, 4, ... until the first block no
        // longer divides the current quotient. Each successful division
        // reduces the remaining valuation by that block size.
        while let Some(quotient) = exact_factor_quotient(&value, &power, budget, span)? {
            value = quotient;
            exponent += 1_i64 << level;
            let next = bounded_product(&power, &power, &value, budget, span)?;
            powers[level] = Some(power);
            level += 1;
            let Some(next) = next else {
                break;
            };
            power = next;
        }

        // The remaining valuation is below the next block size. Resolve
        // its binary digits from largest to smallest without factoring.
        for (level, power) in powers[..level].iter().enumerate().rev() {
            if let Some(quotient) = exact_factor_quotient(
                &value,
                power.as_ref().expect("recorded power"),
                budget,
                span,
            )? {
                value = quotient;
                exponent += 1_i64 << level;
            }
        }
        Ok(exponent)
    }
}

fn exact_factor_quotient(
    value: &BigInt,
    power: &BigInt,
    budget: &mut Budget,
    span: Span,
) -> Result<Option<BigInt>, Diagnostic> {
    budget.charge(value.limbs.len().max(power.limbs.len()) as u64, span)?;
    match magnitude_cmp(&value.limbs, &power.limbs) {
        Ordering::Less => Ok(None),
        Ordering::Equal => BigInt::from_integer(1, budget, span).map(Some),
        Ordering::Greater => {
            let (quotient, remainder) = divmod(value, power, budget, span)?;
            Ok(remainder.is_zero().then_some(quotient))
        }
    }
}

fn word_factor_valuation(
    mut value: u128,
    factor: u128,
    budget: &mut Budget,
    span: Span,
) -> Result<i64, Diagnostic> {
    let mut exponent = 0;
    loop {
        budget.charge(2, span)?;
        if value % factor != 0 {
            return Ok(exponent);
        }
        value /= factor;
        exponent += 1;
    }
}
