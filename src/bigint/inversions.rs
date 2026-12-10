//! Exact coefficients of `[1]_q [2]_q ... [n]_q` (permutation inversions).
use super::*;

struct Row {
    first: u128,
    values: Vec<BigInt>,
}

impl Row {
    fn get(&self, index: u128) -> Option<&BigInt> {
        let relative = usize::try_from(index.checked_sub(self.first)?).ok()?;
        self.values.get(relative)
    }

    fn last(&self) -> u128 {
        self.first + (self.values.len() - 1) as u128
    }
}

fn pairs(n: u64) -> u128 {
    u128::from(n) * u128::from(n.saturating_sub(1)) / 2
}

impl BigInt {
    pub(crate) fn inversion_count(
        n: i64,
        k: i64,
        budget: &mut Budget,
        span: Span,
        [n_span, k_span]: [Span; 2],
    ) -> Result<Self, Diagnostic> {
        let n = u64::try_from(n).map_err(|_| {
            Diagnostic::new(
                DiagnosticKind::NumericDomain,
                n_span,
                "inversion count requires a nonnegative permutation size",
            )
        })?;
        let requested = u128::try_from(k).map_err(|_| {
            Diagnostic::new(
                DiagnosticKind::NumericDomain,
                k_span,
                "inversion count requires a nonnegative inversion index",
            )
        })?;
        let degree = pairs(n);
        if requested > degree {
            return Self::from_integer(0, budget, span);
        }
        // Reversal pairs permutations with complementary inversion counts.
        let target = requested.min(degree - requested);
        match target {
            0 => return Self::from_integer(1, budget, span),
            1 => return Self::from_integer((n - 1) as i64, budget, span),
            _ => {}
        }
        // Every remaining row costs work, even if only one cell is reachable.
        budget.charge(n, span)?;
        let width = usize::try_from(target + 1).map_err(|_| allocation(span))?;
        let mut previous = Row {
            first: 0,
            values: crate::numeric::buffer(width, budget, span)?,
        };
        let mut next = Row {
            first: 0,
            values: crate::numeric::buffer(width, budget, span)?,
        };
        let zero = Self::from_integer(0, budget, span)?;
        previous.values.push(Self::from_integer(1, budget, span)?);
        for size in 1..=n {
            let limit = pairs(size);
            let first = target.saturating_sub(degree - limit);
            let last = target.min(limit);
            next.first = first;
            next.values.clear();
            budget.charge(
                u64::try_from(last - first + 1).map_err(|_| allocation(span))?,
                span,
            )?;

            // Inserting the largest element creates any inversion increment
            // in 0..size. Keep only coefficients that can still reach target.
            // Each retained coefficient injects into the final count, so
            // intermediate widening cannot exceed the final decimal digits.
            let mut window = zero.clone();
            let low = first
                .saturating_sub(u128::from(size - 1))
                .max(previous.first);
            let high = first.min(previous.last());
            for index in low..=high {
                window = add(
                    &window,
                    previous.get(index).expect("window in prior row"),
                    budget,
                    span,
                )?;
            }
            next.values.push(window.clone());
            for index in first + 1..=last {
                if let Some(outgoing) = index
                    .checked_sub(u128::from(size))
                    .and_then(|p| previous.get(p))
                {
                    // Subtract the old term before adding the new to avoid
                    // imposing a digit limit on a temporary wider window.
                    window = add(&window, &outgoing.negated(), budget, span)?;
                }
                if let Some(incoming) = previous.get(index) {
                    window = add(&window, incoming, budget, span)?;
                }
                next.values.push(window.clone());
            }
            std::mem::swap(&mut previous, &mut next);
        }
        Ok(previous.values.pop().expect("target survives final row"))
    }
}
