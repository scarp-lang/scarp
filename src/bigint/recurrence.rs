//! Exact second-order linear recurrences modulo a positive BigInt.
//! No modular inverses or unreduced recurrence terms are needed.
use super::{
    modular::{add_canonical_residues, modular_power, word_residue, ModularExponent},
    *,
};

impl BigInt {
    /// Return (F(n), F(n+1)) modulo m for F(k+2) = a*F(k+1) + b*F(k).
    pub(crate) fn recurrence2_mod(
        values: [&Self; 6],
        budget: &mut Budget,
        span: Span,
        sites: [Span; 6],
    ) -> Result<(Self, Self), Diagnostic> {
        let [n, f0, f1, a, b, m] = values;
        if n.is_negative() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                sites[0],
                "bigint_recurrence2_mod requires a nonnegative index",
            ));
        }
        if m.is_negative() || m.is_zero() {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                sites[5],
                "bigint_recurrence2_mod requires a positive modulus",
            ));
        }
        for (value, site) in values.into_iter().zip(sites) {
            budget.check_bigint_digits(value.decimal_digits(), site)?;
        }
        budget.charge(6, span)?;
        if m.limbs.as_slice() == [1] || (f0.is_zero() && f1.is_zero()) {
            let zero = Self::from_integer(0, budget, span)?;
            return Ok((zero.clone(), zero));
        }
        let exponent = |budget: &mut Budget| {
            budget.charge(n.limbs.len().min(5) as u64, sites[0])?;
            Ok(n.magnitude_as_u128()
                .map_or(ModularExponent::Limbs(&n.limbs), ModularExponent::Small))
        };
        if let Some(m) = (m.limbs.len() <= 3).then(|| m.magnitude_u64()).flatten() {
            let seeds = [
                word_residue(f0, m, budget, sites[1])?,
                word_residue(f1, m, budget, sites[2])?,
            ];
            let [first, next] = if n.is_zero() || seeds == [0, 0] {
                seeds
            } else {
                let a = word_residue(a, m, budget, sites[3])?;
                let b = word_residue(b, m, budget, sites[4])?;
                consecutive(&WordRing(m), seeds, [a, b], exponent(budget)?, budget, span)?
            };
            let first_value = Self::from_word_magnitude(first, false, budget, span)?;
            let next_value = if first == next {
                first_value.clone()
            } else {
                Self::from_word_magnitude(next, false, budget, span)?
            };
            return Ok((first_value, next_value));
        }

        let f0 = Self::modular_remainder(f0, m, budget, sites[1])?;
        let f1 = Self::modular_remainder(f1, m, budget, sites[2])?;
        if n.is_zero() || (f0.is_zero() && f1.is_zero()) {
            return Ok((f0, f1));
        }
        let a = Self::modular_remainder(a, m, budget, sites[3])?;
        let b = Self::modular_remainder(b, m, budget, sites[4])?;
        let [first, next] = consecutive(
            &BigRing(m),
            [f0, f1],
            [a, b],
            exponent(budget)?,
            budget,
            span,
        )?;
        Ok((first, next))
    }
}

trait ResidueRing {
    type Value: Clone;

    fn zero_one(&self, budget: &mut Budget, span: Span) -> Result<[Self::Value; 2], Diagnostic>;

    fn add(
        &self,
        a: &Self::Value,
        b: &Self::Value,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self::Value, Diagnostic>;

    fn mul(
        &self,
        a: &Self::Value,
        b: &Self::Value,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self::Value, Diagnostic>;
}

struct WordRing(u64);

impl ResidueRing for WordRing {
    type Value = u64;

    fn zero_one(&self, _: &mut Budget, _: Span) -> Result<[u64; 2], Diagnostic> {
        Ok([0, 1])
    }

    fn add(&self, a: &u64, b: &u64, budget: &mut Budget, span: Span) -> Result<u64, Diagnostic> {
        budget.charge(2, span)?;
        Ok(((u128::from(*a) + u128::from(*b)) % u128::from(self.0)) as u64)
    }

    fn mul(&self, a: &u64, b: &u64, budget: &mut Budget, span: Span) -> Result<u64, Diagnostic> {
        budget.charge(2, span)?;
        Ok(((u128::from(*a) * u128::from(*b)) % u128::from(self.0)) as u64)
    }
}

struct BigRing<'a>(&'a BigInt);

impl ResidueRing for BigRing<'_> {
    type Value = BigInt;

    fn zero_one(&self, budget: &mut Budget, span: Span) -> Result<[BigInt; 2], Diagnostic> {
        Ok([
            BigInt::from_integer(0, budget, span)?,
            BigInt::from_integer(1, budget, span)?,
        ])
    }

    fn add(
        &self,
        a: &BigInt,
        b: &BigInt,
        budget: &mut Budget,
        span: Span,
    ) -> Result<BigInt, Diagnostic> {
        add_canonical_residues(a, b, self.0, budget, span)
    }

    fn mul(
        &self,
        a: &BigInt,
        b: &BigInt,
        budget: &mut Budget,
        span: Span,
    ) -> Result<BigInt, Diagnostic> {
        budget.charge(1, span)?;
        if a.is_zero() || b.is_zero() {
            return Ok(if a.is_zero() { a.clone() } else { b.clone() });
        }
        if a.limbs.as_slice() == [1] {
            return Ok(b.clone());
        }
        if b.limbs.as_slice() == [1] {
            return Ok(a.clone());
        }
        // Unlike exact multiply then remainder, this maintains the
        // modulus's digit cap even when the full product would not fit.
        a.multiply_mod(b, self.0, budget, span, [span; 3])
    }
}

fn consecutive<R: ResidueRing>(
    ring: &R,
    [f0, f1]: [R::Value; 2],
    [a, b]: [R::Value; 2],
    exponent: ModularExponent<'_>,
    budget: &mut Budget,
    span: Span,
) -> Result<[R::Value; 2], Diagnostic> {
    // Work in the quotient ring x² = a*x + b. For x^n ≡ u + v*x,
    // F(n) = u*F(0) + v*F(1). This is a two-residue alternative
    // to storing and composing a four-entry companion matrix.
    let [u, v] = modular_power(
        ring.zero_one(budget, span)?,
        exponent,
        budget,
        span,
        |left, right, budget| {
            let [l0, l1] = left;
            let [r0, r1] = right;
            let c0 = ring.mul(l0, r0, budget, span)?;
            let c2 = ring.mul(l1, r1, budget, span)?;
            let cross_a = ring.mul(l0, r1, budget, span)?;
            let cross_b = if std::ptr::eq(left, right) {
                cross_a.clone()
            } else {
                ring.mul(l1, r0, budget, span)?
            };
            let c1 = ring.add(&cross_a, &cross_b, budget, span)?;
            let shift0 = ring.mul(&c2, &b, budget, span)?;
            let shift1 = ring.mul(&c2, &a, budget, span)?;
            Ok([
                ring.add(&c0, &shift0, budget, span)?,
                ring.add(&c1, &shift1, budget, span)?,
            ])
        },
    )?;
    let apply = |p: &R::Value, q: &R::Value, budget: &mut Budget| {
        let left = ring.mul(p, &f0, budget, span)?;
        let right = ring.mul(q, &f1, budget, span)?;
        ring.add(&left, &right, budget, span)
    };
    let current = apply(&u, &v, budget)?;
    // Multiply the final polynomial by x once, rather than incrementing
    // or traversing the potentially arbitrary-width index again.
    let next_constant = ring.mul(&v, &b, budget, span)?;
    let step = ring.mul(&v, &a, budget, span)?;
    let next_linear = ring.add(&u, &step, budget, span)?;
    Ok([current, apply(&next_constant, &next_linear, budget)?])
}
