//! Exact bounded set-partition counts S(n,k), with one mutable row.
use super::*;

impl BigInt {
    pub(crate) fn stirling_second(
        n: i64,
        k: i64,
        budget: &mut Budget,
        span: Span,
        [n_span, k_span]: [Span; 2],
    ) -> Result<Self, Diagnostic> {
        if n < 0 {
            return Err(domain(n_span, "Stirling numbers require nonnegative n"));
        }
        if k < 0 || k > n {
            return Err(domain(k_span, "Stirling numbers require 0 <= k <= n"));
        }
        if k == 0 {
            return Self::from_integer(i64::from(n == 0), budget, span);
        }
        if k == 1 || k == n {
            return Self::from_integer(1, budget, span);
        }
        if n - k == 1 {
            // Exactly one pair; cancel two on one factor before growing.
            let (a, b) = if n % 2 == 0 {
                (n / 2, n - 1)
            } else {
                (n, (n - 1) / 2)
            };
            let a = Self::from_integer(a, budget, span)?;
            let b = Self::from_integer(b, budget, span)?;
            return multiply(&a, &b, budget, span);
        }
        let n = n as u64;
        let k = k as u64;
        let distance = n - k;

        // Fix k distinct representatives. Each remaining element may
        // independently join one of the first two representative blocks.
        // Thus S(n,k) >= 2^(n-k), and log10(2) > 3/10.
        let lower = u128::from(distance) * 3 / 10 + 1;
        let lower = usize::try_from(lower).unwrap_or(usize::MAX);
        budget.check_bigint_digits(lower, span)?;
        budget.check_bigint_allocation(
            lower
                .div_ceil(9)
                .checked_mul(std::mem::size_of::<u32>())
                .ok_or_else(|| allocation(span))?,
            span,
        )?;

        let diagonal = distance < k;
        let last = if diagonal { distance } else { k };
        let width = usize::try_from(last + 1).map_err(|_| allocation(span))?;
        // At least one transition per row; fail early even if a huge
        // n with small distance has a relatively short result.
        budget.charge(n, span)?;
        let metadata = width
            .checked_mul(std::mem::size_of::<Vec<u32>>())
            .ok_or_else(|| allocation(span))?;
        budget.charge_vector_allocation(metadata, span)?;
        let mut row = Vec::new();
        row.try_reserve_exact(width).map_err(|_| allocation(span))?;
        row.resize_with(width, Vec::new);
        row[0] = buffer(1, budget, span)?;
        row[0].push(1);

        for i in 1..=n {
            // Ignore states off any path to (n,k). Every retained state
            // contributes positively (if nonzero), so no required
            // intermediate can have more digits than the target.
            let (first, high) = if diagonal {
                (i.saturating_sub(k).max(1), (i - 1).min(last))
            } else {
                (k.saturating_sub(n - i).max(1), i.min(last))
            };
            for pos in (first..=high).rev() {
                let (items, slot) = row.split_at_mut(pos as usize);
                let prev = &items[pos as usize - 1];
                // S(i,j)=j*S(i-1,j)+S(i-1,j-1).
                // For diagonal distance d=i-j, the two coefficients
                // swap roles: T(i,d)=T(i-1,d)+(i-d)*T(i-1,d-1).
                let (current_factor, earlier_factor) =
                    if diagonal { (1, i - pos) } else { (pos, 1) };
                step(
                    &mut slot[0],
                    prev,
                    current_factor,
                    earlier_factor,
                    budget,
                    span,
                )?;
                budget.check_bigint_digits(digits(&slot[0]), span)?;
            }
            if !diagonal && i == 1 {
                row[0].clear();
            }
        }
        finish(row.pop().expect("last coordinate"), false, budget, span)
    }
}

fn domain(span: Span, message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::NumericDomain, span, message)
}

fn ensure_capacity(
    limbs: &mut Vec<u32>,
    needed: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    if needed <= limbs.capacity() {
        return Ok(());
    }
    let growth = limbs.capacity().saturating_mul(2).max(needed);
    let bytes = |n: usize| n.checked_mul(std::mem::size_of::<u32>());
    let chosen =
        if bytes(growth).is_some_and(|size| budget.check_bigint_allocation(size, span).is_ok()) {
            growth
        } else {
            needed
        };
    budget.charge_bigint_allocation(bytes(chosen).ok_or_else(|| allocation(span))?, span)?;
    limbs
        .try_reserve_exact(chosen - limbs.len())
        .map_err(|_| allocation(span))
}

fn step(
    current: &mut Vec<u32>,
    previous: &[u32],
    current_factor: u64,
    earlier_factor: u64,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    let length = current.len().max(previous.len());
    budget.charge(length as u64 * 4 + 4, span)?;
    ensure_capacity(current, length, budget, span)?;
    current.resize(length, 0);
    let (a, b) = (u128::from(current_factor), u128::from(earlier_factor));
    let base = u128::from(BASE);
    let mut carry = 0_u128;
    for (index, dest) in current.iter_mut().enumerate() {
        let prior = previous.get(index).copied().unwrap_or_default();
        // Decimal limbs are below 2^30 and coefficients below 2^63.
        let sum = u128::from(*dest) * a + u128::from(prior) * b + carry;
        *dest = (sum % base) as u32;
        carry = sum / base;
    }
    let mut extra = [0; 3];
    let mut count = 0;
    while carry != 0 {
        extra[count] = (carry % base) as u32;
        count += 1;
        carry /= base;
    }
    let needed = length.checked_add(count).ok_or_else(|| allocation(span))?;
    ensure_capacity(current, needed, budget, span)?;
    current.extend_from_slice(&extra[..count]);
    Ok(())
}
