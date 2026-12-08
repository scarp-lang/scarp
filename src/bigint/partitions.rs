//! Euler's generalized pentagonal recurrence for unordered integer partitions.
use super::*;

impl BigInt {
    pub(crate) fn partitions(n: i64, budget: &mut Budget, span: Span) -> Result<Self, Diagnostic> {
        if n < 0 {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                span,
                "integer partitions require a nonnegative index",
            ));
        }
        if n < 2 {
            return Self::from_integer(1, budget, span);
        }
        // At least one term must be evaluated per row. Reject extreme scalar
        // requests before even trying to size or reserve their history.
        budget.charge(n as u64, span)?;
        let rows = usize::try_from(n)
            .ok()
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| allocation(span))?;
        let history_bytes = rows
            .checked_mul(std::mem::size_of::<Vec<u32>>())
            .ok_or_else(|| allocation(span))?;
        budget.charge_vector_allocation(history_bytes, span)?;
        let mut history = Vec::new();
        history
            .try_reserve_exact(rows)
            .map_err(|_| allocation(span))?;
        let mut one = buffer(1, budget, span)?;
        one.push(1);
        history.push(one);
        for n in 1..rows {
            let mut result = Vec::new();
            let value = |offset: u128| -> &[u32] {
                if offset <= n as u128 {
                    &history[n - offset as usize]
                } else {
                    &[]
                }
            };
            // The signs for consecutive k are +, -, +, ...; each k
            // contributes p(n-k(3k-1)/2) and p(n-k(3k+1)/2).
            // Pair each positive term with the corresponding negative in
            // the next group. Since p is nondecreasing (append a part of
            // size one), every pair and partial total is nonnegative and
            // no accumulator needs more digits than the final answer.
            for k in (1_u128..).step_by(2) {
                let first = pentagonal(k);
                if first > n as u128 {
                    break;
                }
                budget.charge(8, span)?;
                let next = pentagonal(k + 1);
                add_difference(&mut result, value(first), value(next), budget, span)?;
                add_difference(
                    &mut result,
                    value(first + k),
                    value(next + k + 1),
                    budget,
                    span,
                )?;
            }
            budget.check_bigint_digits(digits(&result), span)?;
            history.push(result);
        }
        finish(
            history.pop().expect("last partition count"),
            false,
            budget,
            span,
        )
    }
}

fn pentagonal(k: u128) -> u128 {
    // The loop stops at the first offset exceeding a nonnegative i64.
    // One extra group fits easily in u128 on both 32- and 64-bit targets.
    k * (3 * k - 1) / 2
}

fn ensure_room(
    output: &mut Vec<u32>,
    needed: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    if needed <= output.capacity() {
        return Ok(());
    }
    let bytes = needed
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| allocation(span))?;
    budget.charge_bigint_allocation(bytes, span)?;
    output
        .try_reserve_exact(needed - output.len())
        .map_err(|_| allocation(span))
}

fn add_difference(
    output: &mut Vec<u32>,
    greater: &[u32],
    lesser: &[u32],
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    if greater.is_empty() {
        return Ok(());
    }
    let width = output.len().max(greater.len());
    budget.charge(width as u64 * 5 + 3, span)?;
    ensure_room(output, width, budget, span)?;
    output.resize(width, 0);

    let mut carry = 0_i64;
    let base = BASE as i64;
    for (index, dest) in output.iter_mut().enumerate() {
        let a = i64::from(greater.get(index).copied().unwrap_or(0));
        let b = i64::from(lesser.get(index).copied().unwrap_or(0));
        let column = i64::from(*dest) + a - b + carry;
        carry = if column < 0 {
            *dest = (column + base) as u32;
            -1
        } else if column >= base {
            *dest = (column - base) as u32;
            1
        } else {
            *dest = column as u32;
            0
        };
    }
    debug_assert!(carry >= 0, "the paired difference is nonnegative");
    if carry > 0 {
        ensure_room(
            output,
            width.checked_add(1).ok_or_else(|| allocation(span))?,
            budget,
            span,
        )?;
        output.push(carry as u32);
    }
    normalize(output);
    Ok(())
}
