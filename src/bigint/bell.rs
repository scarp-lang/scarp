//! Exact counts of partitions of a labeled set into nonempty unlabeled blocks.
use super::*;

impl BigInt {
    pub(crate) fn bell(n: i64, budget: &mut Budget, span: Span) -> Result<Self, Diagnostic> {
        if n < 0 {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                span,
                "Bell numbers require a nonnegative set size",
            ));
        }
        if n <= 1 {
            return Self::from_integer(1, budget, span);
        }

        // The rightmost entry in row n-1 is B(n). Stopping there skips an
        // entire row and ensures no temporary can have more digits than B(n).
        let pairs = (n as u128) * ((n - 1) as u128) / 2;
        budget.charge(u64::try_from(pairs).unwrap_or(u64::MAX), span)?;
        let slots = usize::try_from(n).map_err(|_| allocation(span))?;
        let metadata_bytes = slots
            .checked_mul(std::mem::size_of::<Vec<u32>>())
            .ok_or_else(|| allocation(span))?;
        budget.charge_vector_allocation(metadata_bytes, span)?;
        let mut row = Vec::new();
        row.try_reserve_exact(slots).map_err(|_| allocation(span))?;
        let mut first = buffer(1, budget, span)?;
        first.push(1);
        row.push(first);

        while row.len() < slots {
            let previous_last = row.last().expect("nonempty Bell row");
            budget.charge((row.len() as u64) + (previous_last.len() as u64), span)?;
            let mut first = buffer(previous_last.len(), budget, span)?;
            first.extend_from_slice(previous_last);
            row.push(first);
            // Once shifted, destination j holds its previous row's j-1
            // entry. The next column depends only on that value and the
            // freshly updated entry immediately to its left.
            row.rotate_right(1);
            for index in 1..row.len() {
                let (prefix, suffix) = row.split_at_mut(index);
                add_row_cell(&mut suffix[0], &prefix[index - 1], budget, span)?;
            }
        }

        finish(
            row.pop().expect("nonempty final Bell row"),
            false,
            budget,
            span,
        )
    }
}

fn ensure_room(
    limbs: &mut Vec<u32>,
    count: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    if count > limbs.capacity() {
        let bytes = count
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| allocation(span))?;
        budget.charge_bigint_allocation(bytes, span)?;
        limbs
            .try_reserve_exact(count - limbs.len())
            .map_err(|_| allocation(span))?;
    }
    Ok(())
}

fn add_row_cell(
    destination: &mut Vec<u32>,
    previous: &[u32],
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    let width = destination.len().max(previous.len());
    budget.charge((width as u64).saturating_mul(3), span)?;
    ensure_room(destination, width, budget, span)?;
    destination.resize(width, 0);

    let mut carry = 0;
    for (index, digit) in destination.iter_mut().enumerate() {
        let sum = u64::from(*digit) + u64::from(previous.get(index).copied().unwrap_or(0)) + carry;
        *digit = (sum % BASE) as u32;
        carry = sum / BASE;
    }
    if carry != 0 {
        ensure_room(destination, width + 1, budget, span)?;
        destination.push(carry as u32);
    }
    budget.check_bigint_digits(digits(destination), span)
}
