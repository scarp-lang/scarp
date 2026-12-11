//! Bounded exact retry for a nonfinite compensated vector sum.
use super::*;

// Binary64 values are integers in units of 2^-1074. With at most
// 2^16 terms, even summing maximum magnitudes needs fewer than
// 2^2114 units. 34 words leave room for sign extension.
const WORDS: usize = 34;
const SIGNIFICAND_MASK: u64 = (1 << 52) - 1;

pub(super) const ADD_WORK: u64 = 10;
pub(super) const FINISH_WORK: u64 = 6 * WORDS as u64;
pub(super) const SNAPSHOT_WORK: u64 = WORDS as u64;

#[derive(Clone)]
pub(super) struct ExactSum {
    bins: [i128; WORDS],
}

impl ExactSum {
    pub(super) fn new() -> Self {
        Self { bins: [0; WORDS] }
    }

    /// Push a finite value. The caller bounds the term count by MAX_VECTOR_LENGTH.
    pub(super) fn add(&mut self, field: FiniteFloat) {
        let bits = field.get().to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let significand = (bits & SIGNIFICAND_MASK) | (u64::from(exponent != 0) << 52);
        let shift = exponent.saturating_sub(1);
        let word = shift / 64;
        let placed = u128::from(significand) << (shift % 64);
        let sign: i128 = if bits >> 63 == 0 { 1 } else { -1 };
        // Each signed bin accumulates at most 2^16 unsigned 64-bit pieces.
        // Deferring carry propagation keeps each new term constant work.
        self.bins[word] += sign * i128::from(placed as u64);
        self.bins[word + 1] += sign * i128::from((placed >> 64) as u64);
    }

    pub(super) fn finish(mut self, span: Span) -> Result<FiniteFloat, Diagnostic> {
        let mut words = [0_u64; WORDS];
        for index in 0..WORDS - 1 {
            words[index] = self.bins[index] as u64;
            self.bins[index + 1] += self.bins[index] >> 64;
        }
        let negative = self.bins[WORDS - 1] < 0;
        words[WORDS - 1] = self.bins[WORDS - 1] as u64;
        if negative {
            let mut carry = true;
            for word in &mut words {
                (*word, carry) = (!*word).overflowing_add(u64::from(carry));
            }
            debug_assert!(!carry);
        }
        let magnitude = round_magnitude(&words);
        finite_number(
            f64::from_bits(magnitude | (u64::from(negative) << 63)),
            span,
        )
    }
}

pub(super) fn evaluate(
    vector: &NumericVector,
    budget: &mut Budget,
    span: Span,
) -> Result<FiniteFloat, Diagnostic> {
    if let Ok(result) = compensated(vector.as_slice().iter().map(|x| Ok(x.get())), span) {
        return finite_number(result, span);
    }
    // Prepay input decomposition and fixed normalization/rounding passes.
    budget.charge(ADD_WORK * vector.len() as u64 + FINISH_WORK, span)?;
    let mut exact = ExactSum::new();
    for &field in vector.as_slice() {
        exact.add(field);
    }
    exact.finish(span)
}

fn round_magnitude(words: &[u64; WORDS]) -> u64 {
    let Some(top) = words.iter().rposition(|&word| word != 0) else {
        return 0;
    };
    let highest = top * 64 + 63 - words[top].leading_zeros() as usize;
    if highest <= 52 {
        // Subnormal and smallest normal: bit encoding already uses
        // 2^-1074 units, and there is no fractional part to discard.
        return words[0];
    }
    let mut shift = highest - 52;
    let slot = shift / 64;
    let offset = shift % 64;
    let mut significand = words[slot] >> offset;
    if offset != 0 {
        significand |= words[slot + 1] << (64 - offset);
    }
    let discarded = shift - 1;
    let halfway_bit = 1_u64 << (discarded % 64);
    let below = words[discarded / 64];
    let sticky =
        below & (halfway_bit - 1) != 0 || words[..discarded / 64].iter().any(|&word| word != 0);
    if below & halfway_bit != 0 && (sticky || significand & 1 != 0) {
        significand += 1;
    }
    if significand == 1 << 53 {
        significand >>= 1;
        shift += 1;
    }
    let exponent = shift + 1;
    if exponent >= 0x7ff {
        f64::INFINITY.to_bits()
    } else {
        ((exponent as u64) << 52) | (significand & SIGNIFICAND_MASK)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maximal_length_keeps_signed_carries_and_cancellation_exact() {
        for sign in [-1.0, 1.0] {
            let large = f64::MAX * sign;
            let small = f64::from_bits(1) * sign;
            let mut cells = vec![large; MAX_VECTOR_LENGTH / 2 - 1];
            cells.extend(std::iter::repeat(-large).take(MAX_VECTOR_LENGTH / 2 - 1));
            cells.extend([0.0, small]);
            let vector = NumericVector::new(&cells).unwrap();
            let result = evaluate(&vector, &mut Budget::new(u64::MAX), Span::default()).unwrap();
            assert_eq!(result.get().to_bits(), small.to_bits());
        }
    }
}
