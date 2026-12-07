//! Infinite signed two's-complement bitwise operations on bounded BigInts.
//! Bits are computed with an extra 32-bit guard word, so signed behavior is
//! independent of any fixed-width i64 representation. All buffers and scans
//! charge the existing deterministic work and logical allocation budgets.
use super::*;

#[derive(Clone, Copy)]
pub(crate) enum BitwiseOperation {
    And,
    Or,
    Xor,
}

impl BigInt {
    /// Convert the nonnegative magnitude to little-endian base-2^32 words.
    pub(super) fn magnitude_words(
        &self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Vec<u32>, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        let mut decimal = buffer(self.limbs.len(), budget, span)?;
        decimal.extend_from_slice(&self.limbs);
        let mut words = Vec::new();
        while !decimal.is_empty() {
            budget.charge(decimal.len() as u64 + 2, span)?;
            let mut remainder = 0_u128;
            for digit in decimal.iter_mut().rev() {
                // One scan yields two output words. The remainder is
                // below 2^64, so a full decimal column fits in u128.
                let current = remainder * u128::from(BASE) + u128::from(*digit);
                *digit = (current >> 64) as u32;
                remainder = current & u128::from(u64::MAX);
            }
            normalize(&mut decimal);
            let upper = (remainder >> 32) as u32;
            // A zero high word is interior if a higher group remains.
            let count = if decimal.is_empty() && upper == 0 {
                1
            } else {
                2
            };
            budget.charge_bigint_allocation(count * std::mem::size_of::<u32>(), span)?;
            words
                .try_reserve_exact(count)
                .map_err(|_| allocation(span))?;
            words.push(remainder as u32);
            if count == 2 {
                words.push(upper);
            }
        }
        Ok(words)
    }

    /// Expand a little-endian positive magnitude to signed two's complement.
    fn padded_twos(
        &self,
        mut words: Vec<u32>,
        width: usize,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Vec<u32>, Diagnostic> {
        let more = width
            .checked_sub(words.len())
            .ok_or_else(|| allocation(span))?;
        budget.charge(width as u64, span)?;
        budget.charge_bigint_allocation(
            more.checked_mul(std::mem::size_of::<u32>())
                .ok_or_else(|| allocation(span))?,
            span,
        )?;
        words
            .try_reserve_exact(more)
            .map_err(|_| allocation(span))?;
        words.resize(width, 0);
        if self.negative {
            let mut carry = true;
            for word in &mut words {
                let (digit, next_carry) = (!*word).overflowing_add(u32::from(carry));
                *word = digit;
                carry = next_carry;
            }
        }
        Ok(words)
    }

    /// Decode signed two's-complement words to canonical decimal limbs.
    fn from_twos(mut words: Vec<u32>, budget: &mut Budget, span: Span) -> Result<Self, Diagnostic> {
        budget.charge(words.len() as u64 + 1, span)?;
        let negative = words.last().is_some_and(|word| word & 0x8000_0000 != 0);
        if negative {
            let mut carry = true;
            for word in &mut words {
                let (digit, next_carry) = (!*word).overflowing_add(u32::from(carry));
                *word = digit;
                carry = next_carry;
            }
        }
        while words.last() == Some(&0) {
            words.pop();
        }
        let mut limbs = Vec::new();
        let radix = u128::from(BASE);
        // Work from high words down. The lowest chunk may have just
        // one word; its width determines the exact Horner multiplier.
        for chunk in words.rchunks(2) {
            budget.charge(limbs.len() as u64 + chunk.len() as u64, span)?;
            let power = 1_u128 << (32 * chunk.len());
            let mut carry =
                u128::from(chunk[0]) | (u128::from(chunk.get(1).copied().unwrap_or(0)) << 32);
            for limb in &mut limbs {
                let current = u128::from(*limb) * power + carry;
                *limb = (current % radix) as u32;
                carry = current / radix;
            }
            while carry != 0 {
                budget.charge_bigint_allocation(std::mem::size_of::<u32>(), span)?;
                limbs.try_reserve_exact(1).map_err(|_| allocation(span))?;
                limbs.push((carry % radix) as u32);
                carry /= radix;
            }
        }
        finish(limbs, negative, budget, span)
    }

    pub(crate) fn bitwise(
        &self,
        other: &Self,
        operation: BitwiseOperation,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits().max(other.decimal_digits()), span)?;
        budget.charge(1, span)?;
        if self.is_zero() || other.is_zero() {
            let (zero, rhs) = if self.is_zero() {
                (self, other)
            } else {
                (other, self)
            };
            return Ok(match operation {
                BitwiseOperation::And => zero.clone(),
                BitwiseOperation::Or | BitwiseOperation::Xor => rhs.clone(),
            });
        }
        let is_minus_one = |value: &Self| value.negative && value.limbs.as_slice() == [1];
        if is_minus_one(self) || is_minus_one(other) {
            let (ones, rhs) = if is_minus_one(self) {
                (self, other)
            } else {
                (other, self)
            };
            return match operation {
                BitwiseOperation::And => Ok(rhs.clone()),
                BitwiseOperation::Or => Ok(ones.clone()),
                BitwiseOperation::Xor => rhs.bitwise_not(budget, span),
            };
        }
        // The sign is stored separately, so shared limbs alone are not
        // evidence that two signed operands are equal.
        if self.negative == other.negative && Arc::ptr_eq(&self.limbs, &other.limbs) {
            return match operation {
                BitwiseOperation::Or | BitwiseOperation::And => Ok(self.clone()),
                BitwiseOperation::Xor => finish(Vec::new(), false, budget, span),
            };
        }
        let left = self.magnitude_words(budget, span)?;
        let right = other.magnitude_words(budget, span)?;
        let width = left
            .len()
            .max(right.len())
            .checked_add(1)
            .ok_or_else(|| allocation(span))?;
        let mut left = self.padded_twos(left, width, budget, span)?;
        let right = other.padded_twos(right, width, budget, span)?;
        budget.charge(width as u64, span)?;
        for (lhs, rhs) in left.iter_mut().zip(right) {
            *lhs = match operation {
                BitwiseOperation::And => *lhs & rhs,
                BitwiseOperation::Or => *lhs | rhs,
                BitwiseOperation::Xor => *lhs ^ rhs,
            };
        }
        Self::from_twos(left, budget, span)
    }

    /// Infinite signed bitwise NOT: mathematically -x-1.
    pub(crate) fn bitwise_not(&self, budget: &mut Budget, span: Span) -> Result<Self, Diagnostic> {
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        let minus_one = Self::from_integer(-1, budget, span)?;
        add(&self.negated(), &minus_one, budget, span)
    }

    /// Signed left shift: exact multiplication by 2^count.
    pub(crate) fn shift_left(
        &self,
        count: i64,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        if count < 0 {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                span,
                "bigint shift count must be nonnegative",
            ));
        }
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if count == 0 || self.is_zero() {
            return Ok(self.clone());
        }
        let two = Self::from_integer(2, budget, span)?;
        let multiplier = two.pow(count, budget, span)?;
        multiply(self, &multiplier, budget, span)
    }

    /// Arithmetic right shift: floor(x / 2^count), including negative x.
    pub(crate) fn shift_right(
        &self,
        count: i64,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        if count < 0 {
            return Err(Diagnostic::new(
                DiagnosticKind::NumericDomain,
                span,
                "bigint shift count must be nonnegative",
            ));
        }
        budget.check_bigint_digits(self.decimal_digits(), span)?;
        budget.charge(1, span)?;
        if count == 0 || self.is_zero() {
            return Ok(self.clone());
        }
        // A partial decimal limb division fits one u64 while the carry
        // has at most BASE.leading_zeros() bits.
        if count <= i64::from(BASE.leading_zeros()) {
            return self.shift_right_limb(count as u32, budget, span);
        }
        // Overshifting a signed value is defined by sign extension, without
        // constructing an enormous power of two.
        // A decimal lower limb has fewer than 2^30 states. The top limb
        // gives an inexpensive conservative upper bound on bit length.
        // A proved overshift needs neither a division scan nor scratch.
        // Keep the existing cheap exact path for one- and two-limb values.
        let provably_past_end = if self.limbs.len() > 2 {
            let upper_per_lower_limb = i64::from(u64::BITS - BASE.leading_zeros());
            let upper_top = i64::from(u32::BITS - self.limbs.last().unwrap().leading_zeros());
            let upper = i64::try_from(self.limbs.len() - 1)
                .unwrap_or(i64::MAX)
                .saturating_mul(upper_per_lower_limb)
                .saturating_add(upper_top);
            count >= upper
        } else {
            false
        };
        if provably_past_end || count >= self.bit_length(budget, span)? {
            return Self::from_integer(if self.negative { -1 } else { 0 }, budget, span);
        }
        let two = Self::from_integer(2, budget, span)?;
        let divisor = two.pow(count, budget, span)?;
        let (quotient, remainder) = divmod(self, &divisor, budget, span)?;
        if self.negative && !remainder.is_zero() {
            let minus_one = Self::from_integer(-1, budget, span)?;
            add(&quotient, &minus_one, budget, span)
        } else {
            Ok(quotient)
        }
    }

    fn shift_right_limb(
        &self,
        count: u32,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        let divisor = 1_u64 << count;
        let mask = divisor - 1;
        let len = self.limbs.len();
        budget.charge((len as u64).saturating_mul(3), span)?;
        if len <= 2 {
            let magnitude = self.magnitude_u64().expect("two decimal limbs fit u64");
            let rounded = self.negative && magnitude & mask != 0;
            return Self::from_word_magnitude(
                (magnitude >> count) + u64::from(rounded),
                self.negative,
                budget,
                span,
            );
        }
        // divisor < BASE^2. Inspect the leading limbs to reserve just
        // the quotient's actual length, never a full operand copy.
        let top = u64::from(self.limbs[len - 1]);
        let top_pair = top * BASE + u64::from(self.limbs[len - 2]);
        let skip = if top >= divisor {
            0
        } else if top_pair >= divisor {
            1
        } else {
            2
        };
        let out_len = len - skip;
        let mut result = buffer(out_len, budget, span)?;
        result.resize(out_len, 0);
        let mut remainder = 0;
        for (i, &limb) in self.limbs.iter().enumerate().rev() {
            let wide = remainder * BASE + u64::from(limb);
            if i < out_len {
                result[i] = (wide >> count) as u32;
            }
            remainder = wide & mask;
        }
        // Floor(-m/d) = -(floor(m/d) + 1) unless m is divisible
        // by d. Carry within the output buffer instead of materializing
        // a second BigInt. Only reserve a new limb if rounding grows it.
        if self.negative && remainder != 0 {
            let mut carry = 1;
            for limb in &mut result {
                let next = u64::from(*limb) + carry;
                *limb = (next % BASE) as u32;
                carry = next / BASE;
                if carry == 0 {
                    break;
                }
            }
            if carry != 0 {
                budget.charge_bigint_allocation(std::mem::size_of::<u32>(), span)?;
                result.try_reserve_exact(1).map_err(|_| allocation(span))?;
                result.push(1);
            }
        }
        finish(result, self.negative, budget, span)
    }
}
