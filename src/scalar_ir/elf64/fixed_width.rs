//! Checked arithmetic over sign- or zero-extended private stack lanes.

use super::{
    invalid, BinaryOperator, Code, Condition, Diagnostic, IntegerWidth, NativeProfile, Span, Unary,
};
use crate::native_object::{
    CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_FIXED_INTEGER_CONVERSION,
    CHECKED_KERNEL_INTEGER_OVERFLOW,
};

impl Code {
    pub(super) fn compact_fixed_lanes(&self) -> bool {
        self.metered && self.profile == NativeProfile::Scalar
    }

    /// All signed values are sign-extended and unsigned values zero-extended.
    pub(super) fn normalize_width(&mut self, width: IntegerWidth) -> Result<(), Diagnostic> {
        if self.compact_fixed_lanes() {
            // MOVSX/MOVZX and the implicit 32-bit zero extension replace
            // both shifts. These moves do not clobber arithmetic flags;
            // checked consumers still perform their original explicit CMP.
            let mov: &[u8] = match (width.bits, width.signed) {
                (8, true) => &[0x48, 0x0f, 0xbe, 0xc0],  // movsx rax, al
                (8, false) => &[0x0f, 0xb6, 0xc0],       // movzx eax, al
                (16, true) => &[0x48, 0x0f, 0xbf, 0xc0], // movsx rax, ax
                (16, false) => &[0x0f, 0xb7, 0xc0],      // movzx eax, ax
                (32, true) => &[0x48, 0x63, 0xc0],       // movsxd rax, eax
                (32, false) => &[0x89, 0xc0],            // mov eax, eax
                (64, _) => return Ok(()),
                _ => return Err(invalid(Span::default())),
            };
            return self.push(mov);
        }
        let shift = 64 - width.bits;
        if shift != 0 {
            self.push(&[0x48, 0xc1, 0xe0, shift])?; // shl rax, shift
            let mod_rm = if width.signed { 0xf8 } else { 0xe8 };
            self.push(&[0x48, 0xc1, mod_rm, shift])?;
        }
        Ok(())
    }

    fn check_width(
        &mut self,
        width: IntegerWidth,
        status: u32,
        span: Span,
    ) -> Result<(), Diagnostic> {
        if width.bits != 64 {
            let span_id = self.record_failure_span(span)?;
            self.move_register(1, 0)?;
            self.normalize_width(width)?;
            self.push(&[0x48, 0x39, 0xc8])?; // cmp rax, rcx
            self.branch_to_failure(Condition::NotEqual, status, span_id)?;
        }
        Ok(())
    }

    pub(super) fn fixed_cast(
        &mut self,
        from: IntegerWidth,
        to: IntegerWidth,
        span: Span,
    ) -> Result<(), Diagnostic> {
        if from.signed != to.signed {
            // The high sign bit denotes a negative signed operand or an
            // unsigned 64-bit value above the largest signed 64-bit value.
            let span_id = self.record_failure_span(span)?;
            self.push(&[0x48, 0x85, 0xc0])?;
            self.branch_to_failure(
                Condition::Sign,
                CHECKED_KERNEL_FIXED_INTEGER_CONVERSION,
                span_id,
            )?;
        }
        self.check_width(to, CHECKED_KERNEL_FIXED_INTEGER_CONVERSION, span)
    }

    pub(super) fn fixed_unary(
        &mut self,
        operation: Unary,
        width: IntegerWidth,
        span: Span,
    ) -> Result<(), Diagnostic> {
        match operation {
            Unary::BitNot => {
                if self.compact_fixed_lanes() {
                    // Complementing a sign-extended value preserves sign
                    // extension. Complement an unsigned lane only at its
                    // width so its canonical upper zero bits are untouched.
                    let instruction: &[u8] = match (width.signed, width.bits) {
                        (false, 8) => &[0xf6, 0xd0],
                        (false, 16) => &[0x66, 0xf7, 0xd0],
                        (false, 32) => &[0xf7, 0xd0],
                        _ => &[0x48, 0xf7, 0xd0],
                    };
                    return self.push(instruction);
                }
                self.push(&[0x48, 0xf7, 0xd0])?;
                self.normalize_width(width)
            }
            Unary::Negate if width.signed => {
                self.push(&[0x48, 0xf7, 0xd8])?;
                if self.compact_fixed_lanes() && width.bits <= 32 {
                    // The negated canonical lane cannot reach i64::MIN.
                    self.record_failure_span(span)?;
                } else {
                    self.guard_overflow(span)?;
                }
                self.check_width(width, CHECKED_KERNEL_INTEGER_OVERFLOW, span)
            }
            Unary::Negate => {
                let span_id = self.record_failure_span(span)?;
                self.push(&[0x48, 0x85, 0xc0])?;
                self.branch_to_failure(
                    Condition::NotEqual,
                    CHECKED_KERNEL_INTEGER_OVERFLOW,
                    span_id,
                )
            }
            Unary::Not => Err(invalid(span)),
        }
    }

    fn compact_subword_shift(
        &mut self,
        op: BinaryOperator,
        width: IntegerWidth,
        span: Span,
    ) -> Result<(), Diagnostic> {
        use BinaryOperator::*;
        let mod_rm = match op {
            ShiftLeft => 0xe0,
            ShiftRight if width.signed => 0xf8,
            ShiftRight | UnsignedRight => 0xe8,
            _ => return Err(invalid(span)),
        };
        self.guard_shift_count(width.bits - 1, span)?;
        if op == ShiftRight && width.signed {
            // Arithmetic right shift extends the already canonical sign
            // all the way through RAX, including a shift of zero.
            return self.push(&[0x48, 0xd3, mod_rm]);
        }

        // The actual-width opcode discards shifted-out bits for left
        // shifts and cannot bring the sign extension into a logical right
        // shift. Unsigned incoming upper bits are already zero, and EAX
        // writes themselves zero-extend at width 32.
        match width.bits {
            8 => self.push(&[0xd2, mod_rm])?,
            16 => self.push(&[0x66, 0xd3, mod_rm])?,
            32 => self.push(&[0xd3, mod_rm])?,
            _ => return Err(invalid(span)),
        }
        if width.signed {
            // In particular, a zero-count logical right shift must
            // preserve negative values rather than zero-extend them.
            self.normalize_width(width)?;
        }
        Ok(())
    }

    pub(super) fn fixed_binary(
        &mut self,
        op: BinaryOperator,
        width: IntegerWidth,
        span: Span,
    ) -> Result<(), Diagnostic> {
        use BinaryOperator::*;
        if op.is_comparison() {
            return self.compare(op, width.signed, span);
        }
        match op {
            BitAnd | BitOr | BitXor => self.binary(op, true, span),
            ShiftLeft | ShiftRight | UnsignedRight => {
                if self.compact_fixed_lanes()
                    && width.bits < 64
                    && !(width.bits == 16 && width.signed && op == ShiftLeft)
                {
                    return self.compact_subword_shift(op, width, span);
                }
                if op == UnsignedRight {
                    self.normalize_width(IntegerWidth {
                        signed: false,
                        ..width
                    })?;
                }
                let mod_rm = match op {
                    ShiftLeft => 0xe0,
                    ShiftRight if width.signed => 0xf8,
                    _ => 0xe8,
                };
                self.shift(mod_rm, width.bits - 1, span)?;
                self.normalize_width(width)
            }
            Divide | Remainder if width.signed => {
                let minimum = i64::MIN >> (64 - width.bits);
                self.signed_division(op == Remainder, minimum, span)
            }
            Divide | Remainder => {
                let span_id = self.record_failure_span(span)?;
                let narrow = self.compact_fixed_lanes() && width.bits <= 32;
                if narrow {
                    self.push(&[0x85, 0xc9])?; // test ecx, ecx
                } else {
                    self.push(&[0x48, 0x85, 0xc9])?; // test rcx, rcx
                }
                self.branch_to_failure(Condition::Equal, CHECKED_KERNEL_DIVISION_BY_ZERO, span_id)?;
                if narrow {
                    // Canonical operands fit u32 and division by a nonzero
                    // integer cannot grow the quotient. EAX/EDX writes
                    // zero-extend, so no additional normalization is needed.
                    self.push(&[0x31, 0xd2, 0xf7, 0xf1])?; // xor edx, edx; div ecx
                    if op == Remainder {
                        self.push(&[0x89, 0xd0])?; // mov eax, edx
                    }
                } else {
                    self.push(&[0x31, 0xd2, 0x48, 0xf7, 0xf1])?; // xor edx, edx; div rcx
                    if op == Remainder {
                        self.move_register(0, 2)?;
                    }
                }
                Ok(())
            }
            Add | Subtract | Multiply => {
                let narrow = self.compact_fixed_lanes() && width.bits <= 32;
                if narrow && (width.signed || op != Subtract) {
                    // Add/subtract of canonical signed lanes and their
                    // products fit i64. Unsigned sums and products fit u64;
                    // IMUL's low word is identical to MUL's regardless of
                    // signed interpretation. The destination-width check
                    // remains the only reachable overflow path.
                    let instruction: &[u8] = match op {
                        Add => &[0x48, 0x01, 0xc8],
                        Subtract => &[0x48, 0x29, 0xc8],
                        Multiply => &[0x48, 0x0f, 0xaf, 0xc1],
                        _ => unreachable!("checked arithmetic"),
                    };
                    self.record_failure_span(span)?;
                    self.push(instruction)?;
                } else if width.signed {
                    self.binary(op, true, span)?;
                } else {
                    let instruction = match op {
                        Add => [0x48, 0x01, 0xc8],
                        Subtract => [0x48, 0x29, 0xc8],
                        Multiply => [0x48, 0xf7, 0xe1], // mul rcx, high bits set CF
                        _ => unreachable!("checked arithmetic"),
                    };
                    let span_id = self.record_failure_span(span)?;
                    self.push(&instruction)?;
                    self.branch_to_failure(
                        Condition::Below,
                        CHECKED_KERNEL_INTEGER_OVERFLOW,
                        span_id,
                    )?;
                }
                self.check_width(width, CHECKED_KERNEL_INTEGER_OVERFLOW, span)
            }
            _ => Err(invalid(span)),
        }
    }
}
