//! Checked arithmetic over sign- or zero-extended private stack lanes.

use super::{invalid, BinaryOperator, Code, Condition, Diagnostic, IntegerWidth, Span, Unary};
use crate::native_object::{
    CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_FIXED_INTEGER_CONVERSION,
    CHECKED_KERNEL_INTEGER_OVERFLOW,
};

impl Code {
    /// Restore canonical lane bits without modifying arithmetic flags.
    pub(super) fn normalize_width(&mut self, width: IntegerWidth) -> Result<(), Diagnostic> {
        let instruction: &[u8] = match (width.bits, width.signed) {
            (8, true) => &[0x48, 0x0f, 0xbe, 0xc0],  // movsx rax, al
            (16, true) => &[0x48, 0x0f, 0xbf, 0xc0], // movsx rax, ax
            (32, true) => &[0x48, 0x63, 0xc0],       // movsxd rax, eax
            (8, false) => &[0x0f, 0xb6, 0xc0],       // movzx eax, al
            (16, false) => &[0x0f, 0xb7, 0xc0],      // movzx eax, ax
            (32, false) => &[0x89, 0xc0],            // mov eax, eax clears upper bits
            (64, _) => return Ok(()),
            _ => return Err(invalid(Span::default())),
        };
        self.push(instruction)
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
            // Unsigned lanes narrower than 64 bits are zero-extended
            // and cannot set the sign bit. Keep the signed-source guard
            // even for narrowing so negatives retain the original span ID.
            // A full-width unsigned source does need it: U64_MAX must not
            // pass a narrow signed round-trip as -1.
            let span_id = self.record_failure_span(span)?;
            if from.signed || from.bits == 64 {
                self.push(&[0x48, 0x85, 0xc0])?;
                self.branch_to_failure(
                    Condition::Sign,
                    CHECKED_KERNEL_FIXED_INTEGER_CONVERSION,
                    span_id,
                )?;
            }
        }

        // Equal/wider destinations retain already-canonical bits, except
        // that an unsigned value needs one extra bit in a signed type.
        let width_is_implied = if !from.signed && to.signed {
            from.bits < to.bits
        } else {
            from.bits <= to.bits
        };
        if width_is_implied && to.bits != 64 {
            // Retain the original failure-span numbering even when a proven
            // check needs no machine code. Later failures keep their IDs.
            self.record_failure_span(span)?;
            Ok(())
        } else {
            self.check_width(to, CHECKED_KERNEL_FIXED_INTEGER_CONVERSION, span)
        }
    }

    pub(super) fn fixed_unary(
        &mut self,
        operation: Unary,
        width: IntegerWidth,
        span: Span,
    ) -> Result<(), Diagnostic> {
        match operation {
            Unary::BitNot => {
                self.push(&[0x48, 0xf7, 0xd0])?;
                self.normalize_width(width)
            }
            Unary::Negate if width.signed => {
                self.push(&[0x48, 0xf7, 0xd8])?;
                self.guard_overflow(span)?;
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
                self.push(&[0x48, 0x85, 0xc9])?; // test rcx, rcx
                self.branch_to_failure(Condition::Equal, CHECKED_KERNEL_DIVISION_BY_ZERO, span_id)?;
                self.push(&[0x31, 0xd2, 0x48, 0xf7, 0xf1])?; // xor edx, edx; div rcx
                if op == Remainder {
                    self.move_register(0, 2)?;
                }
                Ok(())
            }
            Add | Subtract | Multiply => {
                if width.signed {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cast_guards_are_omitted_only_when_the_input_width_proves_them_redundant() {
        let width = |bits, signed| IntegerWidth { bits, signed };
        let span = Span::new(7, 19);
        for (from, to, guards, span_slots) in [
            (width(8, true), width(16, true), 0, 1),
            (width(16, false), width(16, false), 0, 1),
            (width(16, false), width(32, true), 0, 2),
            (width(8, true), width(16, false), 1, 2),
            (width(64, true), width(16, false), 2, 2),
            (width(32, false), width(32, true), 1, 2),
            (width(64, false), width(32, true), 2, 2),
            (width(64, false), width(64, true), 1, 1),
            (width(64, true), width(64, false), 1, 1),
            (width(32, true), width(8, true), 1, 1),
        ] {
            let mut code = Code::new(1, true).unwrap();
            code.fixed_cast(from, to, span).unwrap();
            assert_eq!(code.branches_to_failure.len(), guards);
            assert_eq!(code.failure_spans, vec![span; span_slots]);
            assert_eq!(code.data.is_empty(), guards == 0);
        }
    }

    #[test]
    fn lane_normalization_uses_one_extension_and_no_instruction_at_full_width() {
        for (bits, signed, expected) in [
            (8, true, &[0x48, 0x0f, 0xbe, 0xc0][..]),
            (16, true, &[0x48, 0x0f, 0xbf, 0xc0][..]),
            (32, true, &[0x48, 0x63, 0xc0][..]),
            (8, false, &[0x0f, 0xb6, 0xc0][..]),
            (16, false, &[0x0f, 0xb7, 0xc0][..]),
            (32, false, &[0x89, 0xc0][..]),
            (64, false, &[][..]),
            (64, true, &[][..]),
        ] {
            let mut code = Code::new(1, true).unwrap();
            code.normalize_width(IntegerWidth { bits, signed }).unwrap();
            assert_eq!(code.data, expected, "{bits}/{signed}");
        }
    }
}
