//! Explicit arithmetic modes and bit operations using baseline x86-64 instructions.

use super::{invalid, BinaryOperator, Code, Diagnostic, IntegerWidth, Span};
use crate::value::fixed_integer::intrinsics::{Bits, Intrinsic, OverflowMode};

impl Code {
    /// Operands are in RAX and RCX. Return the value in RAX, and for
    /// overflow-reporting operations a canonical Boolean in RDX.
    pub(super) fn fixed_intrinsic(
        &mut self,
        op: Intrinsic,
        width: IntegerWidth,
        span: Span,
    ) -> Result<(), Diagnostic> {
        match op {
            Intrinsic::Arithmetic(op, mode) => self.arithmetic_mode(op, mode, width, span),
            Intrinsic::Bits(op) => self.fixed_bits(op, width, span),
        }
    }

    fn arithmetic_mode(
        &mut self,
        op: BinaryOperator,
        mode: OverflowMode,
        width: IntegerWidth,
        span: Span,
    ) -> Result<(), Diagnostic> {
        use BinaryOperator::{Add, Multiply, Subtract};
        if self.compact_fixed_lanes()
            && width.bits < 64
            && matches!(op, Add | Subtract)
            && !(width.bits == 16 && width.signed && mode == OverflowMode::Wrap)
        {
            return self.subword_arithmetic_mode(op, mode, width, span);
        }

        let instruction: &[u8] = match op {
            Add => &[0x48, 0x01, 0xc8],      // add rax, rcx
            Subtract => &[0x48, 0x29, 0xc8], // sub rax, rcx
            Multiply if !width.signed && width.bits == 64 && mode != OverflowMode::Wrap => {
                &[0x48, 0xf7, 0xe1] // mul rcx, unsigned high half in RDX
            }
            Multiply => &[0x48, 0x0f, 0xaf, 0xc1], // imul rax, rcx
            _ => return Err(invalid(span)),
        };
        if mode == OverflowMode::Saturate {
            self.saturation_endpoint(op, width)?;
        }
        self.push(instruction)?;
        if mode == OverflowMode::Wrap {
            return self.normalize_width(width);
        }

        let overflow_opcode = if width.bits == 64 {
            if width.signed {
                0x90
            } else {
                0x92
            } // seto or setb
        } else {
            // Every narrow sum, difference and product fits in 64 bits,
            // modulo the underflow of a narrow unsigned subtraction.
            self.move_register(2, 0)?;
            self.normalize_width(width)?;
            self.push(&[0x48, 0x39, 0xd0])?; // cmp rax, rdx
            0x95 // setne
        };
        self.push(&[0x0f, overflow_opcode, 0xc2])?; // setcc dl
        self.push(&[0x0f, 0xb6, 0xd2])?; // movzx edx, dl
        if mode == OverflowMode::Saturate {
            self.push(&[0x85, 0xd2, 0x49, 0x0f, 0x45, 0xc0])?; // test edx, edx; cmovne rax, r8
        }
        Ok(())
    }

    /// Narrow ADD/SUB's native flags are the exact source-width flags.
    /// Compact lane extension preserves flags, so overflow reporting and
    /// saturation can consume them directly, without a 64-bit round trip.
    fn subword_arithmetic_mode(
        &mut self,
        op: BinaryOperator,
        mode: OverflowMode,
        width: IntegerWidth,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let (byte, word) = match op {
            BinaryOperator::Add => (0x00, 0x01),
            BinaryOperator::Subtract => (0x28, 0x29),
            _ => return Err(invalid(span)),
        };
        if mode == OverflowMode::Saturate {
            self.saturation_endpoint(op, width)?;
        }
        match width.bits {
            8 => self.push(&[byte, 0xc8])?,
            16 => self.push(&[0x66, word, 0xc8])?,
            32 => self.push(&[word, 0xc8])?,
            _ => return Err(invalid(span)),
        }
        if width.signed {
            self.normalize_width(width)?;
        }
        // Unsigned 8/16-bit operations preserve canonical upper zeros;
        // a 32-bit operation on EAX clears the upper half by definition.
        match mode {
            OverflowMode::Wrap => Ok(()),
            OverflowMode::Report => {
                let condition = if width.signed { 0x90 } else { 0x92 }; // seto/setb dl
                self.push(&[0x0f, condition, 0xc2, 0x0f, 0xb6, 0xd2])
            }
            OverflowMode::Saturate => {
                let condition = if width.signed { 0x40 } else { 0x42 }; // cmovo/cmovb rax, r8
                self.push(&[0x49, 0x0f, condition, 0xc0])
            }
        }
    }

    /// Prepare the endpoint in R8 before arithmetic clobbers the left operand.
    fn saturation_endpoint(
        &mut self,
        op: BinaryOperator,
        width: IntegerWidth,
    ) -> Result<(), Diagnostic> {
        let padding = 64 - width.bits;
        if width.signed {
            self.move_register(8, 0)?;
            if op == BinaryOperator::Multiply {
                self.push(&[0x49, 0x31, 0xc8])?; // xor r8, rcx
            }
            self.push(&[0x49, 0xc1, 0xf8, 63])?; // sar r8, 63
            self.immediate64(9, (i64::MAX >> padding) as u64)?;
            self.push(&[0x4d, 0x31, 0xc8]) // xor r8, r9
        } else {
            let endpoint = if op == BinaryOperator::Subtract {
                0
            } else {
                u64::MAX >> padding
            };
            self.immediate64(8, endpoint)
        }
    }

    pub(super) fn rotate_immediate(
        &mut self,
        width: IntegerWidth,
        count: u8,
        left: bool,
        span: Span,
    ) -> Result<(), Diagnostic> {
        if count >= width.bits {
            return Err(invalid(span));
        }
        // The source work is unchanged and the original guard keeps its
        // place in the failure table even when known to be unreachable.
        self.record_failure_span(span)?;
        if count == 0 {
            return Ok(());
        }
        let rotation = if left { 0xc0 } else { 0xc8 };
        match width.bits {
            8 => self.push(&[0xc0, rotation, count])?,
            16 => self.push(&[0x66, 0xc1, rotation, count])?,
            32 => self.push(&[0xc1, rotation, count])?,
            64 => self.push(&[0x48, 0xc1, rotation, count])?,
            _ => return Err(invalid(span)),
        }
        if width.signed {
            self.normalize_width(width)?;
        }
        Ok(())
    }

    fn fixed_bits(&mut self, op: Bits, width: IntegerWidth, span: Span) -> Result<(), Diagnostic> {
        let padding = 64 - width.bits;
        if matches!(op, Bits::RotateLeft | Bits::RotateRight) {
            self.guard_shift_count(width.bits - 1, span)?;
            let rotation = if op == Bits::RotateLeft { 0xc0 } else { 0xc8 };
            match width.bits {
                8 => self.push(&[0xd2, rotation])?, // rol/ror al, cl
                16 => self.push(&[0x66, 0xd3, rotation])?,
                32 => self.push(&[0xd3, rotation])?,
                64 => self.push(&[0x48, 0xd3, rotation])?,
                _ => return Err(invalid(span)),
            }
            return self.normalize_width(width);
        }

        if self.compact_fixed_lanes()
            && width.bits < 64
            && matches!(op, Bits::Reverse | Bits::SwapBytes)
        {
            // Reversing bits within each byte never crosses a byte boundary.
            // Only the low-width bytes are then reordered. Unsigned inputs
            // and these operations preserve zeros above the selected width.
            if op == Bits::Reverse {
                self.reverse_bits_in_bytes()?;
            }
            match width.bits {
                8 => {
                    // Byte swapping one canonical byte is exactly identity.
                    if op == Bits::SwapBytes {
                        return Ok(());
                    }
                }
                16 => self.push(&[0x66, 0xc1, 0xc8, 8])?, // ror ax, 8
                32 => self.push(&[0x0f, 0xc8])?,          // bswap eax
                _ => return Err(invalid(span)),
            }
            return if width.signed {
                self.normalize_width(width)
            } else {
                Ok(())
            };
        }

        self.normalize_width(IntegerWidth {
            signed: false,
            ..width
        })?;
        match op {
            Bits::Ones => self.count_ones(),
            Bits::LeadingZeros => {
                self.push(&[0x48, 0x0f, 0xbd, 0xc8])?; // bsr rcx, rax
                self.integer_rax(i64::from(width.bits - 1))?;
                self.immediate64(2, u64::MAX)?;
                // BSR leaves RCX unspecified for zero. Replace it with -1
                // while ZF is still valid so the count becomes the width.
                self.push(&[0x48, 0x0f, 0x44, 0xca])?; // cmovz rcx, rdx
                self.push(&[0x48, 0x29, 0xc8]) // sub rax, rcx
            }
            Bits::TrailingZeros => {
                self.push(&[0x48, 0x0f, 0xbc, 0xc8])?; // bsf rcx, rax
                self.integer_rax(i64::from(width.bits))?;
                self.push(&[0x48, 0x0f, 0x45, 0xc1]) // cmovnz rax, rcx
            }
            Bits::Reverse | Bits::SwapBytes => {
                if op == Bits::Reverse {
                    self.reverse_bits_in_bytes()?;
                }
                self.push(&[0x48, 0x0f, 0xc8])?; // bswap rax
                if padding != 0 {
                    self.push(&[0x48, 0xc1, 0xe8, padding])?; // shr rax, padding
                }
                self.normalize_width(width)
            }
            Bits::RotateLeft | Bits::RotateRight => unreachable!("rotations handled above"),
        }
    }

    /// Sum bit counts in parallel using 2-, 4- and then 8-bit groups.
    fn count_ones(&mut self) -> Result<(), Diagnostic> {
        self.immediate64(2, 0x5555_5555_5555_5555)?;
        self.move_register(1, 0)?;
        self.push(&[0x48, 0xd1, 0xe9])?; // shr rcx, 1
        self.push(&[0x48, 0x21, 0xd1])?; // and rcx, rdx
        self.push(&[0x48, 0x29, 0xc8])?; // sub rax, rcx

        self.immediate64(2, 0x3333_3333_3333_3333)?;
        self.move_register(1, 0)?;
        self.push(&[0x48, 0xc1, 0xe9, 2])?; // shr rcx, 2
        self.push(&[0x48, 0x21, 0xd0])?; // and rax, rdx
        self.push(&[0x48, 0x21, 0xd1])?; // and rcx, rdx
        self.push(&[0x48, 0x01, 0xc8])?; // add rax, rcx

        self.move_register(1, 0)?;
        self.push(&[0x48, 0xc1, 0xe9, 4])?; // shr rcx, 4
        self.push(&[0x48, 0x01, 0xc8])?; // add rax, rcx
        self.immediate64(2, 0x0f0f_0f0f_0f0f_0f0f)?;
        self.push(&[0x48, 0x21, 0xd0])?; // and rax, rdx
        self.immediate64(2, 0x0101_0101_0101_0101)?;
        self.push(&[0x48, 0x0f, 0xaf, 0xc2])?; // imul rax, rdx
        self.push(&[0x48, 0xc1, 0xe8, 56]) // shr rax, 56
    }

    fn reverse_bits_in_bytes(&mut self) -> Result<(), Diagnostic> {
        for (shift, mask) in [
            (1, 0x5555_5555_5555_5555),
            (2, 0x3333_3333_3333_3333),
            (4, 0x0f0f_0f0f_0f0f_0f0f),
        ] {
            self.immediate64(2, mask)?;
            self.move_register(1, 0)?;
            self.push(&[0x48, 0x21, 0xd0])?; // and rax, rdx
            self.push(&[0x48, 0xc1, 0xe0, shift])?; // shl rax, shift
            self.push(&[0x48, 0xc1, 0xe9, shift])?; // shr rcx, shift
            self.push(&[0x48, 0x21, 0xd1])?; // and rcx, rdx
            self.push(&[0x48, 0x09, 0xc8])?; // or rax, rcx
        }
        Ok(())
    }
}
