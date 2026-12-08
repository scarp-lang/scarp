//! Self-contained x86-64 integer code with ELF64 and PE32+ image encoders.
//! Production emission uses only safe Rust, no external compiler or linker.

mod executable;
mod fixed_intrinsics;
mod fixed_width;
mod layout;
mod temporaries;
mod uefi;
mod uefi_kernel;

use self::layout::{
    frame_bytes, slot_offset, stack_argument_offset, FileRegion, ObjectLayout, ELF_HEADER_BYTES,
    INTEGER_ARGUMENT_REGISTERS, MAX_TEXT_BYTES, SECTION_COUNT, SECTION_HEADER_BYTES, SYMBOL_BYTES,
};
use self::temporaries::{TemporaryHome, TemporaryLayout};
use super::{
    invalid,
    program::{LocalStorage, ProgramOp, ScalarCallGraph, ScalarProgramIr},
    IntegerWidth, Operation, ScalarExpressionIr, Unary,
};
use crate::{
    ast::BinaryOperator,
    diagnostics::{Diagnostic, Span},
    native_object::{
        CheckedElf64Kernel, FlatEntry, FreestandingCallLayout, FreestandingEntry, LinuxExecutable,
        UefiApplication, UefiKernel, UefiKernelError, CHECKED_KERNEL_ARRAY_INDEX,
        CHECKED_KERNEL_CALL_DEPTH, CHECKED_KERNEL_DIVISION_BY_ZERO,
        CHECKED_KERNEL_INTEGER_OVERFLOW, CHECKED_KERNEL_INVALID_SHIFT, CHECKED_KERNEL_REPEAT_COUNT,
        CHECKED_KERNEL_WORK_LIMIT,
    },
    native_platform::{NativeIntrinsic, NativeProfile, NativeStatement},
    value::fixed_integer::intrinsics::{Bits, Intrinsic},
};
use std::borrow::Cow;

// Bound both the public signature and the number of caller-stack loads.
pub(super) const MAX_INTEGER_ARGUMENTS: usize = 16;
const REGISTER_ARGUMENTS: usize = INTEGER_ARGUMENT_REGISTERS.len();
const STACK_PROBE_INTERVAL: u32 = 4096; // Linux x86-64 base page size
const TEMPORARY_REGISTER: u8 = 11; // R11, caller-saved by x86-64 SysV

// Keep the small per-site representation private to a function. Calls and
// public returns still use the low 32-bit status and high 32-bit span ABI.
const EXPAND_FAILURE_PAYLOAD: &[u8] = &[
    0x0f, 0xb6, 0xc2, // movzx eax, dl
    0xc1, 0xea, 8, // shr edx, 8
    0x48, 0xc1, 0xe2, 32, // shl rdx, 32
    0x48, 0x09, 0xc2, // or rdx, rax
];
// MOV EDX saves five bytes per site. Require enough guaranteed emitted
// metered guards to pay for the local decoder even before other checks.
const COMPACT_FAILURE_MIN_SITES: usize = EXPAND_FAILURE_PAYLOAD.len() / 5 + 1;

fn failure() -> Diagnostic {
    invalid(Span::default())
}

struct Code {
    data: Vec<u8>,
    branches_to_failure: Vec<usize>,
    packed_branches_to_failure: Vec<usize>,
    pack_local_failures: bool,
    failure_spans: Vec<Span>,
    call_fixups: Vec<(usize, usize)>,
    // Keep the two existing kernel encodings byte-for-byte compatible.
    compact_function: bool,
    metered: bool,
    console: Option<uefi::ConsoleLiterals>,
    profile: NativeProfile,
}

// Second opcode byte of a near conditional branch (0F 8x rel32).
#[repr(u8)]
enum Condition {
    Overflow = 0x80,
    Below = 0x82,
    AboveEqual = 0x83,
    Equal = 0x84,
    NotEqual = 0x85,
    BelowEqual = 0x86,
    Above = 0x87,
    Sign = 0x88,
    Less = 0x8c,
    GreaterEqual = 0x8d,
    LessEqual = 0x8e,
    Greater = 0x8f,
}

impl Code {
    fn new(steps: usize, compact_function: bool) -> Result<Self, Diagnostic> {
        // IR work events may emit no bytes. Use the estimate for reservation
        // only and enforce the actual text limit in push.
        let capacity = steps
            .saturating_mul(24)
            .saturating_add(64)
            .min(MAX_TEXT_BYTES);
        let mut data = Vec::new();
        data.try_reserve_exact(capacity).map_err(|_| failure())?;
        Ok(Self {
            data,
            branches_to_failure: Vec::new(),
            packed_branches_to_failure: Vec::new(),
            pack_local_failures: false,
            failure_spans: Vec::new(),
            call_fixups: Vec::new(),
            compact_function,
            metered: false,
            console: None,
            profile: NativeProfile::Scalar,
        })
    }

    fn push(&mut self, bytes: &[u8]) -> Result<(), Diagnostic> {
        if self
            .data
            .len()
            .checked_add(bytes.len())
            .filter(|n| *n <= MAX_TEXT_BYTES)
            .is_none()
        {
            return Err(failure());
        }
        // Bounded growth is fallible: an estimated capacity need not be exact.
        self.data.try_reserve(bytes.len()).map_err(|_| failure())?;
        self.data.extend_from_slice(bytes);
        Ok(())
    }

    /// Emit a register/memory operand using RSP as the base. SIB is required
    /// even for zero displacement. The short displacement is signed, so
    /// offsets 128 and above must retain the full 32-bit encoding.
    fn stack_operand(
        &mut self,
        opcode: u8,
        register: u8,
        displacement: [u8; 4],
    ) -> Result<(), Diagnostic> {
        if register >= 16 {
            return Err(failure());
        }
        let rex = 0x48 | ((register >> 3) << 2);
        let field = (register & 7) << 3;
        let offset = i32::from_le_bytes(displacement);
        if self.compact_function {
            if offset == 0 {
                return self.push(&[rex, opcode, field | 0x04, 0x24]);
            }
            if let Ok(short) = i8::try_from(offset) {
                return self.push(&[rex, opcode, field | 0x44, 0x24, short as u8]);
            }
        }
        self.push(&[rex, opcode, field | 0x84, 0x24])?;
        self.push(&displacement)
    }

    fn load_rax(&mut self, src: usize) -> Result<(), Diagnostic> {
        self.stack_operand(0x8b, 0, slot_offset(src)?)
    }

    fn load_rcx(&mut self, src: usize) -> Result<(), Diagnostic> {
        self.stack_operand(0x8b, 1, slot_offset(src)?)
    }

    fn move_register(&mut self, destination: u8, source: u8) -> Result<(), Diagnostic> {
        if destination >= 16 || source >= 16 {
            return Err(failure());
        }
        let rex = 0x48 | ((source >> 3) << 2) | (destination >> 3);
        let operand = 0xc0 | ((source & 7) << 3) | (destination & 7);
        self.push(&[rex, 0x89, operand])
    }

    fn load_temporary(&mut self, home: TemporaryHome, register: u8) -> Result<(), Diagnostic> {
        match home {
            TemporaryHome::Stack(slot) => self.stack_operand(0x8b, register, slot_offset(slot)?),
            TemporaryHome::R11 => self.move_register(register, TEMPORARY_REGISTER),
        }
    }

    fn store_temporary(&mut self, home: TemporaryHome) -> Result<(), Diagnostic> {
        match home {
            TemporaryHome::Stack(slot) => self.store_rax(slot),
            TemporaryHome::R11 => self.move_register(TEMPORARY_REGISTER, 0),
        }
    }

    fn store_rax(&mut self, dst: usize) -> Result<(), Diagnostic> {
        self.stack_operand(0x89, 0, slot_offset(dst)?)
    }

    fn store_argument(&mut self, index: usize, register: u8) -> Result<(), Diagnostic> {
        self.stack_operand(0x89, register, slot_offset(index)?)
    }

    fn copy_stack_argument(
        &mut self,
        index: usize,
        stack_index: usize,
        frame: u32,
    ) -> Result<(), Diagnostic> {
        self.stack_operand(0x8b, 0, stack_argument_offset(frame, stack_index)?)?;
        self.store_rax(index)
    }

    /// MOV does not change arithmetic flags. Writing EAX zero-extends; C7
    /// with REX.W sign-extends its immediate. All other values need imm64.
    fn integer_rax(&mut self, value: i64) -> Result<(), Diagnostic> {
        if self.compact_function {
            if let Ok(unsigned) = u32::try_from(value) {
                self.push(&[0xb8])?; // mov eax, imm32
                return self.push(&unsigned.to_le_bytes());
            }
            if let Ok(signed) = i32::try_from(value) {
                self.push(&[0x48, 0xc7, 0xc0])?; // mov rax, sign-extended imm32
                return self.push(&signed.to_le_bytes());
            }
        }
        self.immediate64(0, value as u64)
    }

    fn immediate64(&mut self, register: u8, value: u64) -> Result<(), Diagnostic> {
        self.push(&[0x48 | (register >> 3), 0xb8 + (register & 7)])?; // movabs reg, imm64
        self.push(&value.to_le_bytes())
    }

    fn compact_frame(&self) -> bool {
        self.metered && self.profile == NativeProfile::Scalar
    }

    fn adjust_stack(&mut self, bytes: u32, restore: bool) -> Result<(), Diagnostic> {
        let mod_rm = if restore { 0xc4 } else { 0xec };
        if self.compact_frame() {
            // Group-one imm8 is sign-extended. In particular 0x80 would
            // *reverse* a 128-byte adjustment, so it must use imm32.
            if bytes == 0 {
                return Ok(());
            }
            if let Ok(short) = i8::try_from(bytes) {
                return self.push(&[0x48, 0x83, mod_rm, short as u8]);
            }
        }
        self.push(&[0x48, 0x81, mod_rm])?;
        self.push(&bytes.to_le_bytes())
    }

    fn restore_stack_and_return(&mut self, bytes: u32) -> Result<(), Diagnostic> {
        self.adjust_stack(bytes, true)?;
        self.push(&[0xc3])
    }

    fn jump(&mut self) -> Result<usize, Diagnostic> {
        self.push(&[0xe9])?; // jmp rel32
        let displacement = self.data.len();
        self.push(&[0; 4])?;
        Ok(displacement)
    }

    fn call(&mut self, callee: usize) -> Result<(), Diagnostic> {
        self.call_fixups.try_reserve(1).map_err(|_| failure())?;
        self.branches_to_failure
            .try_reserve(1)
            .map_err(|_| failure())?;
        self.push(&[0xe8])?; // call rel32
        let displacement = self.data.len();
        self.push(&[0; 4])?;
        self.call_fixups.push((displacement, callee));
        // Preserve the callee's packed RDX failure while unwinding. Only
        // the low status word is tested, and this branch does not charge work.
        self.push(&[0x85, 0xd2])?; // test edx, edx
        let failure = self.near_branch(Condition::NotEqual)?;
        self.branches_to_failure.push(failure);
        Ok(())
    }

    fn allocate_stack(&mut self, mut bytes: u32) -> Result<(), Diagnostic> {
        // Touch each full page crossed so a large frame cannot jump a guard
        // page. The final adjustment is less than one page and all slots are
        // initialized by the verified IR before they are loaded.
        while bytes >= STACK_PROBE_INTERVAL {
            self.push(&[0x48, 0x81, 0xec])?; // sub rsp, imm32
            self.push(&STACK_PROBE_INTERVAL.to_le_bytes())?;
            self.push(&[0xc6, 0x04, 0x24, 0x00])?; // mov byte ptr [rsp], 0
            bytes -= STACK_PROBE_INTERVAL;
        }
        if bytes != 0 {
            self.adjust_stack(bytes, false)?;
        }
        Ok(())
    }

    /// R10 is caller-saved and reserved as the shared native work meter.
    /// Only external entries initialize it, and generated callees debit it.
    fn start_meter(&mut self, max_work: u32) -> Result<(), Diagnostic> {
        self.push(&[0x41, 0xba])?; // mov r10d, imm32 (zero extends)
        self.push(&max_work.to_le_bytes())?;
        self.metered = true;
        Ok(())
    }

    /// R11 carries the allowance into a callee. A caller saves its own
    /// allowance in its frame because R11 is also a volatile temporary.
    fn start_call_depth(&mut self, frames: usize) -> Result<(), Diagnostic> {
        let frames = u32::try_from(frames).map_err(|_| failure())?;
        self.push(&[0x41, 0xbb])?; // mov r11d, imm32
        self.push(&frames.to_le_bytes())
    }

    fn prepare_call_depth(&mut self, slot: usize, span: Span) -> Result<(), Diagnostic> {
        self.stack_operand(0x8b, TEMPORARY_REGISTER, slot_offset(slot)?)?;
        self.push(&[0x41, 0x83, 0xeb, 0x01])?; // sub r11d, 1
        let span_id = self.record_failure_span(span)?;
        self.branch_to_failure(Condition::Equal, CHECKED_KERNEL_CALL_DEPTH, span_id)
    }

    fn charge_work(&mut self, span: Span) -> Result<(), Diagnostic> {
        if !self.metered {
            return Ok(());
        }
        let id = self.record_failure_span(span)?;
        // Unsigned subtraction borrows exactly when the old allowance was zero.
        // The failure branch preserves CF and returns before the wrapped value is used.
        self.push(&[0x41, 0x83, 0xea, 0x01])?; // sub r10d, 1
        self.branch_to_failure(Condition::Below, CHECKED_KERNEL_WORK_LIMIT, id)
    }

    fn guard_repeat_count(&mut self, span: Span) -> Result<(), Diagnostic> {
        let span_id = self.record_failure_span(span)?;
        self.push(&[0x48, 0x85, 0xc0])?; // test rax, rax
        self.branch_to_failure(Condition::Sign, CHECKED_KERNEL_REPEAT_COUNT, span_id)
    }

    fn guard_overflow(&mut self, span: Span) -> Result<(), Diagnostic> {
        let span_id = self.record_failure_span(span)?;
        self.branch_to_failure(
            Condition::Overflow,
            CHECKED_KERNEL_INTEGER_OVERFLOW,
            span_id,
        )
    }

    fn record_failure_span(&mut self, span: Span) -> Result<u32, Diagnostic> {
        let span_id = u32::try_from(self.failure_spans.len()).map_err(|_| failure())?;
        self.failure_spans.try_reserve(1).map_err(|_| failure())?;
        self.failure_spans.push(span);
        Ok(span_id)
    }

    fn branch_to_failure(
        &mut self,
        condition: Condition,
        status: u32,
        span_id: u32,
    ) -> Result<(), Diagnostic> {
        if self.pack_local_failures {
            if let Some(payload) = packed_failure_payload(status, span_id) {
                self.packed_branches_to_failure
                    .try_reserve(1)
                    .map_err(|_| failure())?;
                // MOV EDX writes the compact tag without clobbering flags.
                self.push(&[0xba])?;
                self.push(&payload.to_le_bytes())?;
                let displacement = self.near_branch(condition)?;
                self.packed_branches_to_failure.push(displacement);
                return Ok(());
            }
        }
        self.branches_to_failure
            .try_reserve(1)
            .map_err(|_| failure())?;
        // The second SysV return eightbyte contains status and span ID. MOV
        // preserves the flags from the preceding operation or comparison.
        self.push(&[0x48, 0xba])?; // movabs rdx, imm64
        self.push(&status.to_le_bytes())?;
        self.push(&span_id.to_le_bytes())?;
        let displacement = self.near_branch(condition)?;
        self.branches_to_failure.push(displacement);
        Ok(())
    }

    fn near_branch(&mut self, condition: Condition) -> Result<usize, Diagnostic> {
        self.push(&[0x0f, condition as u8])?;
        let displacement = self.data.len();
        self.push(&[0; 4])?;
        Ok(displacement)
    }

    fn signed_division(
        &mut self,
        remainder: bool,
        minimum: i64,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let span_id = self.record_failure_span(span)?;
        self.push(&[0x48, 0x85, 0xc9])?; // test rcx, rcx
        self.branch_to_failure(Condition::Equal, CHECKED_KERNEL_DIVISION_BY_ZERO, span_id)?;

        if self.compact_fixed_lanes() {
            return self.compact_signed_division(remainder, minimum, span_id);
        }

        // The quotient must fit the source width even when only RDX is used.
        self.push(&[0x48, 0x83, 0xf9, 0xff])?; // cmp rcx, -1
        let ordinary_divisor = self.near_branch(Condition::NotEqual)?;
        self.push(&[0x48, 0xba])?; // movabs rdx, i64::MIN
        self.push(&minimum.to_le_bytes())?;
        self.push(&[0x48, 0x39, 0xd0])?; // cmp rax, rdx
        self.branch_to_failure(Condition::Equal, CHECKED_KERNEL_INTEGER_OVERFLOW, span_id)?;
        let division = self.data.len();
        patch_forward_branch(&mut self.data, ordinary_divisor, division)?;
        self.emit_signed_divide(remainder)
    }

    /// Both divisor failures continue to share the original source span ID.
    fn compact_signed_division(
        &mut self,
        remainder: bool,
        minimum: i64,
        span_id: u32,
    ) -> Result<(), Diagnostic> {
        self.push(&[0x48, 0x83, 0xf9, 0xff])?; // cmp rcx, -1
        self.push(&[0x75, 0])?; // jne ordinary divisor (patched below)
        let ordinary = self.data.len() - 1;

        if minimum == i64::MIN {
            // For a full-width divisor of -1, NEG computes the quotient
            // and sets OF exactly for MIN / -1. Even the remainder must
            // diagnose that overflow before returning its otherwise-zero value.
            self.push(&[0x48, 0xf7, 0xd8])?; // neg rax
            self.branch_to_failure(
                Condition::Overflow,
                CHECKED_KERNEL_INTEGER_OVERFLOW,
                span_id,
            )?;
            if remainder {
                self.push(&[0x31, 0xc0])?; // xor eax, eax
            }
            self.push(&[0xeb, 0])?; // jmp done (patched below)
            let done = self.data.len() - 1;
            let divide = self.data.len();
            patch_short_forward_branch(&mut self.data, ordinary, divide)?;
            self.emit_signed_divide(remainder)?;
            let end = self.data.len();
            patch_short_forward_branch(&mut self.data, done, end)
        } else {
            // Narrow values are already canonical sign-extended. Their
            // minimum fits a sign-extended x86 CMP immediate.
            if let Ok(imm) = i8::try_from(minimum) {
                self.push(&[0x48, 0x83, 0xf8, imm as u8])?;
            } else {
                let imm = i32::try_from(minimum).map_err(|_| failure())?;
                self.push(&[0x48, 0x3d])?; // cmp rax, sign-extended imm32
                self.push(&imm.to_le_bytes())?;
            }
            self.branch_to_failure(Condition::Equal, CHECKED_KERNEL_INTEGER_OVERFLOW, span_id)?;
            let divide = self.data.len();
            patch_short_forward_branch(&mut self.data, ordinary, divide)?;
            // The verified operands fit signed 32 bits, and the preceding
            // guards already excluded division by zero and MIN / -1. A
            // remainder fits the source lane; sign-extend EDX into RAX in
            // one instruction. Keep the quotient on the shorter 64-bit
            // sequence so it needs no additional extension.
            if remainder {
                self.push(&[0x99, 0xf7, 0xf9, 0x48, 0x63, 0xc2])
            } else {
                self.emit_signed_divide(false)
            }
        }
    }

    fn signed_power_division(
        &mut self,
        remainder: bool,
        shift: u8,
        negative: bool,
        span: Span,
    ) -> Result<(), Diagnostic> {
        // Keep even an unreachable dynamic failure span in the table so
        // later diagnostic IDs and metered source events are unchanged.
        let span_id = self.record_failure_span(span)?;
        if shift == 0 {
            if negative {
                // The -1 remainder also diagnoses MIN / -1 before it
                // returns zero, matching the interpreter and dynamic path.
                self.push(&[0x48, 0xf7, 0xd8])?; // neg rax
                self.branch_to_failure(
                    Condition::Overflow,
                    CHECKED_KERNEL_INTEGER_OVERFLOW,
                    span_id,
                )?;
            }
            return if remainder {
                self.push(&[0x31, 0xc0])
            } else {
                Ok(())
            };
        }
        if remainder {
            self.push(&[0x48, 0x89, 0xc1])?; // mov rcx, rax (save dividend)
        }
        // Quotient truncates toward zero, not toward minus infinity:
        // for a negative dividend add (2^shift - 1) before SAR.
        // The biased sum is representable on either sign path.
        self.push(&[0x48, 0x99])?; // cqo: rdx = sign fill
        self.push(&[0x48, 0xc1, 0xea, 64 - shift])?; // shr rdx, 64 - shift
        self.push(&[0x48, 0x01, 0xd0])?; // add rax, rdx
        self.push(&[0x48, 0xc1, 0xf8, shift])?; // sar rax, shift
        if remainder {
            self.push(&[0x48, 0xc1, 0xe0, shift])?; // shl rax, shift (quotient * divisor)
            self.push(&[0x48, 0x29, 0xc1])?; // sub rcx, rax (remainder)
            self.push(&[0x48, 0x89, 0xc8])?; // mov rax, rcx
        } else if negative {
            // For |divisor| >= 2 the quotient's magnitude cannot reach
            // 2^63. Remainder never depends on the divisor's sign.
            self.push(&[0x48, 0xf7, 0xd8])?; // neg rax
        }
        Ok(())
    }

    fn emit_signed_divide(&mut self, remainder: bool) -> Result<(), Diagnostic> {
        self.push(&[0x48, 0x99])?; // cqo (sign-extend RAX into RDX:RAX)
        self.push(&[0x48, 0xf7, 0xf9])?; // idiv rcx
        if remainder {
            self.push(&[0x48, 0x89, 0xd0])?; // mov rax, rdx
        }
        Ok(())
    }

    fn binary(&mut self, op: BinaryOperator, checked: bool, span: Span) -> Result<(), Diagnostic> {
        let (instruction, can_overflow): (&[u8], bool) = match op {
            BinaryOperator::BitAnd => (&[0x48, 0x21, 0xc8], false),
            BinaryOperator::BitOr => (&[0x48, 0x09, 0xc8], false),
            BinaryOperator::BitXor => (&[0x48, 0x31, 0xc8], false),
            BinaryOperator::Add if checked => (&[0x48, 0x01, 0xc8], true),
            BinaryOperator::Subtract if checked => (&[0x48, 0x29, 0xc8], true),
            BinaryOperator::Multiply if checked => (&[0x48, 0x0f, 0xaf, 0xc1], true),
            BinaryOperator::Divide | BinaryOperator::Remainder if checked => {
                return self.signed_division(op == BinaryOperator::Remainder, i64::MIN, span);
            }
            BinaryOperator::ShiftLeft if checked => return self.shift(0xe0, 63, span), // shl rax, cl
            BinaryOperator::ShiftRight if checked => return self.shift(0xf8, 63, span), // sar rax, cl
            BinaryOperator::UnsignedRight if checked => return self.shift(0xe8, 63, span), // shr rax, cl
            _ => return Err(invalid(span)),
        };
        self.push(instruction)?;
        if can_overflow {
            self.guard_overflow(span)?;
        }
        Ok(())
    }

    /// Scalar 64-bit ALU immediates are sign-extended from 8/32 bits.
    /// The verified caller only uses operations with the same checked
    /// flags and divisor-free evaluation as their register forms.
    fn binary_immediate(
        &mut self,
        op: BinaryOperator,
        value: i32,
        span: Span,
    ) -> Result<(), Diagnostic> {
        use BinaryOperator as Op;
        let short = i8::try_from(value).ok();
        if op == Op::Multiply {
            // IMUL rax, rax, sign-extended immediate.
            if let Some(immediate) = short {
                self.push(&[0x48, 0x6b, 0xc0, immediate as u8])?;
            } else {
                self.push(&[0x48, 0x69, 0xc0])?;
                self.push(&value.to_le_bytes())?;
            }
        } else {
            let (group, accumulator_opcode) = match op {
                Op::Add => (0xc0, 0x05),
                Op::Subtract => (0xe8, 0x2d),
                Op::BitAnd => (0xe0, 0x25),
                Op::BitOr => (0xc8, 0x0d),
                Op::BitXor => (0xf0, 0x35),
                _ => return Err(invalid(span)),
            };
            if let Some(immediate) = short {
                self.push(&[0x48, 0x83, group, immediate as u8])?;
            } else {
                self.push(&[0x48, accumulator_opcode])?;
                self.push(&value.to_le_bytes())?;
            }
        }
        if matches!(op, Op::Add | Op::Subtract | Op::Multiply) {
            self.guard_overflow(span)?;
        }
        Ok(())
    }

    /// A statically in-range count does not need to be loaded or guarded.
    /// The planner has already checked the Scarp width before instruction
    /// selection; x86's masking is never used to validate a source count.
    fn shift_immediate(
        &mut self,
        op: BinaryOperator,
        width: IntegerWidth,
        count: u8,
        span: Span,
    ) -> Result<(), Diagnostic> {
        use BinaryOperator as Op;
        if count >= width.bits {
            return Err(invalid(span));
        }
        let opcode = match op {
            Op::ShiftLeft => 0xe0,                      // shl
            Op::ShiftRight if width.signed => 0xf8,     // sar
            Op::ShiftRight | Op::UnsignedRight => 0xe8, // shr
            _ => return Err(invalid(span)),
        };
        if count == 0 {
            return Ok(()); // all canonical incoming lanes are unchanged
        }
        if op == Op::UnsignedRight && width.signed {
            self.normalize_width(IntegerWidth {
                signed: false,
                ..width
            })?;
        }
        if count == 1 {
            self.push(&[0x48, 0xd1, opcode])?;
        } else {
            self.push(&[0x48, 0xc1, opcode, count])?;
        }
        // A right shift of a canonical lane remains canonical: arithmetic
        // extends its sign, logical produces a value below the sign bit.
        if op == Op::ShiftLeft {
            self.normalize_width(width)?;
        }
        Ok(())
    }

    fn shift(&mut self, mod_rm: u8, max_count: u8, span: Span) -> Result<(), Diagnostic> {
        self.guard_shift_count(max_count, span)?;
        self.push(&[0x48, 0xd3, mod_rm])
    }

    fn guard_shift_count(&mut self, max_count: u8, span: Span) -> Result<(), Diagnostic> {
        let span_id = self.record_failure_span(span)?;
        // The unsigned comparison also rejects negative counts before
        // the hardware masks the count.
        self.push(&[0x48, 0x83, 0xf9, max_count])?;
        self.branch_to_failure(Condition::Above, CHECKED_KERNEL_INVALID_SHIFT, span_id)
    }

    fn compare_i64_immediate(&mut self, immediate: i32) -> Result<(), Diagnostic> {
        if immediate == 0 {
            // TEST and CMP zero agree on the flags read by every comparison.
            self.push(&[0x48, 0x85, 0xc0]) // test rax, rax
        } else if let Ok(short) = i8::try_from(immediate) {
            self.push(&[0x48, 0x83, 0xf8, short as u8]) // cmp rax, sign-extended imm8
        } else {
            self.push(&[0x48, 0x3d])?; // cmp rax, sign-extended imm32
            self.push(&immediate.to_le_bytes())
        }
    }

    fn compare(&mut self, op: BinaryOperator, signed: bool, span: Span) -> Result<(), Diagnostic> {
        let opcode = comparison_condition(op, signed, true).ok_or_else(|| invalid(span))? as u8;
        self.compare_operands()?;
        self.push(&[0x0f, opcode + 0x10, 0xc0])?; // setcc al
        self.push(&[0x0f, 0xb6, 0xc0]) // movzx eax, al
    }

    fn compare_operands(&mut self) -> Result<(), Diagnostic> {
        self.push(&[0x48, 0x39, 0xc8]) // cmp rax, rcx
    }

    fn finish_checked_return(&mut self) -> Result<(), Diagnostic> {
        self.push(&[0x31, 0xd2])?; // success: xor edx, edx
        let has_packed = !self.packed_branches_to_failure.is_empty();
        if !has_packed && self.branches_to_failure.is_empty() {
            return Ok(());
        }
        let clear_failed_value = [0x31, 0xc0]; // failure: xor eax, eax
        let packed_bytes = if has_packed {
            EXPAND_FAILURE_PAYLOAD.len()
        } else {
            0
        };
        self.push(&[0xeb, (packed_bytes + clear_failed_value.len()) as u8])?;
        if has_packed {
            let packed_target = self.data.len();
            self.push(EXPAND_FAILURE_PAYLOAD)?;
            for displacement in self.packed_branches_to_failure.drain(..) {
                patch_forward_branch(&mut self.data, displacement, packed_target)?;
            }
        }
        // Callees already returned the full ABI payload. Never decode their
        // propagated failures a second time.
        let failure_target = self.data.len();
        self.push(&clear_failed_value)?;
        for displacement in self.branches_to_failure.drain(..) {
            patch_forward_branch(&mut self.data, displacement, failure_target)?;
        }
        Ok(())
    }
}

fn packed_failure_payload(status: u32, span_id: u32) -> Option<u32> {
    let status = u8::try_from(status).ok()?;
    (span_id <= 0x00ff_ffff).then(|| (span_id << 8) | u32::from(status))
}

fn comparison_condition(op: BinaryOperator, signed: bool, when_true: bool) -> Option<Condition> {
    use BinaryOperator as Op;
    let op = if when_true {
        op
    } else {
        match op {
            Op::Equal => Op::NotEqual,
            Op::NotEqual => Op::Equal,
            Op::Less => Op::GreaterEqual,
            Op::LessEqual => Op::Greater,
            Op::Greater => Op::LessEqual,
            Op::GreaterEqual => Op::Less,
            _ => return None,
        }
    };
    Some(match (op, signed) {
        (Op::Equal, _) => Condition::Equal,
        (Op::NotEqual, _) => Condition::NotEqual,
        (Op::Less, true) => Condition::Less,
        (Op::LessEqual, true) => Condition::LessEqual,
        (Op::Greater, true) => Condition::Greater,
        (Op::GreaterEqual, true) => Condition::GreaterEqual,
        (Op::Less, false) => Condition::Below,
        (Op::LessEqual, false) => Condition::BelowEqual,
        (Op::Greater, false) => Condition::Above,
        (Op::GreaterEqual, false) => Condition::AboveEqual,
        _ => return None,
    })
}

/// Patch a local, forward one-byte displacement without silently wrapping.
fn patch_short_forward_branch(
    code: &mut [u8],
    displacement: usize,
    target: usize,
) -> Result<(), Diagnostic> {
    if target > code.len() {
        return Err(failure());
    }
    let offset = displacement
        .checked_add(1)
        .and_then(|end| target.checked_sub(end))
        .and_then(|offset| i8::try_from(offset).ok())
        .ok_or_else(failure)?;
    *code.get_mut(displacement).ok_or_else(failure)? = offset as u8;
    Ok(())
}

fn patch_forward_branch(
    code: &mut [u8],
    displacement: usize,
    target: usize,
) -> Result<(), Diagnostic> {
    if target > code.len() {
        return Err(failure());
    }
    let offset = displacement
        .checked_add(4)
        .and_then(|end| target.checked_sub(end))
        .and_then(|offset| i32::try_from(offset).ok())
        .ok_or_else(failure)?;
    put(code, displacement, &offset.to_le_bytes())
}

/// Only bounded statement CFG edges may point backward. Expression and
/// failure edges retain their original forward-only patching.
fn patch_relative_branch(
    code: &mut [u8],
    displacement: usize,
    target: usize,
) -> Result<(), Diagnostic> {
    let end = displacement.checked_add(4).ok_or_else(failure)?;
    if target > code.len() || end > code.len() {
        return Err(failure());
    }
    let target = i64::try_from(target).map_err(|_| failure())?;
    let end = i64::try_from(end).map_err(|_| failure())?;
    let offset = i32::try_from(target - end).map_err(|_| failure())?;
    put(code, displacement, &offset.to_le_bytes())
}

struct StackSlots {
    /// Slots below the locals are reserved for arguments passed to callees.
    local_base: usize,
    temporary_base: usize,
    call_depth: Option<usize>,
    packed: Option<Vec<usize>>,
}

impl StackSlots {
    fn local(&self, index: usize) -> Result<usize, Diagnostic> {
        let index = match &self.packed {
            Some(lanes) => *lanes.get(index).ok_or_else(failure)?,
            None => index,
        };
        self.local_base.checked_add(index).ok_or_else(failure)
    }

    fn temporary(&self, index: usize) -> Result<usize, Diagnostic> {
        self.temporary_base.checked_add(index).ok_or_else(failure)
    }
}

/// Keep final user bindings in a separate stack region from the ephemeral
/// registers reused for each initializer. The verified IR guarantees
/// definite initialization before any Load; no native input pointer exists.
fn text(program: &ScalarProgramIr, checked_arithmetic: bool) -> Result<Code, Diagnostic> {
    let slot_count = program.integer_slot_count();
    let mut max_registers = 0usize;
    let mut total_steps = 0usize;
    for (_, expr) in program.integer_stores() {
        expr.verify()?;
        max_registers = max_registers.max(expr.registers.len());
        total_steps = total_steps
            .checked_add(expr.steps.len())
            .ok_or_else(failure)?;
    }
    let stack_size = slot_count
        .checked_add(max_registers)
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(failure)?;
    let mut code = Code::new(total_steps, false)?;
    code.allocate_stack(stack_size)?;

    let slots = StackSlots {
        local_base: 0,
        temporary_base: slot_count,
        call_depth: None,
        packed: None,
    };
    for (slot, expr) in program.integer_stores() {
        expression(&mut code, expr, &slots, checked_arithmetic, None, None)?;
        code.store_rax(slot)?;
    }

    if checked_arithmetic {
        code.finish_checked_return()?;
    }
    code.restore_stack_and_return(stack_size)?;
    Ok(code)
}

#[derive(Clone, Copy)]
struct ComparisonGuard {
    pc: usize,
    left: usize,
    right: usize,
    op: BinaryOperator,
    rhs_immediate: Option<i32>,
}

/// A conditional-expression guard uses the comparison result after exactly
/// one source work event. Move only the infallible comparison after that
/// event; evaluating the operands and charging their work are unchanged.
/// Reject later reads of the Boolean and alternate entries into the pair.
fn comparison_guards(expr: &ScalarExpressionIr) -> Result<Vec<ComparisonGuard>, Diagnostic> {
    let candidate =
        |steps: &[super::Instruction]| match [&steps[0].kind, &steps[1].kind, &steps[2].kind] {
            [&Operation::Binary {
                dst,
                left,
                right,
                op,
            }, &Operation::Work, &Operation::Branch { condition, .. }]
                if dst == condition && op.is_comparison() =>
            {
                Some((dst, left, right, op))
            }
            _ => None,
        };
    let mut guards = Vec::new();
    if !expr
        .steps
        .windows(3)
        .any(|steps| candidate(steps).is_some())
    {
        return Ok(guards);
    }
    let (reads, targeted) = direct_operand_facts(expr)?;
    for (pc, steps) in expr.steps.windows(3).enumerate() {
        if let Some((dst, left, right, op)) = candidate(steps) {
            if reads[dst] == 1 && !targeted[pc + 1] && !targeted[pc + 2] {
                guards.try_reserve(1).map_err(|_| failure())?;
                let rhs_immediate = if reads[right] == 1
                    && expr.registers[left] == crate::value::ValueType::Integer
                    && !targeted[pc]
                {
                    // Preserve the preceding Work event and never move an
                    // immediate across an alternate entry or a shared use.
                    pc.checked_sub(2).and_then(|start| {
                        match (&expr.steps[start].kind, &expr.steps[start + 1].kind) {
                            (Operation::Integer { dst, value }, Operation::Work)
                                if *dst == right && !targeted[start + 1] =>
                            {
                                i32::try_from(*value).ok()
                            }
                            _ => None,
                        }
                    })
                } else {
                    None
                };
                guards.push(ComparisonGuard {
                    pc,
                    left,
                    right,
                    op,
                    rhs_immediate,
                });
            }
        }
    }
    Ok(guards)
}

/// Verified use counts and alternate incoming edges for local fusions. Only a
/// value with one read and no result role can lose its physical definition.
fn direct_operand_facts(expr: &ScalarExpressionIr) -> Result<(Vec<u8>, Vec<bool>), Diagnostic> {
    let mut reads = Vec::<u8>::new();
    reads
        .try_reserve_exact(expr.registers.len())
        .map_err(|_| failure())?;
    reads.resize(expr.registers.len(), 0);
    let mut targeted = Vec::new();
    targeted
        .try_reserve_exact(expr.steps.len() + 1)
        .map_err(|_| failure())?;
    targeted.resize(expr.steps.len() + 1, false);
    for step in &expr.steps {
        let (_, operands, arguments) = step.kind.register_accesses();
        for input in operands
            .into_iter()
            .flatten()
            .chain(arguments.iter().copied())
        {
            reads[input] = reads[input].saturating_add(1);
        }
        if let Operation::Jump { target } | Operation::Branch { target, .. } = step.kind {
            targeted[target] = true;
        }
    }
    for result in expr.results() {
        reads[result] = reads[result].saturating_add(1);
    }
    Ok((reads, targeted))
}

#[derive(Clone, Copy)]
struct ImmediateRhs {
    pc: usize,
    encoding: RhsEncoding,
}

#[derive(Clone, Copy)]
enum RhsEncoding {
    Alu(i32),
    SignedPowerDivision {
        shift: u8,
        negative: bool,
    },
    Shift {
        width: IntegerWidth,
        count: u8,
    },
    Rotate {
        width: IntegerWidth,
        count: u8,
        left: bool,
    },
}

fn immediate_rhs(expr: &ScalarExpressionIr) -> Result<Vec<ImmediateRhs>, Diagnostic> {
    use BinaryOperator as Op;
    let candidate =
        |steps: &[super::Instruction]| match [&steps[0].kind, &steps[1].kind, &steps[2].kind] {
            [&Operation::Integer { dst, value }, &Operation::Work, &Operation::Binary {
                left, right, op, ..
            }] if dst == right && expr.registers[right] == crate::value::ValueType::Integer => {
                let left_type = expr.registers[left];
                let encoding = match op {
                    Op::ShiftLeft | Op::ShiftRight | Op::UnsignedRight => {
                        let width = IntegerWidth::of(left_type)?;
                        let count = u8::try_from(value).ok()?;
                        if count >= width.bits {
                            return None;
                        }
                        RhsEncoding::Shift { width, count }
                    }
                    Op::Divide | Op::Remainder if left_type == crate::value::ValueType::Integer => {
                        let magnitude = value.unsigned_abs();
                        if !magnitude.is_power_of_two() {
                            return None;
                        }
                        RhsEncoding::SignedPowerDivision {
                            shift: magnitude.trailing_zeros() as u8,
                            negative: value < 0,
                        }
                    }
                    Op::Add | Op::Subtract | Op::Multiply | Op::BitAnd | Op::BitOr | Op::BitXor
                        if left_type == crate::value::ValueType::Integer =>
                    {
                        RhsEncoding::Alu(i32::try_from(value).ok()?)
                    }
                    _ => return None,
                };
                Some((dst, encoding))
            }
            [&Operation::Integer { dst, value }, &Operation::Work, &Operation::FixedIntrinsic {
                left,
                right: Some(right),
                op: Intrinsic::Bits(op),
                ..
            }] if dst == right && matches!(op, Bits::RotateLeft | Bits::RotateRight) => {
                let width = IntegerWidth::fixed(expr.registers[left])?;
                let count = u8::try_from(value).ok()?;
                if count >= width.bits {
                    return None;
                }
                Some((
                    dst,
                    RhsEncoding::Rotate {
                        width,
                        count,
                        left: op == Bits::RotateLeft,
                    },
                ))
            }
            _ => None,
        };
    let mut plan = Vec::new();
    if !expr
        .steps
        .windows(3)
        .any(|steps| candidate(steps).is_some())
    {
        return Ok(plan);
    }
    let (reads, targeted) = direct_operand_facts(expr)?;
    for (pc, steps) in expr.steps.windows(3).enumerate() {
        if let Some((rhs, encoding)) = candidate(steps) {
            if reads[rhs] == 1 && !targeted[pc + 1] && !targeted[pc + 2] {
                plan.try_reserve(1).map_err(|_| failure())?;
                plan.push(ImmediateRhs { pc, encoding });
            }
        }
    }
    Ok(plan)
}

fn expression(
    code: &mut Code,
    expr: &ScalarExpressionIr,
    slots: &StackSlots,
    checked: bool,
    layout: Option<&TemporaryLayout>,
    destination: Option<usize>,
) -> Result<(), Diagnostic> {
    let mut offsets = Vec::new();
    let mut branches = Vec::new();
    // Binding-only kernels keep their original byte-for-byte layout. Only
    // the function backends opt in to verified temporary slot reuse.
    let control_flow = layout.is_some();
    let home = |index| {
        let home = match layout {
            Some(layout) => layout.home(index)?,
            None => TemporaryHome::Stack(index),
        };
        match home {
            TemporaryHome::Stack(slot) => Ok(TemporaryHome::Stack(slots.temporary(slot)?)),
            TemporaryHome::R11 => Ok(TemporaryHome::R11),
        }
    };
    let guards = if control_flow && code.metered && code.profile == NativeProfile::Scalar {
        comparison_guards(expr)?
    } else {
        Vec::new()
    };
    let mut guards = guards.into_iter().peekable();
    let immediates = if control_flow && code.compact_fixed_lanes() {
        immediate_rhs(expr)?
    } else {
        Vec::new()
    };
    let mut immediates = immediates.into_iter().peekable();
    for (pc, step) in expr.steps.iter().enumerate() {
        if control_flow {
            offsets.push(code.data.len());
        }
        if guards.peek().is_some_and(|guard| {
            guard.pc == pc || (guard.rhs_immediate.is_some() && guard.pc == pc + 2)
        }) {
            // The upcoming flag branch consumes the comparison directly
            // and, when planned, encodes its exclusive literal operand.
            continue;
        }
        if immediates.peek().is_some_and(|rhs| rhs.pc == pc) {
            // Keep both source Work events, but do not allocate/store a
            // physical temporary value for the exclusive literal operand.
            continue;
        }
        match step.kind {
            Operation::Work => code.charge_work(step.span)?,
            Operation::Integer { dst, value } => {
                code.integer_rax(value)?;
                code.store_temporary(home(dst)?)?;
            }
            Operation::Boolean { dst, value } if control_flow => {
                code.push(&[0xb8, u8::from(value), 0, 0, 0])?; // mov eax, imm32
                code.store_temporary(home(dst)?)?;
            }
            Operation::Load { dst, slot } => {
                code.load_rax(slots.local(slot)?)?;
                code.store_temporary(home(dst)?)?;
            }
            Operation::Move { dst, src } => {
                code.load_temporary(home(src)?, 0)?;
                code.store_temporary(home(dst)?)?;
            }
            Operation::FixedCast { dst, src } if code.metered => {
                let from =
                    IntegerWidth::of(expr.registers[src]).ok_or_else(|| invalid(step.span))?;
                let to = IntegerWidth::of(expr.registers[dst]).ok_or_else(|| invalid(step.span))?;
                code.load_temporary(home(src)?, 0)?;
                code.fixed_cast(from, to, step.span)?;
                code.store_temporary(home(dst)?)?;
            }
            Operation::FixedIntrinsic {
                dst,
                overflow,
                left,
                right,
                op,
            } if code.metered => {
                let width =
                    IntegerWidth::fixed(expr.registers[left]).ok_or_else(|| invalid(step.span))?;
                code.load_temporary(home(left)?, 0)?;
                if immediates.peek().is_some_and(|rhs| rhs.pc + 2 == pc) {
                    let rhs = immediates.next().expect("peeked literal rotation count");
                    let RhsEncoding::Rotate { width, count, left } = rhs.encoding else {
                        return Err(invalid(step.span));
                    };
                    code.rotate_immediate(width, count, left, step.span)?;
                } else {
                    if let Some(right) = right {
                        code.load_temporary(home(right)?, 1)?;
                    }
                    code.fixed_intrinsic(op, width, step.span)?;
                }
                code.store_temporary(home(dst)?)?;
                if let Some(overflow) = overflow {
                    code.move_register(0, 2)?;
                    code.store_temporary(home(overflow)?)?;
                }
            }
            Operation::Unary { dst, src, op } => {
                code.load_temporary(home(src)?, 0)?;
                if let Some(width) = IntegerWidth::fixed(expr.registers[src]) {
                    code.fixed_unary(op, width, step.span)?;
                    code.store_temporary(home(dst)?)?;
                    continue;
                }
                match op {
                    Unary::BitNot => code.push(&[0x48, 0xf7, 0xd0])?, // not rax
                    Unary::Negate if checked => {
                        code.push(&[0x48, 0xf7, 0xd8])?; // neg rax
                        code.guard_overflow(step.span)?;
                    }
                    // A verified Boolean is canonical zero or one.
                    Unary::Not if control_flow => code.push(&[0x83, 0xf0, 0x01])?,
                    _ => return Err(invalid(step.span)),
                }
                code.store_temporary(home(dst)?)?;
            }
            Operation::Binary {
                dst,
                left,
                right,
                op,
            } => {
                code.load_temporary(home(left)?, 0)?;
                if immediates.peek().is_some_and(|rhs| rhs.pc + 2 == pc) {
                    let rhs = immediates.next().expect("peeked literal RHS");
                    match rhs.encoding {
                        RhsEncoding::Alu(value) => code.binary_immediate(op, value, step.span)?,
                        RhsEncoding::SignedPowerDivision { shift, negative } => code
                            .signed_power_division(
                                op == BinaryOperator::Remainder,
                                shift,
                                negative,
                                step.span,
                            )?,
                        RhsEncoding::Shift { width, count } => {
                            code.shift_immediate(op, width, count, step.span)?
                        }
                        RhsEncoding::Rotate { .. } => return Err(invalid(step.span)),
                    }
                } else {
                    code.load_temporary(home(right)?, 1)?;
                    if let Some(width) = IntegerWidth::fixed(expr.registers[left]) {
                        code.fixed_binary(op, width, step.span)?;
                    } else if control_flow && op.is_comparison() {
                        code.compare(op, true, step.span)?;
                    } else {
                        code.binary(op, checked, step.span)?;
                    }
                }
                code.store_temporary(home(dst)?)?;
            }
            Operation::Index {
                dst,
                index,
                ref elements,
            } if code.metered => {
                code.load_temporary(home(index)?, 1)?;
                // Unsigned comparison also rejects negative signed indices.
                code.push(&[0x48, 0x83, 0xf9, elements.len() as u8])?; // cmp rcx, len
                let span_id = code.record_failure_span(step.span)?;
                code.branch_to_failure(Condition::AboveEqual, CHECKED_KERNEL_ARRAY_INDEX, span_id)?;
                code.load_temporary(home(elements[0])?, 0)?;
                for (position, &element) in elements.iter().enumerate().skip(1) {
                    code.load_temporary(home(element)?, 2)?;
                    code.push(&[0x48, 0x83, 0xf9, position as u8])?; // cmp rcx, position
                    code.push(&[0x48, 0x0f, 0x44, 0xc2])?; // cmove rax, rdx
                }
                code.store_temporary(home(dst)?)?;
            }
            Operation::Branch {
                condition,
                when_true,
                target,
            } if control_flow => {
                let condition = if guards.peek().is_some_and(|guard| guard.pc + 2 == pc) {
                    let guard = guards.next().expect("peeked comparison guard");
                    let signed = IntegerWidth::fixed(expr.registers[guard.left])
                        .map_or(true, |width| width.signed);
                    code.load_temporary(home(guard.left)?, 0)?;
                    if let Some(immediate) = guard.rhs_immediate {
                        code.compare_i64_immediate(immediate)?;
                    } else {
                        code.load_temporary(home(guard.right)?, 1)?;
                        code.compare_operands()?;
                    }
                    comparison_condition(guard.op, signed, when_true)
                        .ok_or_else(|| invalid(step.span))?
                } else {
                    code.load_temporary(home(condition)?, 0)?;
                    code.push(&[0x48, 0x85, 0xc0])?; // test rax, rax
                    if when_true {
                        Condition::NotEqual
                    } else {
                        Condition::Equal
                    }
                };
                branches.push((code.near_branch(condition)?, target));
            }
            Operation::Jump { target } if control_flow => {
                branches.push((code.jump()?, target));
            }
            Operation::Call {
                dst,
                callee,
                ref arguments,
            } if control_flow && code.metered => {
                let outgoing = arguments.len().saturating_sub(REGISTER_ARGUMENTS);
                if arguments.len() > MAX_INTEGER_ARGUMENTS || outgoing > slots.local_base {
                    return Err(invalid(step.span));
                }
                // Argument evaluation already finished. Check the depth before
                // pushing a return address and before loading the ABI registers.
                if let Some(depth) = slots.call_depth {
                    code.prepare_call_depth(depth, step.span)?;
                }
                // RSP is already aligned and points at argument seven's slot
                // at the call site. Copy from the disjoint temporary region.
                for (stack_index, &argument) in
                    arguments.iter().skip(REGISTER_ARGUMENTS).enumerate()
                {
                    code.load_rax(home(argument)?.stack_slot()?)?;
                    code.store_rax(stack_index)?;
                }
                for (&argument, &hardware) in arguments.iter().zip(&INTEGER_ARGUMENT_REGISTERS) {
                    code.stack_operand(
                        0x8b,
                        hardware,
                        slot_offset(home(argument)?.stack_slot()?)?,
                    )?;
                }
                code.call(callee)?;
                code.store_rax(home(dst)?.stack_slot()?)?;
            }
            Operation::Native {
                dst,
                op,
                ref arguments,
            } if code.profile == NativeProfile::Kernel => {
                for (&argument, register) in arguments.iter().zip([1, 0, 8]) {
                    code.load_temporary(home(argument)?, register)?;
                }
                code.kernel_value(op, step.span)?;
                code.store_temporary(home(dst)?)?;
            }
            _ => return Err(invalid(step.span)),
        }
    }
    if control_flow {
        offsets.push(code.data.len());
        resolve_branches(&mut code.data, &offsets, branches)?;
    }
    if let Some(destination) = destination {
        for (offset, register) in expr.results().enumerate() {
            code.load_temporary(home(register)?, 0)?;
            code.store_rax(slots.local(destination + offset)?)?;
        }
        Ok(())
    } else {
        code.load_temporary(home(expr.root)?, 0)
    }
}

fn resolve_branches(
    data: &mut [u8],
    offsets: &[usize],
    branches: Vec<(usize, usize)>,
) -> Result<(), Diagnostic> {
    for (displacement, target) in branches {
        let offset = offsets.get(target).ok_or_else(failure)?;
        patch_forward_branch(data, displacement, *offset)?;
    }
    Ok(())
}

struct FunctionLayout<'a> {
    expressions: Vec<Option<(Cow<'a, ScalarExpressionIr>, TemporaryLayout)>>,
    slots: StackSlots,
    frame_bytes: u32,
    estimated_steps: usize,
}

fn plan_function<'a>(
    program: &'a ScalarProgramIr,
    call_arities: Option<&[usize]>,
    recursive: bool,
    pack_locals: bool,
) -> Result<FunctionLayout<'a>, Diagnostic> {
    if !program.is_function() || program.parameters() > MAX_INTEGER_ARGUMENTS {
        return Err(failure());
    }
    let mut max_registers = 0;
    let mut outgoing = 0;
    let mut calls = false;
    let mut estimated_steps = program.operations().len();
    let mut expressions = Vec::with_capacity(program.operations().len());
    for step in program.operations() {
        let Some(value) = step.kind.expression() else {
            expressions.push(None);
            continue;
        };
        let value = value.optimize_verified(call_arities)?;
        let mut layout = TemporaryLayout::plan_verified(&value)?;
        if call_arities.is_some() {
            layout.allocate_r11(&value);
        }
        max_registers = max_registers.max(layout.count());
        for instruction in &value.steps {
            if let Operation::Call { arguments, .. } = &instruction.kind {
                calls = true;
                outgoing = outgoing.max(arguments.len().saturating_sub(REGISTER_ARGUMENTS));
            }
        }
        estimated_steps = estimated_steps
            .checked_add(value.steps.len())
            .ok_or_else(failure)?;
        expressions.push(Some((value, layout)));
    }
    let storage = pack_locals.then(|| LocalStorage::plan(program));
    let local_count = storage
        .as_ref()
        .map_or(program.integer_slot_count(), |layout| layout.lane_count);
    let local_end = outgoing.checked_add(local_count).ok_or_else(failure)?;
    let call_depth = (recursive && calls).then_some(local_end);
    let temporary_base = local_end
        .checked_add(usize::from(call_depth.is_some()))
        .ok_or_else(failure)?;
    let slots = StackSlots {
        local_base: outgoing,
        temporary_base,
        call_depth,
        packed: storage.map(|layout| layout.physical_lanes),
    };
    Ok(FunctionLayout {
        expressions,
        frame_bytes: frame_bytes(slots.temporary_base, max_registers)?,
        slots,
        estimated_steps,
    })
}

fn append_function(
    code: &mut Code,
    program: &ScalarProgramIr,
    layout: &FunctionLayout<'_>,
    initial_budget: Option<u32>,
) -> Result<(), Diagnostic> {
    if program.is_bounded() != code.metered {
        return Err(failure());
    }
    let statement_work = program.operations().iter().filter(|step| step.charge_work);
    let expression_work = layout
        .expressions
        .iter()
        .flatten()
        .flat_map(|(expression, _)| &expression.steps)
        .filter(|step| matches!(step.kind, Operation::Work));
    code.pack_local_failures = code.compact_fixed_lanes()
        && statement_work
            .map(|_| ())
            .chain(expression_work.map(|_| ()))
            .take(COMPACT_FAILURE_MIN_SITES)
            .count()
            == COMPACT_FAILURE_MIN_SITES;
    let parameters = program.parameters();
    let register_count = parameters.min(REGISTER_ARGUMENTS);
    let registers = &INTEGER_ARGUMENT_REGISTERS[..register_count];
    let stack_size = layout.frame_bytes;
    let slots = &layout.slots;
    code.allocate_stack(stack_size)?;
    if let Some(depth) = slots.call_depth {
        code.store_argument(depth, TEMPORARY_REGISTER)?;
    }
    for (slot, register) in registers.iter().copied().enumerate() {
        code.store_argument(slots.local(slot)?, register)?;
    }
    // Copy caller-owned arguments into ordinary verified local slots; never
    // write into the caller's frame or consume its return address as a value.
    for slot in register_count..parameters {
        code.copy_stack_argument(slots.local(slot)?, slot - register_count, stack_size)?;
    }

    if let Some(max_work) = initial_budget {
        code.start_meter(max_work)?;
    }

    let mut offsets = Vec::with_capacity(program.operations().len() + 1);
    let mut branches = Vec::new();
    let mut returns = Vec::new();
    // A terminal Return may fall into the same success epilogue. Only
    // proven emission-free retirement bookkeeping may follow it; never
    // skip any other branch, value calculation or work charge.
    let last_emitted_step = if code.compact_frame() {
        program
            .operations()
            .iter()
            .zip(&layout.expressions)
            .rposition(|(step, expression)| {
                step.charge_work
                    || expression.is_some()
                    || !matches!(step.kind, ProgramOp::Retire { .. })
            })
    } else {
        None
    };
    for (pc, (step, planned)) in program
        .operations()
        .iter()
        .zip(&layout.expressions)
        .enumerate()
    {
        offsets.push(code.data.len());
        if step.charge_work {
            code.charge_work(step.span)?;
        }
        if let Some((value, layout)) = planned {
            let destination = match step.kind {
                ProgramOp::Store { slot, .. } => Some(slot),
                _ => None,
            };
            expression(code, value, slots, true, Some(layout), destination)?;
        }
        match &step.kind {
            ProgramOp::Store { .. } => {}
            ProgramOp::Update {
                slot,
                operator,
                operator_span,
                ..
            } => {
                // Pure calls cannot write their caller's slots. Reading the
                // LHS here yields the same value as the interpreter snapshot.
                code.push(&[0x48, 0x89, 0xc1])?; // mov rcx, rax
                let kind = program.slot_kind(*slot).ok_or_else(|| invalid(step.span))?;
                let home = slots.local(*slot)?;
                code.load_rax(home)?;
                if let Some(width) = IntegerWidth::fixed(kind) {
                    code.fixed_binary(*operator, width, *operator_span)?;
                } else {
                    code.binary(*operator, true, *operator_span)?;
                }
                code.store_rax(home)?;
            }
            ProgramOp::Return { .. } => {
                if last_emitted_step != Some(pc) {
                    returns.push(code.jump()?);
                }
            }
            ProgramOp::JumpIfFalse { target, .. } => {
                code.push(&[0x48, 0x85, 0xc0])?; // test rax, rax
                branches.push((code.near_branch(Condition::Equal)?, *target));
            }
            ProgramOp::Jump { target } => branches.push((code.jump()?, *target)),
            ProgramOp::RepeatInit {
                count_slot,
                index_slot,
                ..
            } if code.metered => {
                code.guard_repeat_count(step.span)?;
                code.store_rax(slots.local(*count_slot)?)?;
                code.integer_rax(0)?;
                code.store_rax(slots.local(*index_slot)?)?;
            }
            ProgramOp::RepeatGuard {
                count_slot,
                index_slot,
                target,
            } if code.metered => {
                code.load_rax(slots.local(*index_slot)?)?;
                code.load_rcx(slots.local(*count_slot)?)?;
                code.push(&[0x48, 0x39, 0xc8])?; // cmp rax, rcx
                branches.push((code.near_branch(Condition::GreaterEqual)?, *target));
            }
            ProgramOp::RepeatNext { index_slot } if code.metered => {
                let index_slot = slots.local(*index_slot)?;
                code.load_rax(index_slot)?;
                code.push(&[0x48, 0x83, 0xc0, 0x01])?; // add rax, 1
                code.guard_overflow(step.span)?;
                code.store_rax(index_slot)?;
            }
            ProgramOp::LoopControl { target, .. } if code.metered => {
                branches.push((code.jump()?, *target));
            }
            ProgramOp::Retire { .. } => {
                // Scalar slots own no heap payload. Definite initialization
                // prevents any read following their lexical retirement.
            }
            ProgramOp::PrintLiteral { text } if code.console.is_some() => {
                code.firmware_print(text, step.span)?;
            }
            ProgramOp::NativeStatement(op)
                if NativeIntrinsic::Statement(*op).available(code.profile) =>
            {
                match op {
                    NativeStatement::Pause => code.push(&[0xf3, 0x90])?,
                    NativeStatement::Fence => code.push(&[0x0f, 0xae, 0xf0])?, // mfence
                    NativeStatement::Breakpoint => code.push(&[0xcc])?,        // int3
                }
            }
            ProgramOp::Evaluate { .. } if code.profile == NativeProfile::Kernel => {}
            _ => return Err(invalid(step.span)),
        }
    }
    let success = code.data.len();
    offsets.push(success);
    if code.metered {
        for (displacement, target) in branches {
            let offset = *offsets.get(target).ok_or_else(failure)?;
            patch_relative_branch(&mut code.data, displacement, offset)?;
        }
    } else {
        resolve_branches(&mut code.data, &offsets, branches)?;
    }
    for displacement in returns {
        patch_forward_branch(&mut code.data, displacement, success)?;
    }
    code.finish_checked_return()?;
    code.restore_stack_and_return(stack_size)?;
    Ok(())
}

fn function_text(
    program: &ScalarProgramIr,
    budget: Option<u32>,
) -> Result<(Code, FreestandingCallLayout), Diagnostic> {
    program.verify()?;
    let layout = plan_function(program, None, false, false)?;
    let mut code = Code::new(layout.estimated_steps, true)?;
    code.metered = budget.is_some();
    append_function(&mut code, program, &layout, budget)?;
    Ok((
        code,
        FreestandingCallLayout {
            frame_bytes: layout.frame_bytes,
            integer_arguments: program.parameters(),
        },
    ))
}

fn put(target: &mut [u8], at: usize, bytes: &[u8]) -> Result<(), Diagnostic> {
    let end = at.checked_add(bytes.len()).ok_or_else(failure)?;
    target
        .get_mut(at..end)
        .ok_or_else(failure)?
        .copy_from_slice(bytes);
    Ok(())
}
fn u16at(target: &mut [u8], at: usize, value: u16) -> Result<(), Diagnostic> {
    put(target, at, &value.to_le_bytes())
}
fn u32at(target: &mut [u8], at: usize, value: u32) -> Result<(), Diagnostic> {
    put(target, at, &value.to_le_bytes())
}
fn u64at(target: &mut [u8], at: usize, value: u64) -> Result<(), Diagnostic> {
    put(target, at, &value.to_le_bytes())
}

#[allow(clippy::too_many_arguments)]
fn section(
    output: &mut [u8],
    table: FileRegion,
    index: usize,
    name: u32,
    kind: u32,
    flags: u64,
    region: Option<FileRegion>,
    link: u32,
    info: u32,
    entry_size: u64,
) -> Result<(), Diagnostic> {
    if index >= SECTION_COUNT
        || table.size() != SECTION_COUNT * SECTION_HEADER_BYTES
        || table.end()? > output.len()
    {
        return Err(failure());
    }
    let (offset, size, alignment) = region.map_or((0, 0, 1), |region| {
        (region.offset(), region.size(), region.alignment())
    });
    let mut header = [0u8; SECTION_HEADER_BYTES];
    u32at(&mut header, 0, name)?;
    u32at(&mut header, 4, kind)?;
    u64at(&mut header, 8, flags)?;
    u64at(&mut header, 24, offset as u64)?;
    u64at(&mut header, 32, size as u64)?;
    u32at(&mut header, 40, link)?;
    u32at(&mut header, 44, info)?;
    u64at(&mut header, 48, alignment as u64)?;
    u64at(&mut header, 56, entry_size)?;
    put(
        output,
        table.offset() + index * SECTION_HEADER_BYTES,
        &header,
    )
}

pub(super) fn emit(program: &ScalarProgramIr) -> Result<Vec<u8>, Diagnostic> {
    let code = text(program, false)?;
    object(&code.data, b"\0scarp_scalar_kernel\0")
}

pub(super) fn emit_checked(program: &ScalarProgramIr) -> Result<CheckedElf64Kernel, Diagnostic> {
    let code = text(program, true)?;
    let object = object(&code.data, b"\0scarp_checked_scalar_kernel\0")?;
    Ok(CheckedElf64Kernel {
        object,
        failure_spans: code.failure_spans,
    })
}

pub(super) fn emit_function_with_layout(
    program: &ScalarProgramIr,
    budget: Option<u32>,
) -> Result<(CheckedElf64Kernel, FreestandingCallLayout), Diagnostic> {
    let (code, layout) = function_text(program, budget)?;
    let strings: &[u8] = if budget.is_some() {
        b"\0scarp_bounded_integer_function\0"
    } else {
        b"\0scarp_checked_integer_function\0"
    };
    let object = object(&code.data, strings)?;
    Ok((
        CheckedElf64Kernel {
            object,
            failure_spans: code.failure_spans,
        },
        layout,
    ))
}

pub(super) fn emit_bounded_entry(
    graph: &ScalarCallGraph,
    max_work: u32,
    max_stack_bytes: u32,
) -> Result<FreestandingEntry, Diagnostic> {
    let lowered = bounded_entry_text(graph, max_work, max_stack_bytes, NativeProfile::Scalar, 0)?;
    let object = object_with_entry(
        &lowered.code.data,
        b"\0scarp_bounded_integer_entry\0",
        lowered.entry_bytes,
    )?;
    Ok(FreestandingEntry {
        kernel: CheckedElf64Kernel {
            object,
            failure_spans: lowered.code.failure_spans,
        },
        entry_layout: lowered.layout,
        max_active_frames: lowered.stack.frames,
        peak_stack_bytes: lowered.stack.bytes,
    })
}

pub(super) fn emit_linux_executable(
    graph: &ScalarCallGraph,
    max_work: u32,
    max_stack_bytes: u32,
) -> Result<LinuxExecutable, Diagnostic> {
    let lowered = bounded_entry_text(graph, max_work, max_stack_bytes, NativeProfile::Scalar, 0)?;
    if lowered.layout.integer_arguments != 0 {
        return Err(crate::diagnostics::Diagnostic::new(
            crate::diagnostics::DiagnosticKind::NativeUnsupported,
            Span::default(),
            "Linux executable entry must have zero parameters",
        ));
    }
    Ok(LinuxExecutable {
        image: executable::image(&lowered.code.data)?,
        max_active_frames: lowered.stack.frames,
        peak_stack_bytes: lowered.stack.bytes,
    })
}

pub(super) fn emit_flat_entry(
    graph: &ScalarCallGraph,
    max_work: u32,
    max_stack_bytes: u32,
) -> Result<FlatEntry, Diagnostic> {
    let lowered = bounded_entry_text(graph, max_work, max_stack_bytes, NativeProfile::Scalar, 0)?;
    Ok(FlatEntry {
        bytes: lowered.code.data,
        failure_spans: lowered.code.failure_spans,
        entry_layout: lowered.layout,
        max_active_frames: lowered.stack.frames,
        peak_stack_bytes: lowered.stack.bytes,
    })
}

pub(super) fn emit_uefi_application(
    graph: &ScalarCallGraph,
    max_work: u32,
    max_stack_bytes: u32,
) -> Result<UefiApplication, Diagnostic> {
    let lowered = bounded_entry_text(
        graph,
        max_work,
        max_stack_bytes,
        NativeProfile::Firmware,
        uefi::ENTRY_FRAME_BYTES,
    )?;
    Ok(UefiApplication {
        image: uefi::image(lowered.code)?,
        max_active_frames: lowered.stack.frames,
        peak_stack_bytes: lowered.stack.bytes,
    })
}

pub(super) fn emit_uefi_kernel(
    loader: &ScalarCallGraph,
    kernel: &ScalarCallGraph,
    max_work: u32,
    max_stack_bytes: u32,
) -> Result<UefiKernel, UefiKernelError> {
    if max_stack_bytes < uefi_kernel::MIN_LOADER_STACK {
        return Err(UefiKernelError::Loader(Diagnostic::new(
            crate::diagnostics::DiagnosticKind::NativeUnsupported,
            Span::default(),
            format!(
                "the firmware handoff requires {} generated stack bytes",
                uefi_kernel::MIN_LOADER_STACK
            ),
        )));
    }
    let loader = bounded_entry_text(
        loader,
        max_work,
        max_stack_bytes,
        NativeProfile::Firmware,
        uefi_kernel::LOADER_FRAME_BYTES,
    )
    .map_err(UefiKernelError::Loader)?;
    let kernel = bounded_entry_text(kernel, max_work, max_stack_bytes, NativeProfile::Kernel, 0)
        .map_err(UefiKernelError::Kernel)?;
    let loader_stack_bytes = loader.stack.bytes.max(uefi_kernel::MIN_LOADER_STACK);
    let kernel_stack_bytes = kernel.stack.bytes;
    let (image, kernel_failure_spans) =
        uefi_kernel::image(loader.code, kernel.code).map_err(UefiKernelError::Image)?;
    Ok(UefiKernel {
        image,
        loader_stack_bytes,
        kernel_stack_bytes,
        kernel_failure_spans,
    })
}

struct BoundedEntryText {
    code: Code,
    layout: FreestandingCallLayout,
    stack: super::program::StackBound,
    entry_bytes: usize,
}

fn bounded_entry_text(
    graph: &ScalarCallGraph,
    max_work: u32,
    max_stack_bytes: u32,
    profile: NativeProfile,
    entry_frame_bytes: u32,
) -> Result<BoundedEntryText, Diagnostic> {
    let bodies = graph.bodies();
    let entry = graph.entry();
    let recursion_frames = graph.recursion_frames();
    let arities: Vec<_> = bodies.iter().map(ScalarProgramIr::parameters).collect();
    let layouts = bodies
        .iter()
        .map(|body| {
            plan_function(
                body,
                Some(&arities),
                recursion_frames.is_some(),
                profile != NativeProfile::Scalar,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let frame_sizes = layouts
        .iter()
        .map(|layout| layout.frame_bytes)
        .collect::<Vec<_>>();
    let order = graph.emission_order();
    let mut entry_overhead = entry_frame_bytes;
    if profile == NativeProfile::Firmware
        && order.iter().any(|&id| {
            bodies[id]
                .operations()
                .iter()
                .any(|step| matches!(step.kind, ProgramOp::PrintLiteral { .. }))
        })
    {
        entry_overhead += uefi::CONSOLE_CALL_BYTES;
    }
    let stack = graph.verify_stack(&frame_sizes, max_stack_bytes, entry_overhead)?;
    let entry_layout = FreestandingCallLayout {
        frame_bytes: frame_sizes[entry],
        integer_arguments: bodies[entry].parameters(),
    };
    let steps = order.iter().try_fold(0usize, |sum, &id| {
        sum.checked_add(layouts[id].estimated_steps)
            .ok_or_else(failure)
    })?;
    let mut code = Code::new(steps, true)?;
    code.metered = true;
    code.profile = profile;
    code.console = (profile == NativeProfile::Firmware).then(uefi::ConsoleLiterals::default);
    let mut targets = vec![None; bodies.len()];
    let mut entry_bytes = 0;
    for id in order {
        let is_entry = id == entry;
        // Calls to the named entry from another source function must not reset
        // the work or depth allowance. Its internal target starts at the
        // body's prologue, after the one-time external initialization.
        if is_entry {
            code.start_meter(max_work)?;
            if let Some(frames) = recursion_frames {
                code.start_call_depth(frames)?;
            }
        }
        targets[id] = Some(code.data.len());
        append_function(&mut code, &bodies[id], &layouts[id], None)?;
        if is_entry {
            entry_bytes = code.data.len();
        }
    }
    for &(displacement, callee) in &code.call_fixups {
        let target = targets.get(callee).copied().flatten().ok_or_else(failure)?;
        patch_relative_branch(&mut code.data, displacement, target)?;
    }
    Ok(BoundedEntryText {
        code,
        layout: entry_layout,
        stack,
        entry_bytes,
    })
}

fn object(machine: &[u8], strings: &[u8]) -> Result<Vec<u8>, Diagnostic> {
    object_with_entry(machine, strings, machine.len())
}

fn object_with_entry(
    machine: &[u8],
    strings: &[u8],
    entry_bytes: usize,
) -> Result<Vec<u8>, Diagnostic> {
    if !(1..=machine.len()).contains(&entry_bytes) {
        return Err(failure());
    }
    // Offsets are into shstrtab, starting with the required NUL name.
    const SHSTR: &[u8] = b"\0.text\0.symtab\0.strtab\0.shstrtab\0.note.GNU-stack\0";
    let [0, symbol_name @ .., 0] = strings else {
        return Err(failure());
    };
    if !symbol_name
        .iter()
        .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        return Err(failure());
    }
    let layout = ObjectLayout::plan(machine.len(), strings.len(), SHSTR.len())?;
    let total = layout.section_headers.end()?;

    let mut object = Vec::new();
    object.try_reserve_exact(total).map_err(|_| failure())?;
    object.resize(total, 0);
    put(&mut object, 0, b"\x7fELF")?;
    put(&mut object, 4, &[2, 1, 1])?; // ELFCLASS64, ELFDATA2LSB, EV_CURRENT
    u16at(&mut object, 16, 1)?; // ET_REL
    u16at(&mut object, 18, 62)?; // EM_X86_64
    u32at(&mut object, 20, 1)?;
    u64at(&mut object, 40, layout.section_headers.offset() as u64)?;
    u16at(&mut object, 52, ELF_HEADER_BYTES as u16)?;
    u16at(&mut object, 58, SECTION_HEADER_BYTES as u16)?;
    u16at(&mut object, 60, SECTION_COUNT as u16)?;
    u16at(&mut object, 62, 4)?; // .shstrtab index

    put(&mut object, layout.text.offset(), machine)?;
    let mut symbols = [0u8; 2 * SYMBOL_BYTES]; // null symbol and one global function
    let global = &mut symbols[SYMBOL_BYTES..];
    u32at(global, 0, 1)?; // name offset in .strtab
    global[4] = 0x12; // STB_GLOBAL | STT_FUNC
    u16at(global, 6, 1)?; // .text section
    u64at(global, 16, entry_bytes as u64)?;
    put(&mut object, layout.symbols.offset(), &symbols)?;
    put(&mut object, layout.strings.offset(), strings)?;
    put(&mut object, layout.section_names.offset(), SHSTR)?;

    // Null, executable .text, symtab, strtab, shstrtab, GNU noexec-stack.
    section(
        &mut object,
        layout.section_headers,
        1,
        1,
        1,
        6,
        Some(layout.text),
        0,
        0,
        0,
    )?;
    section(
        &mut object,
        layout.section_headers,
        2,
        7,
        2,
        0,
        Some(layout.symbols),
        3,
        1,
        SYMBOL_BYTES as u64,
    )?;
    section(
        &mut object,
        layout.section_headers,
        3,
        15,
        3,
        0,
        Some(layout.strings),
        0,
        0,
        0,
    )?;
    section(
        &mut object,
        layout.section_headers,
        4,
        23,
        3,
        0,
        Some(layout.section_names),
        0,
        0,
        0,
    )?;
    section(
        &mut object,
        layout.section_headers,
        5,
        33,
        1,
        0,
        None,
        0,
        0,
        0,
    )?;
    Ok(object)
}

#[cfg(test)]
mod encoding_tests {
    use super::*;

    #[test]
    fn compact_failure_representation_rejects_truncation() {
        for status in [0, 1, 14, 255] {
            for span in [0, 1, 255, 256, 65535, 0x00ff_ffff] {
                let local = packed_failure_payload(status, span).unwrap();
                let restored = (u64::from(local >> 8) << 32) | u64::from(local & 0xff);
                assert_eq!(restored, (u64::from(span) << 32) | u64::from(status));
            }
        }
        assert!(packed_failure_payload(256, 0).is_none());
        assert!(packed_failure_payload(7, 0x0100_0000).is_none());
        assert!(packed_failure_payload(14, u32::MAX).is_none());
    }

    #[test]
    fn compact_failure_and_full_call_fixups_land_on_different_entries() {
        let mut code = Code::new(1, true).unwrap();
        code.pack_local_failures = true;
        code.branch_to_failure(Condition::Below, 4, 700).unwrap();
        code.branch_to_failure(Condition::Equal, 2, 0x0100_0000)
            .unwrap();
        code.call(0).unwrap();
        let local = code.packed_branches_to_failure[0];
        let full = code.branches_to_failure.clone();
        let start = code.data.len();
        code.finish_checked_return().unwrap();
        let destination = |displacement| {
            let after = displacement + 4;
            let offset = i32::from_le_bytes(code.data[displacement..after].try_into().unwrap());
            after + usize::try_from(offset).unwrap()
        };
        assert_eq!(destination(local), start + 4);
        assert_eq!(
            &code.data[start + 4..start + 4 + EXPAND_FAILURE_PAYLOAD.len()],
            EXPAND_FAILURE_PAYLOAD
        );
        assert!(full
            .into_iter()
            .all(|site| destination(site) == start + 4 + EXPAND_FAILURE_PAYLOAD.len()));
        assert!(code.packed_branches_to_failure.is_empty());
        assert!(code.branches_to_failure.is_empty());
    }

    #[test]
    fn local_division_branches_never_wrap_displacements() {
        let mut code = [0_u8; 130];
        patch_short_forward_branch(&mut code, 0, 128).unwrap();
        assert_eq!(code[0], 127);
        assert!(patch_short_forward_branch(&mut code, 0, 129).is_err());
        assert!(patch_short_forward_branch(&mut code, 1, 1).is_err());
        assert!(patch_short_forward_branch(&mut code, 129, 131).is_err());
        assert!(patch_short_forward_branch(&mut code, usize::MAX, 130).is_err());
        patch_short_forward_branch(&mut code, 129, 130).unwrap();
        assert_eq!(code[129], 0);
    }

    #[test]
    fn compact_signed_division_shares_the_failure_span_and_excludes_legacy() {
        let span = Span::new(18, 19);
        for remainder in [false, true] {
            for (minimum, expected) in [
                (i64::MIN, &[0x48, 0xf7, 0xd8][..]), // neg rax
                (-128, &[0x48, 0x83, 0xf8, 0x80][..]),
                (-32768, &[0x48, 0x3d, 0, 0x80, 0xff, 0xff][..]),
                (-2147483648, &[0x48, 0x3d, 0, 0, 0, 0x80][..]),
            ] {
                let mut hosted = Code::new(1, true).unwrap();
                hosted.metered = true;
                hosted.signed_division(remainder, minimum, span).unwrap();
                assert_eq!(hosted.failure_spans, [span]);
                assert_eq!(hosted.branches_to_failure.len(), 2);
                assert!(hosted
                    .data
                    .windows(expected.len())
                    .any(|bytes| bytes == expected));
                for (profile, metered) in [
                    (NativeProfile::Scalar, false),
                    (NativeProfile::Firmware, true),
                    (NativeProfile::Kernel, true),
                ] {
                    let mut legacy = Code::new(1, true).unwrap();
                    legacy.profile = profile;
                    legacy.metered = metered;
                    legacy.signed_division(remainder, minimum, span).unwrap();
                    assert_eq!(legacy.failure_spans, [span]);
                    assert_eq!(legacy.branches_to_failure.len(), 2);
                    assert!(hosted.data.len() < legacy.data.len());
                    assert!(!legacy
                        .data
                        .windows(expected.len())
                        .any(|bytes| bytes == expected));
                }
            }
        }
    }

    #[test]
    fn hosted_narrow_normalization_uses_single_flag_neutral_instructions() {
        for (bits, signed, expected) in [
            (8, true, &[0x48, 0x0f, 0xbe, 0xc0][..]),
            (8, false, &[0x0f, 0xb6, 0xc0][..]),
            (16, true, &[0x48, 0x0f, 0xbf, 0xc0][..]),
            (16, false, &[0x0f, 0xb7, 0xc0][..]),
            (32, true, &[0x48, 0x63, 0xc0][..]),
            (32, false, &[0x89, 0xc0][..]),
            (64, true, &[][..]),
            (64, false, &[][..]),
        ] {
            let width = IntegerWidth { bits, signed };
            let mut hosted = Code::new(1, true).unwrap();
            hosted.metered = true;
            hosted.normalize_width(width).unwrap();
            assert_eq!(hosted.data, expected);
            for (profile, metered) in [
                (NativeProfile::Scalar, false),
                (NativeProfile::Firmware, true),
                (NativeProfile::Kernel, true),
            ] {
                let mut legacy = Code::new(1, true).unwrap();
                legacy.metered = metered;
                legacy.profile = profile;
                legacy.normalize_width(width).unwrap();
                if bits == 64 {
                    assert!(legacy.data.is_empty());
                } else {
                    let shift = 64 - bits;
                    let opcode = if signed { 0xf8 } else { 0xe8 };
                    assert_eq!(
                        legacy.data,
                        [0x48, 0xc1, 0xe0, shift, 0x48, 0xc1, opcode, shift]
                    );
                }
            }
        }
    }

    #[test]
    fn immediate_rhs_plan_requires_an_exclusive_encodable_integer_on_every_edge() {
        use super::super::Instruction;
        use crate::value::ValueType;

        let wrap = |kind| Instruction {
            kind,
            span: Span::default(),
        };
        let base = ScalarExpressionIr {
            registers: vec![ValueType::Integer; 3],
            slots: Vec::new(),
            root: 2,
            result_width: 1,
            steps: [
                Operation::Integer { dst: 0, value: 2 },
                Operation::Integer {
                    dst: 1,
                    value: -128,
                },
                Operation::Work,
                Operation::Binary {
                    dst: 2,
                    left: 0,
                    right: 1,
                    op: BinaryOperator::Add,
                },
            ]
            .into_iter()
            .map(wrap)
            .collect(),
        };
        let plan = immediate_rhs(&base).unwrap();
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].pc, 1);
        assert!(matches!(plan[0].encoding, RhsEncoding::Alu(-128)));

        let mut wide = base.clone();
        wide.steps[1].kind = Operation::Integer {
            dst: 1,
            value: 1_i64 << 31,
        };
        assert!(immediate_rhs(&wide).unwrap().is_empty());

        let mut returned_literal = base.clone();
        returned_literal.root = 1;
        assert!(immediate_rhs(&returned_literal).unwrap().is_empty());

        let mut separate_read = base.clone();
        separate_read
            .steps
            .push(wrap(Operation::Move { dst: 2, src: 1 }));
        assert!(immediate_rhs(&separate_read).unwrap().is_empty());

        for target in [2, 3] {
            let mut alternate_entry = base.clone();
            alternate_entry.steps[0].kind = Operation::Jump { target };
            assert!(immediate_rhs(&alternate_entry).unwrap().is_empty());
        }
    }

    #[test]
    fn comparison_guard_plan_requires_exclusive_use_and_control_flow_entry() {
        use super::super::Instruction;
        use crate::value::ValueType;

        let wrap = |kind| Instruction {
            kind,
            span: Span::default(),
        };
        let guard = ScalarExpressionIr {
            registers: vec![ValueType::Integer, ValueType::Integer, ValueType::Boolean],
            slots: Vec::new(),
            root: 0,
            result_width: 1,
            steps: [
                Operation::Integer { dst: 0, value: 2 },
                Operation::Integer { dst: 1, value: 3 },
                Operation::Binary {
                    dst: 2,
                    left: 0,
                    right: 1,
                    op: BinaryOperator::Less,
                },
                Operation::Work,
                Operation::Branch {
                    condition: 2,
                    when_true: true,
                    target: 5,
                },
            ]
            .into_iter()
            .map(wrap)
            .collect(),
        };
        assert_eq!(comparison_guards(&guard).unwrap()[0].pc, 2);

        let mut read_again = guard.clone();
        read_again.steps.push(wrap(Operation::Branch {
            condition: 2,
            when_true: false,
            target: 6,
        }));
        assert!(comparison_guards(&read_again).unwrap().is_empty());

        let mut observable_result = guard.clone();
        observable_result.root = 2;
        assert!(comparison_guards(&observable_result).unwrap().is_empty());

        // The verified guard planner must never move a compare over a PC
        // with another explicit incoming edge, even if the taken path is
        // unreachable when running this particular fixture.
        for target in [3, 4] {
            let mut external_edge = guard.clone();
            external_edge.steps[0].kind = Operation::Jump { target };
            assert!(comparison_guards(&external_edge).unwrap().is_empty());
        }
    }

    #[test]
    fn comparison_immediate_requires_fit_and_exclusive_reaching_definition() {
        use super::super::Instruction;
        use crate::value::ValueType;

        let wrap = |kind| Instruction {
            kind,
            span: Span::default(),
        };
        let expression = ScalarExpressionIr {
            registers: vec![ValueType::Integer, ValueType::Integer, ValueType::Boolean],
            slots: Vec::new(),
            root: 0,
            result_width: 1,
            steps: [
                Operation::Integer { dst: 0, value: 2 },
                Operation::Integer {
                    dst: 1,
                    value: -128,
                },
                Operation::Work,
                Operation::Binary {
                    dst: 2,
                    left: 0,
                    right: 1,
                    op: BinaryOperator::Less,
                },
                Operation::Work,
                Operation::Branch {
                    condition: 2,
                    when_true: false,
                    target: 6,
                },
            ]
            .into_iter()
            .map(wrap)
            .collect(),
        };

        let plan = comparison_guards(&expression).unwrap();
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].rhs_immediate, Some(-128));

        let mut too_wide = expression.clone();
        too_wide.steps[1].kind = Operation::Integer {
            dst: 1,
            value: 1_i64 << 31,
        };
        assert_eq!(comparison_guards(&too_wide).unwrap()[0].rhs_immediate, None);

        let mut retained = expression.clone();
        retained.root = 1;
        assert_eq!(comparison_guards(&retained).unwrap()[0].rhs_immediate, None);

        for target in [2, 3] {
            let mut alternate = expression.clone();
            alternate.steps[0].kind = Operation::Jump { target };
            assert_eq!(
                comparison_guards(&alternate).unwrap()[0].rhs_immediate,
                None
            );
        }
    }

    #[test]
    fn hosted_stack_adjustments_respect_signed_immediate_boundaries_and_full_pages() {
        for (size, sub, add) in [
            (0, &[][..], &[][..]),
            (1, &[0x48, 0x83, 0xec, 1][..], &[0x48, 0x83, 0xc4, 1][..]),
            (
                127,
                &[0x48, 0x83, 0xec, 127][..],
                &[0x48, 0x83, 0xc4, 127][..],
            ),
            (
                128,
                &[0x48, 0x81, 0xec, 128, 0, 0, 0][..],
                &[0x48, 0x81, 0xc4, 128, 0, 0, 0][..],
            ),
        ] {
            let mut code = Code::new(0, true).unwrap();
            code.metered = true;
            code.allocate_stack(size).unwrap();
            assert_eq!(code.data, sub);
            code.restore_stack_and_return(size).unwrap();
            assert_eq!(&code.data[sub.len()..code.data.len() - 1], add);
            assert_eq!(code.data.last(), Some(&0xc3));
        }

        let mut code = Code::new(0, true).unwrap();
        code.metered = true;
        let size = 2 * STACK_PROBE_INTERVAL + 127;
        code.allocate_stack(size).unwrap();
        code.restore_stack_and_return(size).unwrap();
        let probe = [0x48, 0x81, 0xec, 0, 0x10, 0, 0, 0xc6, 0x04, 0x24, 0];
        assert_eq!(&code.data[..11], &probe);
        assert_eq!(&code.data[11..22], &probe);
        assert_eq!(&code.data[22..26], &[0x48, 0x83, 0xec, 127]);
        assert_eq!(&code.data[26..29], &[0x48, 0x81, 0xc4]);
        assert_eq!(&code.data[29..33], &size.to_le_bytes());
        assert_eq!(&code.data[33..], &[0xc3]);
    }

    #[test]
    fn compact_prologue_probes_all_full_pages_and_restores_the_entire_frame() {
        let mut code = Code::new(0, true).unwrap();
        let size = 2 * STACK_PROBE_INTERVAL + 24;
        code.allocate_stack(size).unwrap();
        code.restore_stack_and_return(size).unwrap();
        let probe = [0x48, 0x81, 0xec, 0, 0x10, 0, 0, 0xc6, 0x04, 0x24, 0];
        assert_eq!(&code.data[..11], &probe);
        assert_eq!(&code.data[11..22], &probe);
        assert_eq!(&code.data[22..29], &[0x48, 0x81, 0xec, 24, 0, 0, 0]);
        assert_eq!(&code.data[29..32], &[0x48, 0x81, 0xc4]);
        assert_eq!(&code.data[32..36], &size.to_le_bytes());
        assert_eq!(&code.data[36..], &[0xc3]);
    }

    #[test]
    fn object_rejects_missing_text_and_invalid_symbol_tables() {
        assert!(object(&[], b"\0f\0").is_err());
        for strings in [
            &b""[..],
            b"\0\0",
            b"f\0",
            b"\0f",
            b"\0f\0g\0",
            b"\0f.\0",
            b"\0\xff\0",
        ] {
            assert!(object(&[0xc3], strings).is_err());
        }
        assert!(object(&[0xc3], b"\0scarp_test\0").is_ok());
    }

    #[test]
    fn bounded_statement_branches_encode_signed_relative_offsets() {
        let mut bytes = [0u8; 16];
        patch_relative_branch(&mut bytes, 4, 0).unwrap();
        assert_eq!(i32::from_le_bytes(bytes[4..8].try_into().unwrap()), -8);
        patch_relative_branch(&mut bytes, 4, 16).unwrap();
        assert_eq!(i32::from_le_bytes(bytes[4..8].try_into().unwrap()), 8);
        assert!(patch_relative_branch(&mut bytes, 14, 0).is_err());
        assert!(patch_relative_branch(&mut bytes, 4, 17).is_err());
        assert!(patch_forward_branch(&mut bytes, 4, 0).is_err());
    }

    #[test]
    fn compact_stack_operands_use_the_smallest_valid_displacement() {
        for (slot, expected) in [
            (0, vec![0x48, 0x8b, 0x04, 0x24]),
            (1, vec![0x48, 0x8b, 0x44, 0x24, 8]),
            (15, vec![0x48, 0x8b, 0x44, 0x24, 120]),
            (16, vec![0x48, 0x8b, 0x84, 0x24, 128, 0, 0, 0]),
        ] {
            let mut code = Code::new(1, true).unwrap();
            code.load_rax(slot).unwrap();
            assert_eq!(code.data, expected);
        }
        let mut code = Code::new(1, true).unwrap();
        code.store_argument(0, 9).unwrap();
        assert_eq!(code.data, [0x4c, 0x89, 0x0c, 0x24]);
        assert!(code.store_argument(0, 16).is_err());

        let mut code = Code::new(1, false).unwrap();
        code.load_rax(0).unwrap();
        assert_eq!(code.data, [0x48, 0x8b, 0x84, 0x24, 0, 0, 0, 0]);
    }

    #[test]
    fn compact_immediates_preserve_signed_and_unsigned_boundaries() {
        for (value, prefix, len) in [
            (0, &[0xb8][..], 5),
            (i64::from(u32::MAX), &[0xb8][..], 5),
            (i64::from(u32::MAX) + 1, &[0x48, 0xb8][..], 10),
            (-1, &[0x48, 0xc7, 0xc0][..], 7),
            (i64::from(i32::MIN), &[0x48, 0xc7, 0xc0][..], 7),
            (i64::from(i32::MIN) - 1, &[0x48, 0xb8][..], 10),
            (i64::MIN, &[0x48, 0xb8][..], 10),
            (i64::MAX, &[0x48, 0xb8][..], 10),
        ] {
            let mut code = Code::new(1, true).unwrap();
            code.integer_rax(value).unwrap();
            assert_eq!(code.data.len(), len);
            assert!(code.data.starts_with(prefix));
            let decoded = match len {
                5 => i64::from(u32::from_le_bytes(code.data[1..].try_into().unwrap())),
                7 => i64::from(i32::from_le_bytes(code.data[3..].try_into().unwrap())),
                _ => i64::from_le_bytes(code.data[2..].try_into().unwrap()),
            };
            assert_eq!(decoded, value);
        }
        let mut code = Code::new(1, false).unwrap();
        code.integer_rax(1).unwrap();
        assert_eq!(code.data, [0x48, 0xb8, 1, 0, 0, 0, 0, 0, 0, 0]);
    }
}
