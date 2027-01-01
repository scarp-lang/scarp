//! Lower ordinary signed integer GCD/LCM into the existing scalar IR.
//!
//! The IR admits forward expression edges only. Euclid's algorithm is
//! expanded into a bounded chain of conditional remainder operations;
//! every visited remainder pays exactly one source-level kernel work unit.
//! No allocator, external runtime, or target-specific opcode is required.
//
//! The nonpositive representation `-abs(x)` is deliberate: it is representable
//! for every i64, including i64::MIN, unlike the positive magnitude.

use super::{
    invalid, register_type, BinaryOperator, Operation, ResolvedCall, ScalarExpressionIr, Span,
    Unary, ValueType,
};
use crate::numeric::Builtin;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum IntegerReduction {
    Gcd,
    Lcm,
}

pub(super) fn integer_reduction(call: &ResolvedCall) -> Option<IntegerReduction> {
    match call {
        ResolvedCall::Builtin(Builtin::IntegerGcd) => Some(IntegerReduction::Gcd),
        ResolvedCall::Builtin(Builtin::IntegerLcm) => Some(IntegerReduction::Lcm),
        _ => None,
    }
}

/// At most 96 Euclidean divisions suffice for magnitudes at most 2^63.
/// With ordered nonzero inputs the minimum initial magnitude required for
/// k divisions grows at least as the Fibonacci sequence (all intermediate
/// quotients >=1, the last quotient >=2). F93 = 12200160415121876738 > 2^63.
/// An initially smaller first input costs one extra swap/division. The
/// bound is deliberately rounded up and a checked fail-closed guard protects
/// the unreachable exhaustion path.
const MAX_EUCLID_DIVISIONS: usize = 96;

struct Registers {
    zero: usize,
    negative_one: usize,
    condition: usize,
    accumulator: usize,
    right: usize,
    a: usize,
    b: usize,
    temporary: usize,
}

impl Registers {
    fn allocate(ir: &mut ScalarExpressionIr, span: Span) -> Result<Self, super::Diagnostic> {
        Ok(Self {
            zero: ir.scratch_register(ValueType::Integer, span)?,
            negative_one: ir.scratch_register(ValueType::Integer, span)?,
            condition: ir.scratch_register(ValueType::Boolean, span)?,
            accumulator: ir.scratch_register(ValueType::Integer, span)?,
            right: ir.scratch_register(ValueType::Integer, span)?,
            a: ir.scratch_register(ValueType::Integer, span)?,
            b: ir.scratch_register(ValueType::Integer, span)?,
            temporary: ir.scratch_register(ValueType::Integer, span)?,
        })
    }
}

type LowerResult<T> = Result<T, super::Diagnostic>;

fn branch(
    ir: &mut ScalarExpressionIr,
    span: Span,
    condition: usize,
    when_true: bool,
) -> LowerResult<usize> {
    ir.emit(
        span,
        Operation::Branch {
            condition,
            when_true,
            target: usize::MAX,
        },
    )
}

fn compare(
    ir: &mut ScalarExpressionIr,
    span: Span,
    condition: usize,
    left: usize,
    right: usize,
    op: BinaryOperator,
) -> LowerResult<()> {
    ir.emit(
        span,
        Operation::Binary {
            dst: condition,
            left,
            right,
            op,
        },
    )?;
    Ok(())
}

/// Convert an arbitrary signed operand into its nonpositive magnitude.
/// Only a strictly positive value is negated, so this can never overflow.
fn negative_magnitude(
    ir: &mut ScalarExpressionIr,
    registers: &Registers,
    dst: usize,
    src: usize,
    span: Span,
) -> LowerResult<()> {
    compare(
        ir,
        span,
        registers.condition,
        src,
        registers.zero,
        BinaryOperator::Greater,
    )?;
    ir.emit(span, Operation::Move { dst, src })?;
    let done = branch(ir, span, registers.condition, false)?;
    ir.emit(
        span,
        Operation::Unary {
            dst,
            src,
            op: Unary::Negate,
        },
    )?;
    ir.patch_target(done, ir.steps.len(), span)
}

/// Compute a nonpositive GCD in a (scratch) register pair. The input
/// magnitudes remain untouched in accumulator and right for LCM.
fn euclid(ir: &mut ScalarExpressionIr, registers: &Registers, span: Span) -> LowerResult<()> {
    let Registers {
        zero,
        negative_one,
        condition,
        accumulator,
        right,
        a,
        b,
        temporary,
    } = *registers;
    ir.emit(
        span,
        Operation::Move {
            dst: a,
            src: accumulator,
        },
    )?;
    ir.emit(span, Operation::Move { dst: b, src: right })?;
    let mut zero_exits = Vec::with_capacity(MAX_EUCLID_DIVISIONS + 1);
    let mut unit_exits = Vec::with_capacity(MAX_EUCLID_DIVISIONS);
    for _ in 0..MAX_EUCLID_DIVISIONS {
        compare(ir, span, condition, b, zero, BinaryOperator::Equal)?;
        zero_exits.push(branch(ir, span, condition, true)?);

        // The interpreter charges one unit per evaluated remainder. If the
        // divisor magnitude is one, the remainder is mathematically zero.
        // Skip the CPU signed MIN % -1 trap while paying the same charge.
        ir.emit(span, Operation::Work)?;
        compare(ir, span, condition, b, negative_one, BinaryOperator::Equal)?;
        unit_exits.push(branch(ir, span, condition, true)?);
        ir.emit(
            span,
            Operation::Binary {
                dst: temporary,
                left: a,
                right: b,
                op: BinaryOperator::Remainder,
            },
        )?;
        ir.emit(span, Operation::Move { dst: a, src: b })?;
        ir.emit(
            span,
            Operation::Move {
                dst: b,
                src: temporary,
            },
        )?;
    }

    // Accept a zero remainder after the final allowed step. All other paths
    // are unreachable by the magnitude bound; fail closed if the invariant
    // is ever weakened instead of silently returning an incorrect GCD.
    compare(ir, span, condition, b, zero, BinaryOperator::Equal)?;
    zero_exits.push(branch(ir, span, condition, true)?);
    ir.emit(
        span,
        Operation::Binary {
            dst: temporary,
            left: zero,
            right: zero,
            op: BinaryOperator::Divide,
        },
    )?;
    let unit = ir.steps.len();
    ir.emit(span, Operation::Integer { dst: a, value: -1 })?;
    let done = ir.steps.len();
    for edge in zero_exits {
        ir.patch_target(edge, done, span)?;
    }
    for edge in unit_exits {
        ir.patch_target(edge, unit, span)?;
    }
    Ok(())
}

fn least_common_multiple(
    ir: &mut ScalarExpressionIr,
    registers: &Registers,
    span: Span,
) -> LowerResult<()> {
    let Registers {
        zero,
        condition,
        accumulator,
        right,
        a,
        temporary,
        ..
    } = *registers;
    // Execute Euclid before this check, even for binary zero operands, to
    // preserve the interpreter's historical binary remainder accounting.
    compare(
        ir,
        span,
        condition,
        accumulator,
        zero,
        BinaryOperator::Equal,
    )?;
    let zero_left = branch(ir, span, condition, true)?;
    compare(ir, span, condition, right, zero, BinaryOperator::Equal)?;
    let zero_right = branch(ir, span, condition, true)?;

    // Both operands and the GCD are strictly negative. Dividing before
    // multiplying avoids spurious overflow; a quotient beyond i64::MAX
    // necessarily implies an unrepresentable LCM when right is nonzero.
    ir.emit(
        span,
        Operation::Binary {
            dst: temporary,
            left: accumulator,
            right: a,
            op: BinaryOperator::Divide,
        },
    )?;
    ir.emit(
        span,
        Operation::Binary {
            dst: temporary,
            left: temporary,
            right,
            op: BinaryOperator::Multiply,
        },
    )?;
    // Magnitude 2^63 is still representable negatively, but must reject
    // before another LCM fold; every nonzero prefix is nondecreasing.
    ir.emit(
        span,
        Operation::Unary {
            dst: temporary,
            src: temporary,
            op: Unary::Negate,
        },
    )?;
    ir.emit(
        span,
        Operation::Unary {
            dst: accumulator,
            src: temporary,
            op: Unary::Negate,
        },
    )?;
    let nonzero = ir.emit(span, Operation::Jump { target: usize::MAX })?;
    let zero_result = ir.steps.len();
    ir.emit(
        span,
        Operation::Integer {
            dst: accumulator,
            value: 0,
        },
    )?;
    let done = ir.steps.len();
    ir.patch_target(zero_left, zero_result, span)?;
    ir.patch_target(zero_right, zero_result, span)?;
    ir.patch_target(nonzero, done, span)
}

impl ScalarExpressionIr {
    pub(super) fn lower_integer_reduction(
        &mut self,
        op: IntegerReduction,
        dst: usize,
        inputs: &[usize],
        span: Span,
    ) -> LowerResult<()> {
        if inputs.len() < 2 {
            return Err(invalid(span));
        }
        // Each Euclidean fold needs two initial copies, eight IR events
        // per conditional division, plus the four final guard/unit events.
        // Reject impossible expression sizes before constructing the chain.
        // The ordinary IR emitter still enforces the full budget including
        // operand expressions, magnitude conversion and LCM arithmetic.
        let minimum_fold_size = 2 + 8 * MAX_EUCLID_DIVISIONS + 4;
        let required = (inputs.len() - 1)
            .checked_mul(minimum_fold_size)
            .ok_or_else(|| invalid(span))?;
        if required > super::MAX_IR_STEPS.saturating_sub(self.steps.len()) {
            return Err(super::Diagnostic::new(
                crate::diagnostics::DiagnosticKind::NativeUnsupported,
                span,
                "integer reduction exceeds the bounded native expression instruction limit",
            )
            .with_help("split the reduction into smaller native expressions"));
        }
        register_type(&self.registers, dst, ValueType::Integer, span)?;
        for &src in inputs {
            register_type(&self.registers, src, ValueType::Integer, span)?;
        }
        let registers = Registers::allocate(self, span)?;
        // All arguments are already evaluated in source order. Charge the
        // ordinary call dispatch, kernel invocation, and extra operands.
        for _ in inputs {
            self.emit(span, Operation::Work)?;
        }
        self.emit(
            span,
            Operation::Integer {
                dst: registers.zero,
                value: 0,
            },
        )?;
        self.emit(
            span,
            Operation::Integer {
                dst: registers.negative_one,
                value: -1,
            },
        )?;

        // For variadic LCM, any zero makes the final answer zero regardless
        // of earlier potential overflow, and skips every Euclidean fold.
        let mut zero_result = Vec::new();
        if op == IntegerReduction::Lcm && inputs.len() > 2 {
            self.emit(span, Operation::Integer { dst, value: 0 })?;
            for &src in inputs {
                compare(
                    self,
                    span,
                    registers.condition,
                    src,
                    registers.zero,
                    BinaryOperator::Equal,
                )?;
                zero_result.push(branch(self, span, registers.condition, true)?);
            }
        }
        negative_magnitude(self, &registers, registers.accumulator, inputs[0], span)?;
        for &src in &inputs[1..] {
            negative_magnitude(self, &registers, registers.right, src, span)?;
            euclid(self, &registers, span)?;
            match op {
                IntegerReduction::Gcd => {
                    self.emit(
                        span,
                        Operation::Move {
                            dst: registers.accumulator,
                            src: registers.a,
                        },
                    )?;
                }
                IntegerReduction::Lcm => least_common_multiple(self, &registers, span)?,
            }
        }
        // In particular, integer_gcd(MIN, 0) fails here, not at an
        // intermediate magnitude. Variadic GCD may still shrink to a
        // representable answer after an intermediate magnitude of 2^63.
        self.emit(
            span,
            Operation::Unary {
                dst,
                src: registers.accumulator,
                op: Unary::Negate,
            },
        )?;
        let done = self.steps.len();
        for edge in zero_result {
            self.patch_target(edge, done, span)?;
        }
        Ok(())
    }
}
