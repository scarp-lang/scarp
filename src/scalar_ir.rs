//! Private, target-neutral scalar expression IR.
//!
//! This lowers already-resolved integer/boolean expressions, never reparses
//! source, and verifies the typed control flow before native code generation.

mod aggregates;
mod elf64;
mod integer_reductions;
mod integer_width;
mod optimize;
mod program;
mod register_set;

use crate::{
    ast::{BinaryOperator, ExpressionKind, LogicalOperator, Statement},
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    native_platform::{NativeIntrinsic, NativeProfile, NativeValueOp},
    resolver::{ResolvedCall, ResolvedExpression, ResolvedProgram},
    types::TypeRegistry,
    value::{fixed_integer::intrinsics::Intrinsic as FixedIntrinsic, ValueType},
};
use integer_reductions::integer_reduction;
use integer_width::IntegerWidth;
use register_set::RegisterSet;

// Only these builtins have the same width, signed bit-pattern semantics and
// single-operation work charge as the private fixed-width bit instructions.
fn integer_bits(call: &ResolvedCall) -> Option<FixedIntrinsic> {
    use crate::{numeric::Builtin, value::fixed_integer::intrinsics::Bits};
    let ResolvedCall::Builtin(builtin) = call else {
        return None;
    };
    Some(FixedIntrinsic::Bits(match builtin {
        Builtin::BitsCountOnes => Bits::Ones,
        Builtin::BitsLeadingZeros => Bits::LeadingZeros,
        Builtin::BitsTrailingZeros => Bits::TrailingZeros,
        Builtin::BitsReverse => Bits::Reverse,
        Builtin::BitsSwapBytes => Bits::SwapBytes,
        Builtin::BitsRotateLeft => Bits::RotateLeft,
        Builtin::BitsRotateRight => Bits::RotateRight,
        _ => return None,
    }))
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntegerUnary {
    Abs,
    Sign,
}

/// Ordinary signed integer operations that require neither platform
/// capabilities nor the fixed-width intrinsic ABI.
fn integer_unary(call: &ResolvedCall) -> Option<IntegerUnary> {
    use crate::numeric::Builtin;
    match call {
        ResolvedCall::Builtin(Builtin::IntegerAbs) => Some(IntegerUnary::Abs),
        ResolvedCall::Builtin(Builtin::IntegerSign) => Some(IntegerUnary::Sign),
        _ => None,
    }
}

use std::{borrow::Cow, collections::BTreeMap, ops::Range};

const MAX_IR_REGISTERS: usize = 1024;
const MAX_IR_STEPS: usize = 8192;

fn invalid(span: Span) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::NativeUnsupported,
        span,
        "the private scalar IR cannot verify this resolved expression",
    )
    .with_help("only bounded, well-typed integer/boolean scalar expressions are supported")
}

/// Map resolver function identities to the compact native call table.
struct CallTargets {
    indices: Vec<Option<usize>>,
    arities: Vec<usize>,
    profile: NativeProfile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unary {
    Negate,
    BitNot,
    Not,
}

/// Every instruction owns its original UTF-8 source byte span.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Instruction {
    kind: Operation,
    span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Operation {
    /// One deterministic interpreter-equivalent work charge.
    Work,
    Integer {
        dst: usize,
        value: i64,
    },
    Boolean {
        dst: usize,
        value: bool,
    },
    Load {
        dst: usize,
        slot: usize,
    },
    /// Address of an initialized, non-reused native integer local.
    AddressOf {
        dst: usize,
        slot: usize,
    },
    Move {
        dst: usize,
        src: usize,
    },
    FixedCast {
        dst: usize,
        src: usize,
    },
    FixedIntrinsic {
        dst: usize,
        overflow: Option<usize>,
        left: usize,
        right: Option<usize>,
        op: FixedIntrinsic,
    },
    Unary {
        dst: usize,
        src: usize,
        op: Unary,
    },
    Binary {
        dst: usize,
        left: usize,
        right: usize,
        op: BinaryOperator,
    },
    Index {
        dst: usize,
        index: usize,
        elements: Vec<usize>,
    },
    /// Arguments are already evaluated in source order. This list is in ABI
    /// parameter order, using the resolver's explicit-argument mapping.
    Call {
        dst: usize,
        callee: usize,
        arguments: Vec<usize>,
    },
    /// An effectful, bounded platform primitive. Results stay unknown to
    /// optimization even if every operand is a constant.
    Native {
        dst: usize,
        op: NativeValueOp,
        arguments: Vec<usize>,
    },
    /// Both paths are conservatively considered possible by the verifier.
    /// The target must be forward and may point exactly past the last step.
    Branch {
        condition: usize,
        when_true: bool,
        target: usize,
    },
    /// Skip the remaining arms of a conditional expression after selecting a value.
    Jump {
        target: usize,
    },
}

impl Operation {
    fn register_accesses(&self) -> ([Option<usize>; 2], [Option<usize>; 2], &[usize]) {
        match *self {
            Self::Work | Self::Jump { .. } => ([None, None], [None, None], &[]),
            Self::Integer { dst, .. }
            | Self::Boolean { dst, .. }
            | Self::Load { dst, .. }
            | Self::AddressOf { dst, .. } => ([Some(dst), None], [None, None], &[]),
            Self::Move { dst, src }
            | Self::FixedCast { dst, src }
            | Self::Unary { dst, src, .. } => ([Some(dst), None], [Some(src), None], &[]),
            Self::FixedIntrinsic {
                dst,
                overflow,
                left,
                right,
                ..
            } => ([Some(dst), overflow], [Some(left), right], &[]),
            Self::Binary {
                dst, left, right, ..
            } => ([Some(dst), None], [Some(left), Some(right)], &[]),
            Self::Branch { condition, .. } => ([None, None], [Some(condition), None], &[]),
            Self::Index {
                dst,
                index,
                ref elements,
            } => ([Some(dst), None], [Some(index), None], elements),
            Self::Call {
                dst, ref arguments, ..
            }
            | Self::Native {
                dst, ref arguments, ..
            } => ([Some(dst), None], [None, None], arguments),
        }
    }

    fn successors(&self, pc: usize) -> (usize, Option<usize>) {
        match *self {
            Self::Branch { target, .. } => (pc + 1, Some(target)),
            Self::Jump { target } => (target, None),
            _ => (pc + 1, None),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ScalarExpressionIr {
    registers: Vec<ValueType>,
    slots: Vec<ValueType>,
    root: usize,
    result_width: usize,
    steps: Vec<Instruction>,
}

enum Task {
    Visit(usize),
    Finish(usize),
    FinishCall(usize),
    FinishCast(usize, usize),
    Logical(usize),
    CloseLogical {
        node: usize,
        branch: usize,
    },
    NextConditionalArm {
        node: usize,
        arm: usize,
        exits: Vec<usize>,
    },
    ConditionalGuard {
        node: usize,
        arm: usize,
        exits: Vec<usize>,
    },
    FinishConditionalArm {
        node: usize,
        result: usize,
        next_arm: Option<(usize, usize)>,
        exits: Vec<usize>,
    },
}

fn register_type(
    types: &[ValueType],
    index: usize,
    expected: ValueType,
    span: Span,
) -> Result<(), Diagnostic> {
    if types.get(index) == Some(&expected) {
        Ok(())
    } else {
        Err(invalid(span))
    }
}

fn require_read(
    initialized: &RegisterSet,
    types: &[ValueType],
    index: usize,
    expected: ValueType,
    span: Span,
) -> Result<(), Diagnostic> {
    register_type(types, index, expected, span)?;
    if initialized.contains(index) {
        Ok(())
    } else {
        Err(invalid(span))
    }
}

fn meet(destination: &mut Option<RegisterSet>, incoming: RegisterSet) {
    match destination {
        Some(existing) => existing.intersect(incoming),
        None => *destination = Some(incoming),
    }
}

fn remember_branch(
    pending: &mut BTreeMap<usize, RegisterSet>,
    target: usize,
    incoming: RegisterSet,
) {
    pending
        .entry(target)
        .and_modify(|existing| existing.intersect(incoming))
        .or_insert(incoming);
}

impl ScalarExpressionIr {
    fn results(&self) -> Range<usize> {
        self.root..self.root + self.result_width
    }

    fn patch_target(
        &mut self,
        step: usize,
        destination: usize,
        span: Span,
    ) -> Result<(), Diagnostic> {
        match self
            .steps
            .get_mut(step)
            .map(|instruction| &mut instruction.kind)
        {
            Some(Operation::Branch { target, .. } | Operation::Jump { target }) => {
                *target = destination;
                Ok(())
            }
            _ => Err(invalid(span)),
        }
    }

    fn emit(&mut self, span: Span, kind: Operation) -> Result<usize, Diagnostic> {
        if self.steps.len() >= MAX_IR_STEPS || span.start > span.end {
            return Err(invalid(span));
        }
        let index = self.steps.len();
        self.steps.push(Instruction { kind, span });
        Ok(index)
    }

    /// Allocate scratch storage inside the existing verified register budget.
    fn scratch_register(&mut self, kind: ValueType, span: Span) -> Result<usize, Diagnostic> {
        if self.registers.len() >= MAX_IR_REGISTERS {
            return Err(invalid(span));
        }
        let register = self.registers.len();
        self.registers.push(kind);
        Ok(register)
    }

    /// Lower signed abs/sign using the checked scalar IR, preserving both
    /// interpreter work charges and the operand span of abs overflow.
    /// The internal comparison and control-flow events are implementation
    /// details, not extra source-level work.
    fn lower_integer_unary(
        &mut self,
        op: IntegerUnary,
        dst: usize,
        src: usize,
        call_span: Span,
        operand_span: Span,
    ) -> Result<(), Diagnostic> {
        register_type(&self.registers, src, ValueType::Integer, operand_span)?;
        register_type(&self.registers, dst, ValueType::Integer, call_span)?;
        let zero = self.scratch_register(ValueType::Integer, call_span)?;
        let condition = self.scratch_register(ValueType::Boolean, call_span)?;

        // The call invocation and the ordinary integer kernel each charge
        // one unit. Visiting the call and the operand is charged separately.
        self.emit(call_span, Operation::Work)?;
        self.emit(call_span, Operation::Work)?;
        self.emit(
            call_span,
            Operation::Integer {
                dst: zero,
                value: 0,
            },
        )?;
        self.emit(
            call_span,
            Operation::Binary {
                dst: condition,
                left: src,
                right: zero,
                op: BinaryOperator::Less,
            },
        )?;
        match op {
            IntegerUnary::Abs => {
                // Initialize the nonnegative result before branching, so the
                // result has a definite value along both paths.
                self.emit(call_span, Operation::Move { dst, src })?;
                let done = self.emit(
                    call_span,
                    Operation::Branch {
                        condition,
                        when_true: false,
                        target: usize::MAX,
                    },
                )?;
                // Checked negate rejects i64::MIN; never negate a nonnegative
                // operand, and attach the same operand span as integer_abs.
                self.emit(
                    operand_span,
                    Operation::Unary {
                        dst,
                        src,
                        op: Unary::Negate,
                    },
                )?;
                self.patch_target(done, self.steps.len(), call_span)?;
            }
            IntegerUnary::Sign => {
                self.emit(call_span, Operation::Integer { dst, value: -1 })?;
                let negative = self.emit(
                    call_span,
                    Operation::Branch {
                        condition,
                        when_true: true,
                        target: usize::MAX,
                    },
                )?;
                self.emit(
                    call_span,
                    Operation::Binary {
                        dst: condition,
                        left: src,
                        right: zero,
                        op: BinaryOperator::Greater,
                    },
                )?;
                self.emit(call_span, Operation::Integer { dst, value: 0 })?;
                let is_zero = self.emit(
                    call_span,
                    Operation::Branch {
                        condition,
                        when_true: false,
                        target: usize::MAX,
                    },
                )?;
                self.emit(call_span, Operation::Integer { dst, value: 1 })?;
                let done = self.steps.len();
                self.patch_target(negative, done, call_span)?;
                self.patch_target(is_zero, done, call_span)?;
            }
        }
        Ok(())
    }

    fn lower(
        expression: &ResolvedExpression,
        slots: &[ValueType],
        call_targets: Option<&CallTargets>,
        frame: Option<(&[Range<usize>], &TypeRegistry)>,
    ) -> Result<Self, Diagnostic> {
        let nodes = expression.syntax.nodes();
        if nodes.is_empty()
            || nodes.len() > MAX_IR_REGISTERS
            || expression.syntax.root() >= nodes.len()
            || expression.types.len() != nodes.len()
            || expression.slots.len() != nodes.len()
            || expression.calls.len() != nodes.len()
        {
            return Err(invalid(Span::default()));
        }
        let registry = frame.map(|(_, registry)| registry);
        let mut layouts = registry.map(aggregates::AggregateLayouts::new);
        let mut registers = vec![ValueType::Integer; nodes.len()];
        let mut ranges = Vec::with_capacity(nodes.len());
        for (index, node) in nodes.iter().enumerate() {
            let kind = expression.types[index];
            if let Some(scalar) = aggregates::scalar(kind)
                .filter(|scalar| frame.is_some() || IntegerWidth::fixed(*scalar).is_none())
            {
                registers[index] = scalar;
                ranges.push(index..index + 1);
            } else {
                let lanes = layouts
                    .as_mut()
                    .ok_or_else(|| invalid(node.span))?
                    .lanes(kind, node.span)?;
                let start = registers.len();
                if start + lanes.len() > MAX_IR_REGISTERS {
                    return Err(invalid(node.span));
                }
                registers.extend_from_slice(lanes);
                ranges.push(start..registers.len());
            }
        }
        let root = expression.syntax.root();
        let mut ir = Self {
            registers,
            slots: slots.to_vec(),
            root: ranges[root].start,
            result_width: ranges[root].len(),
            steps: Vec::new(),
        };
        let mut tasks = vec![Task::Visit(root)];
        while let Some(task) = tasks.pop() {
            match task {
                Task::Visit(index) => {
                    let node = nodes.get(index).ok_or_else(|| invalid(Span::default()))?;
                    ir.emit(node.span, Operation::Work)?;
                    match &node.kind {
                        ExpressionKind::Integer(value) => {
                            ir.emit(
                                node.span,
                                Operation::Integer {
                                    dst: index,
                                    value: *value,
                                },
                            )?;
                        }
                        ExpressionKind::Boolean(value) => {
                            ir.emit(
                                node.span,
                                Operation::Boolean {
                                    dst: index,
                                    value: *value,
                                },
                            )?;
                        }
                        ExpressionKind::Name(_) => {
                            let slot = expression.slots[index].ok_or_else(|| invalid(node.span))?;
                            let source = match frame {
                                Some((ranges, _)) => ranges
                                    .get(slot)
                                    .cloned()
                                    .ok_or_else(|| invalid(node.span))?,
                                None => slot..slot + 1,
                            };
                            let dest = ranges[index].clone();
                            if source.len() != dest.len() {
                                return Err(invalid(node.span));
                            }
                            for (dst, slot) in dest.zip(source) {
                                ir.emit(node.span, Operation::Load { dst, slot })?;
                            }
                        }
                        ExpressionKind::Group { expression: child }
                        | ExpressionKind::Negate { operand: child, .. }
                        | ExpressionKind::BitNot { operand: child, .. }
                        | ExpressionKind::Not { operand: child, .. } => {
                            tasks.push(Task::Finish(index));
                            tasks.push(Task::Visit(*child));
                        }
                        ExpressionKind::Binary { left, right, .. } => {
                            if aggregates::scalar(expression.types[*left]).is_none()
                                || aggregates::scalar(expression.types[*right]).is_none()
                            {
                                return Err(invalid(node.span));
                            }
                            tasks.push(Task::Finish(index));
                            tasks.push(Task::Visit(*right));
                            tasks.push(Task::Visit(*left));
                        }
                        ExpressionKind::Logical { left, .. } => {
                            tasks.push(Task::Logical(index));
                            tasks.push(Task::Visit(*left));
                        }
                        ExpressionKind::Conditional { .. } => {
                            tasks.push(Task::NextConditionalArm {
                                node: index,
                                arm: 0,
                                exits: Vec::new(),
                            });
                        }
                        ExpressionKind::Tuple { elements }
                        | ExpressionKind::Array { elements, .. }
                            if registry.is_some() =>
                        {
                            tasks.push(Task::Finish(index));
                            tasks.extend(elements.iter().rev().copied().map(Task::Visit));
                        }
                        ExpressionKind::Record { fields, .. } if registry.is_some() => {
                            tasks.push(Task::Finish(index));
                            tasks.extend(
                                fields
                                    .iter()
                                    .rev()
                                    .map(|field| Task::Visit(field.expression)),
                            );
                        }
                        ExpressionKind::Field { receiver, .. } if registry.is_some() => {
                            tasks.push(Task::Finish(index));
                            tasks.push(Task::Visit(*receiver));
                        }
                        ExpressionKind::Index {
                            vector,
                            index: subscript,
                            ..
                        } if registry.is_some() => {
                            tasks.push(Task::Finish(index));
                            tasks.push(Task::Visit(*subscript));
                            tasks.push(Task::Visit(*vector));
                        }
                        ExpressionKind::UserCall { arguments, .. }
                            if matches!(
                                expression.calls[index],
                                Some(ResolvedCall::Native(NativeIntrinsic::Value(
                                    NativeValueOp::AddressOf
                                )))
                            ) =>
                        {
                            let [argument] = arguments.as_slice() else {
                                return Err(invalid(node.span));
                            };
                            if !call_targets
                                .is_some_and(|targets| targets.profile.native_addresses())
                            {
                                return Err(invalid(node.span));
                            }
                            let operand = argument.expression;
                            if !matches!(&nodes[operand].kind, ExpressionKind::Name(_)) {
                                return Err(invalid(node.span));
                            }
                            let logical =
                                expression.slots[operand].ok_or_else(|| invalid(node.span))?;
                            let (locals, _) = frame.ok_or_else(|| invalid(node.span))?;
                            let local = locals.get(logical).ok_or_else(|| invalid(node.span))?;
                            if local.len() != 1
                                || slots.get(local.start) != Some(&ValueType::Integer)
                            {
                                return Err(invalid(node.span));
                            }
                            // Preserve the ordinary call and operand work charges,
                            // but never load or copy the operand's value.
                            ir.emit(nodes[operand].span, Operation::Work)?;
                            ir.emit(node.span, Operation::Work)?;
                            ir.emit(
                                node.span,
                                Operation::AddressOf {
                                    dst: index,
                                    slot: local.start,
                                },
                            )?;
                        }
                        ExpressionKind::UserCall { arguments, .. }
                            if frame.is_some()
                                && matches!(
                                    expression.calls[index],
                                    Some(ResolvedCall::FixedCast(_))
                                ) =>
                        {
                            let [argument] = arguments.as_slice() else {
                                return Err(invalid(node.span));
                            };
                            tasks.push(Task::FinishCast(index, argument.expression));
                            tasks.push(Task::Visit(argument.expression));
                        }
                        ExpressionKind::UserCall { arguments, .. }
                            if call_targets.is_some()
                                || (frame.is_some()
                                    && (matches!(
                                        expression.calls[index],
                                        Some(ResolvedCall::FixedIntrinsic(_))
                                    ) || expression.calls[index]
                                        .as_ref()
                                        .and_then(integer_bits)
                                        .is_some()
                                        || expression.calls[index]
                                            .as_ref()
                                            .and_then(integer_unary)
                                            .is_some()
                                        || expression.calls[index]
                                            .as_ref()
                                            .and_then(integer_reduction)
                                            .is_some())) =>
                        {
                            tasks.push(Task::FinishCall(index));
                            for argument in arguments.iter().rev() {
                                tasks.push(Task::Visit(argument.expression));
                            }
                        }
                        _ => return Err(invalid(node.span)),
                    }
                }
                Task::FinishCast(dst, src) => {
                    let span = nodes[dst].span;
                    ir.emit(span, Operation::Work)?;
                    ir.emit(span, Operation::FixedCast { dst, src })?;
                }
                Task::FinishCall(index) => {
                    let node = &nodes[index];
                    let ExpressionKind::UserCall { arguments, .. } = &node.kind else {
                        return Err(invalid(node.span));
                    };
                    if let Some(op) = frame
                        .and_then(|_| expression.calls[index].as_ref())
                        .and_then(integer_unary)
                    {
                        let [argument] = arguments.as_slice() else {
                            return Err(invalid(node.span));
                        };
                        let operand = ranges[argument.expression].clone();
                        let destination = ranges[index].clone();
                        if operand.len() != 1 || destination.len() != 1 {
                            return Err(invalid(node.span));
                        }
                        ir.lower_integer_unary(
                            op,
                            destination.start,
                            operand.start,
                            node.span,
                            nodes[argument.expression].span,
                        )?;
                        continue;
                    }
                    if let Some(op) = frame
                        .and_then(|_| expression.calls[index].as_ref())
                        .and_then(integer_reduction)
                    {
                        let mut inputs = Vec::with_capacity(arguments.len());
                        for argument in arguments {
                            let range = ranges[argument.expression].clone();
                            if range.len() != 1 {
                                return Err(invalid(node.span));
                            }
                            inputs.push(range.start);
                        }
                        let destination = ranges[index].clone();
                        if destination.len() != 1 {
                            return Err(invalid(node.span));
                        }
                        ir.lower_integer_reduction(op, destination.start, &inputs, node.span)?;
                        continue;
                    }
                    let fixed = match expression.calls[index] {
                        Some(ResolvedCall::FixedIntrinsic(op)) => Some(op),
                        _ => None,
                    };
                    let integer = frame
                        .and_then(|_| expression.calls[index].as_ref())
                        .and_then(integer_bits);
                    if let Some(op) = fixed.or(integer) {
                        let destinations = ranges[index].clone();
                        if arguments.len() != op.arity()
                            || destinations.len() != 1 + usize::from(op.reports_overflow())
                        {
                            return Err(invalid(node.span));
                        }
                        ir.emit(node.span, Operation::Work)?;
                        if integer.is_some() {
                            // The interpreter charges one additional step
                            // inside the ordinary integer bit kernel.
                            ir.emit(node.span, Operation::Work)?;
                        }
                        // Match the interpreter's work charge for both
                        // tuple elements even though native lanes are inline.
                        if op.reports_overflow() {
                            ir.emit(node.span, Operation::Work)?;
                            ir.emit(node.span, Operation::Work)?;
                        }
                        // Ordinary integer rotations diagnose the count
                        // expression, while fixed-width calls retain their
                        // existing call-span contract.
                        let operation_span = if integer.is_some() && op.takes_count() {
                            nodes[arguments[1].expression].span
                        } else {
                            node.span
                        };
                        ir.emit(
                            operation_span,
                            Operation::FixedIntrinsic {
                                dst: destinations.start,
                                overflow: op.reports_overflow().then_some(destinations.start + 1),
                                left: arguments[0].expression,
                                right: arguments.get(1).map(|arg| arg.expression),
                                op,
                            },
                        )?;
                        continue;
                    }
                    let targets = call_targets.ok_or_else(|| invalid(node.span))?;
                    if let Some(ResolvedCall::Native(intrinsic @ NativeIntrinsic::Value(op))) =
                        expression.calls[index]
                    {
                        if !intrinsic.available(targets.profile) || arguments.len() != op.arity() {
                            return Err(invalid(node.span));
                        }
                        ir.emit(node.span, Operation::Work)?;
                        ir.emit(
                            node.span,
                            Operation::Native {
                                dst: index,
                                op,
                                arguments: arguments.iter().map(|arg| arg.expression).collect(),
                            },
                        )?;
                        continue;
                    }
                    let Some(ResolvedCall::User {
                        function,
                        parameters,
                    }) = &expression.calls[index]
                    else {
                        return Err(invalid(node.span));
                    };
                    let callee = targets
                        .indices
                        .get(*function)
                        .copied()
                        .flatten()
                        .ok_or_else(|| invalid(node.span))?;
                    let arity = targets.arities[callee];
                    if arguments.len() != arity || parameters.len() != arity {
                        return Err(invalid(node.span));
                    }
                    let mut ordered = vec![None; arity];
                    for (argument, &parameter) in arguments.iter().zip(parameters) {
                        let destination = ordered
                            .get_mut(parameter)
                            .ok_or_else(|| invalid(node.span))?;
                        if destination.replace(argument.expression).is_some() {
                            return Err(invalid(node.span));
                        }
                    }
                    let arguments = ordered
                        .into_iter()
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| invalid(node.span))?;
                    ir.emit(node.span, Operation::Work)?;
                    ir.emit(
                        node.span,
                        Operation::Call {
                            dst: index,
                            callee,
                            arguments,
                        },
                    )?;
                }
                Task::Finish(index) => {
                    let node = &nodes[index];
                    match &node.kind {
                        ExpressionKind::Group { expression: child } => {
                            ir.copy_lanes(
                                ranges[index].clone(),
                                ranges[*child].clone(),
                                node.span,
                            )?;
                        }
                        ExpressionKind::Negate {
                            operand,
                            operator_span,
                        } => {
                            ir.emit(*operator_span, Operation::Work)?;
                            ir.emit(
                                *operator_span,
                                Operation::Unary {
                                    dst: index,
                                    src: *operand,
                                    op: Unary::Negate,
                                },
                            )?;
                        }
                        ExpressionKind::BitNot {
                            operand,
                            operator_span,
                        } => {
                            ir.emit(*operator_span, Operation::Work)?;
                            ir.emit(
                                *operator_span,
                                Operation::Unary {
                                    dst: index,
                                    src: *operand,
                                    op: Unary::BitNot,
                                },
                            )?;
                        }
                        ExpressionKind::Not {
                            operand,
                            operator_span,
                        } => {
                            ir.emit(*operator_span, Operation::Work)?;
                            ir.emit(
                                *operator_span,
                                Operation::Unary {
                                    dst: index,
                                    src: *operand,
                                    op: Unary::Not,
                                },
                            )?;
                        }
                        ExpressionKind::Binary {
                            left,
                            right,
                            operator,
                            operator_span,
                        } => {
                            ir.emit(*operator_span, Operation::Work)?;
                            ir.emit(
                                *operator_span,
                                Operation::Binary {
                                    dst: index,
                                    left: *left,
                                    right: *right,
                                    op: *operator,
                                },
                            )?;
                        }
                        _ => ir.finish_aggregate(
                            expression,
                            &ranges,
                            index,
                            layouts.as_ref().ok_or_else(|| invalid(node.span))?,
                        )?,
                    }
                }
                Task::Logical(index) => {
                    let node = &nodes[index];
                    let ExpressionKind::Logical {
                        left,
                        right,
                        operator,
                        operator_span,
                    } = &node.kind
                    else {
                        return Err(invalid(node.span));
                    };
                    // Charge the first logical operator evaluation after its left
                    // operand, then initialize the result for the skipped path.
                    ir.emit(*operator_span, Operation::Work)?;
                    ir.emit(
                        *operator_span,
                        Operation::Move {
                            dst: index,
                            src: *left,
                        },
                    )?;
                    let branch = ir.emit(
                        *operator_span,
                        Operation::Branch {
                            condition: *left,
                            when_true: *operator == LogicalOperator::Or,
                            target: usize::MAX,
                        },
                    )?;
                    tasks.push(Task::CloseLogical {
                        node: index,
                        branch,
                    });
                    tasks.push(Task::Visit(*right));
                }
                Task::CloseLogical {
                    node: index,
                    branch,
                } => {
                    let node = &nodes[index];
                    let ExpressionKind::Logical {
                        right,
                        operator_span,
                        ..
                    } = &node.kind
                    else {
                        return Err(invalid(node.span));
                    };
                    // This charge is reachable only if the right side executed.
                    ir.emit(*operator_span, Operation::Work)?;
                    ir.emit(
                        *operator_span,
                        Operation::Move {
                            dst: index,
                            src: *right,
                        },
                    )?;
                    ir.patch_target(branch, ir.steps.len(), node.span)?;
                }
                Task::NextConditionalArm { node, arm, exits } => {
                    let ExpressionKind::Conditional {
                        branches,
                        otherwise,
                    } = &nodes[node].kind
                    else {
                        return Err(invalid(nodes[node].span));
                    };
                    if let Some(branch) = branches.get(arm) {
                        tasks.push(Task::ConditionalGuard { node, arm, exits });
                        tasks.push(Task::Visit(branch.condition));
                    } else {
                        tasks.push(Task::FinishConditionalArm {
                            node,
                            result: *otherwise,
                            next_arm: None,
                            exits,
                        });
                        tasks.push(Task::Visit(*otherwise));
                    }
                }
                Task::ConditionalGuard { node, arm, exits } => {
                    let ExpressionKind::Conditional { branches, .. } = &nodes[node].kind else {
                        return Err(invalid(nodes[node].span));
                    };
                    let branch = &branches[arm];
                    let span = nodes[branch.condition].span;
                    // The interpreter charges once for deciding a reached guard.
                    ir.emit(span, Operation::Work)?;
                    let skip = ir.emit(
                        span,
                        Operation::Branch {
                            condition: branch.condition,
                            when_true: false,
                            target: usize::MAX,
                        },
                    )?;
                    tasks.push(Task::FinishConditionalArm {
                        node,
                        result: branch.result,
                        next_arm: Some((arm + 1, skip)),
                        exits,
                    });
                    tasks.push(Task::Visit(branch.result));
                }
                Task::FinishConditionalArm {
                    node,
                    result,
                    next_arm,
                    mut exits,
                } => {
                    let span = nodes[node].span;
                    // The selected result defines the root on this path. Moving
                    // it and skipping other arms add no source work events.
                    ir.copy_lanes(ranges[node].clone(), ranges[result].clone(), span)?;
                    if let Some((arm, skip)) = next_arm {
                        exits.push(ir.emit(span, Operation::Jump { target: usize::MAX })?);
                        ir.patch_target(skip, ir.steps.len(), span)?;
                        tasks.push(Task::NextConditionalArm { node, arm, exits });
                    } else {
                        for exit in exits {
                            ir.patch_target(exit, ir.steps.len(), span)?;
                        }
                    }
                }
            }
        }
        ir.verify_with_calls(call_targets.map(|targets| targets.arities.as_slice()))?;
        Ok(ir)
    }

    /// Verify forward-only CFG edges, definite assignment at every join,
    /// scalar types and bounded memory before any backend consumes this IR.
    fn verify(&self) -> Result<(), Diagnostic> {
        self.verify_with_calls(None)
    }

    fn verify_with_calls(&self, call_arities: Option<&[usize]>) -> Result<(), Diagnostic> {
        if self.registers.is_empty()
            || self.registers.len() > MAX_IR_REGISTERS
            || self.steps.len() > MAX_IR_STEPS
            || self.result_width == 0
            || self.result_width > aggregates::MAX_AGGREGATE_LANES
            || self.root > self.registers.len().saturating_sub(self.result_width)
            || self.result_width > self.registers.len()
            || self.slots.len() > 256
            || self
                .registers
                .iter()
                .chain(self.slots.iter())
                .any(|&kind| !integer_width::scalar(kind))
        {
            return Err(invalid(Span::default()));
        }
        // Carry ordinary fallthrough on the stack; save only outstanding
        // non-fallthrough branch targets. Straight-line verification needs
        // neither a step-sized table nor heap-allocated register snapshots.
        let mut fallthrough = Some(RegisterSet::EMPTY);
        let mut pending = BTreeMap::new();
        for (pc, instruction) in self.steps.iter().enumerate() {
            if instruction.span.start > instruction.span.end {
                return Err(invalid(instruction.span));
            }
            if let Some(incoming) = pending.remove(&pc) {
                meet(&mut fallthrough, incoming);
            }
            let mut initialized = fallthrough
                .take()
                .ok_or_else(|| invalid(instruction.span))?;
            let types = &self.registers;
            let span = instruction.span;
            match &instruction.kind {
                Operation::Work | Operation::Jump { .. } => {}
                Operation::Integer { dst, .. } => {
                    register_type(types, *dst, ValueType::Integer, span)?;
                    initialized.insert(*dst);
                }
                Operation::Boolean { dst, .. } => {
                    register_type(types, *dst, ValueType::Boolean, span)?;
                    initialized.insert(*dst);
                }
                Operation::Load { dst, slot } => {
                    let kind = *self.slots.get(*slot).ok_or_else(|| invalid(span))?;
                    register_type(types, *dst, kind, span)?;
                    initialized.insert(*dst);
                }
                Operation::AddressOf { dst, slot } => {
                    if self.slots.get(*slot) != Some(&ValueType::Integer) {
                        return Err(invalid(span));
                    }
                    register_type(types, *dst, ValueType::Usize, span)?;
                    initialized.insert(*dst);
                }
                Operation::Move { dst, src } => {
                    let kind = *types.get(*dst).ok_or_else(|| invalid(span))?;
                    require_read(&initialized, types, *src, kind, span)?;
                    initialized.insert(*dst);
                }
                Operation::FixedCast { dst, src } => {
                    let from = *types.get(*src).ok_or_else(|| invalid(span))?;
                    let to = *types.get(*dst).ok_or_else(|| invalid(span))?;
                    if IntegerWidth::of(from).is_none() || IntegerWidth::of(to).is_none() {
                        return Err(invalid(span));
                    }
                    require_read(&initialized, types, *src, from, span)?;
                    initialized.insert(*dst);
                }
                Operation::FixedIntrinsic {
                    dst,
                    overflow,
                    left,
                    right,
                    op,
                } => {
                    let kind = *types.get(*left).ok_or_else(|| invalid(span))?;
                    let supported = IntegerWidth::fixed(kind).is_some()
                        || (kind == ValueType::Integer && op.is_bit_operation());
                    if !supported
                        || op.arity() != 1 + usize::from(right.is_some())
                        || op.reports_overflow() != overflow.is_some()
                    {
                        return Err(invalid(span));
                    }
                    require_read(&initialized, types, *left, kind, span)?;
                    if let Some(right) = *right {
                        let expected = if op.takes_count() {
                            ValueType::Integer
                        } else {
                            kind
                        };
                        require_read(&initialized, types, right, expected, span)?;
                    }
                    let result = if op.returns_count() {
                        ValueType::Integer
                    } else {
                        kind
                    };
                    register_type(types, *dst, result, span)?;
                    initialized.insert(*dst);
                    if let Some(overflow) = *overflow {
                        register_type(types, overflow, ValueType::Boolean, span)?;
                        initialized.insert(overflow);
                    }
                }
                Operation::Unary { dst, src, op } => {
                    let kind = *types.get(*src).ok_or_else(|| invalid(span))?;
                    if (*op == Unary::Not && kind != ValueType::Boolean)
                        || (*op != Unary::Not && IntegerWidth::of(kind).is_none())
                    {
                        return Err(invalid(span));
                    }
                    register_type(types, *dst, kind, span)?;
                    require_read(&initialized, types, *src, kind, span)?;
                    initialized.insert(*dst);
                }
                Operation::Binary {
                    dst,
                    left,
                    right,
                    op,
                } => {
                    let kind = *types.get(*left).ok_or_else(|| invalid(span))?;
                    if !matches!(op, BinaryOperator::Equal | BinaryOperator::NotEqual)
                        && IntegerWidth::of(kind).is_none()
                    {
                        return Err(invalid(span));
                    }
                    require_read(&initialized, types, *left, kind, span)?;
                    let right_kind = if crate::value::fixed_integer::is_shift(*op) {
                        ValueType::Integer
                    } else {
                        kind
                    };
                    require_read(&initialized, types, *right, right_kind, span)?;
                    let result_kind = if op.is_comparison() {
                        ValueType::Boolean
                    } else {
                        kind
                    };
                    register_type(types, *dst, result_kind, span)?;
                    initialized.insert(*dst);
                }
                Operation::Branch { condition, .. } => {
                    require_read(&initialized, types, *condition, ValueType::Boolean, span)?;
                }
                Operation::Index {
                    dst,
                    index,
                    elements,
                } => {
                    let kind = *types.get(*dst).ok_or_else(|| invalid(span))?;
                    if !(1..=aggregates::MAX_AGGREGATE_LANES).contains(&elements.len()) {
                        return Err(invalid(span));
                    }
                    require_read(&initialized, types, *index, ValueType::Integer, span)?;
                    for &element in elements {
                        require_read(&initialized, types, element, kind, span)?;
                    }
                    initialized.insert(*dst);
                }
                Operation::Call {
                    dst,
                    callee,
                    arguments,
                } => {
                    if call_arities.and_then(|counts| counts.get(*callee)) != Some(&arguments.len())
                    {
                        return Err(invalid(span));
                    }
                    for &argument in arguments {
                        require_read(&initialized, types, argument, ValueType::Integer, span)?;
                    }
                    register_type(types, *dst, ValueType::Integer, span)?;
                    initialized.insert(*dst);
                }
                Operation::Native { dst, op, arguments } => {
                    if *op == NativeValueOp::AddressOf || arguments.len() != op.arity() {
                        return Err(invalid(span));
                    }
                    for (index, &argument) in arguments.iter().enumerate() {
                        require_read(
                            &initialized,
                            types,
                            argument,
                            op.parameter_type(index),
                            span,
                        )?;
                    }
                    register_type(types, *dst, op.result_type(), span)?;
                    initialized.insert(*dst);
                }
            }
            let (next, alternative) = instruction.kind.successors(pc);
            let valid_target = |target| target > pc && target <= self.steps.len();
            if !valid_target(next) || alternative.is_some_and(|target| !valid_target(target)) {
                return Err(invalid(span));
            }
            if let Some(target) = alternative.filter(|&target| target != next) {
                remember_branch(&mut pending, target, initialized);
            }
            if next == pc + 1 {
                fallthrough = Some(initialized);
            } else {
                remember_branch(&mut pending, next, initialized);
            }
        }
        if let Some(incoming) = pending.remove(&self.steps.len()) {
            meet(&mut fallthrough, incoming);
        }
        if !fallthrough.is_some_and(|known| self.results().all(|reg| known.contains(reg))) {
            return Err(invalid(Span::default()));
        }
        Ok(())
    }
}

/// Compile a strictly restricted linear sequence of integer initializers to a self-contained
/// x86-64 ELF64 relocatable kernel. The ABI is experimental and is not the
/// observable Scarp stdout/program-execution contract.
pub(crate) fn emit_integer_kernel(source: &str) -> Result<Vec<u8>, Diagnostic> {
    let ir = lower_integer_kernel(source)?;
    elf64::emit(&ir)
}

pub(crate) fn emit_checked_integer_kernel(
    source: &str,
) -> Result<crate::native_object::CheckedElf64Kernel, Diagnostic> {
    let ir = lower_integer_kernel(source)?;
    elf64::emit_checked(&ir)
}

pub(crate) fn emit_checked_integer_function(
    source: &str,
) -> Result<crate::native_object::CheckedElf64Kernel, Diagnostic> {
    emit_integer_function_with_layout(source, None).map(|(kernel, _)| kernel)
}

pub(crate) fn emit_bounded_integer_function(
    source: &str,
    max_work: u32,
) -> Result<crate::native_object::CheckedElf64Kernel, Diagnostic> {
    emit_integer_function_with_layout(source, Some(max_work)).map(|(kernel, _)| kernel)
}

pub(crate) fn emit_integer_function_with_layout(
    source: &str,
    budget: Option<u32>,
) -> Result<
    (
        crate::native_object::CheckedElf64Kernel,
        crate::native_object::FreestandingCallLayout,
    ),
    Diagnostic,
> {
    let resolved = crate::compile(source)?;
    let ir = if budget.is_some() {
        program::ScalarProgramIr::lower_bounded_integer_function(
            &resolved,
            elf64::MAX_INTEGER_ARGUMENTS,
        )?
    } else {
        program::ScalarProgramIr::lower_integer_function(&resolved, elf64::MAX_INTEGER_ARGUMENTS)?
    };
    elf64::emit_function_with_layout(&ir, budget)
}

pub(crate) fn emit_bounded_integer_entry(
    source: &str,
    entry: &str,
    max_work: u32,
    max_stack_bytes: u32,
    recursion_frames: Option<usize>,
) -> Result<crate::native_object::FreestandingEntry, Diagnostic> {
    let ir = lower_entry(source, entry, recursion_frames)?;
    elf64::emit_bounded_entry(&ir, max_work, max_stack_bytes)
}

pub(crate) fn emit_flat_entry(
    source: &str,
    entry: &str,
    max_work: u32,
    max_stack_bytes: u32,
) -> Result<crate::native_object::FlatEntry, Diagnostic> {
    let ir = lower_entry(source, entry, None)?;
    elf64::emit_flat_entry(&ir, max_work, max_stack_bytes)
}

fn lower_entry(
    source: &str,
    entry: &str,
    recursion_frames: Option<usize>,
) -> Result<program::ScalarCallGraph, Diagnostic> {
    let resolved = crate::compile(source)?;
    program::ScalarCallGraph::lower(
        &resolved,
        entry,
        elf64::MAX_INTEGER_ARGUMENTS,
        recursion_frames,
    )
}

pub(crate) fn emit_linux_executable(
    source: &str,
    max_work: u32,
    max_stack_bytes: u32,
) -> Result<crate::native_object::LinuxExecutable, Diagnostic> {
    let ir = lower_platform(source, "main", NativeProfile::Linux)?;
    elf64::emit_linux_executable(&ir, max_work, max_stack_bytes)
}

pub(crate) fn emit_windows_executable(
    source: &str,
    max_work: u32,
    max_stack_bytes: u32,
) -> Result<crate::native_object::WindowsExecutable, Diagnostic> {
    let ir = lower_platform(source, "main", NativeProfile::Windows)?;
    elf64::emit_windows_executable(&ir, max_work, max_stack_bytes)
}

pub(crate) fn emit_uefi_application(
    source: &str,
    entry: &str,
    max_work: u32,
    max_stack_bytes: u32,
) -> Result<crate::native_object::UefiApplication, Diagnostic> {
    let ir = lower_platform(source, entry, NativeProfile::Firmware)?;
    elf64::emit_uefi_application(&ir, max_work, max_stack_bytes)
}

fn lower_platform(
    source: &str,
    entry: &str,
    profile: NativeProfile,
) -> Result<program::ScalarCallGraph, Diagnostic> {
    let resolved = crate::resolver::resolve_native(crate::parse(source)?, profile)?;
    program::ScalarCallGraph::lower_platform(
        &resolved,
        entry,
        elf64::MAX_INTEGER_ARGUMENTS,
        profile,
    )
}

pub(crate) fn emit_uefi_kernel(
    loader: &str,
    loader_entry: &str,
    kernel: &str,
    kernel_entry: &str,
    max_work: u32,
    max_stack_bytes: u32,
) -> Result<crate::native_object::UefiKernel, crate::native_object::UefiKernelError> {
    use crate::native_object::UefiKernelError;
    let loader = lower_platform(loader, loader_entry, NativeProfile::Firmware)
        .map_err(UefiKernelError::Loader)?;
    let kernel = lower_platform(kernel, kernel_entry, NativeProfile::Kernel)
        .map_err(UefiKernelError::Kernel)?;
    elf64::emit_uefi_kernel(&loader, &kernel, max_work, max_stack_bytes)
}

fn lower_integer_kernel(source: &str) -> Result<program::ScalarProgramIr, Diagnostic> {
    let syntax = crate::parse(source)?;
    // The resolved plan uses the same Store for declarations and plain
    // assignments. Check the source shape before resolving erases it.
    let unsupported = syntax
        .statements
        .iter()
        .find(|statement| !matches!(statement, Statement::Declaration { mutable: false, .. }))
        .map(Statement::span);
    let program = crate::resolver::resolve(syntax)?;
    crate::native_preflight::inspect(&program)?;
    if let Some(span) = unsupported {
        return Err(invalid(span).with_help("use only immutable integer bind declarations"));
    }
    let ir = program::ScalarProgramIr::lower(&program)?;
    ir.integer_kernel()?;
    Ok(ir)
}

/// Verify a private whole-program scalar IR, including all lowered expression
/// CFGs and the resolved operation/jump/retirement plan. The public C11 API is
/// unchanged; object emission and a native compile CLI are out of scope.
pub(crate) fn verify_program(program: &ResolvedProgram) -> Result<(), Diagnostic> {
    program::ScalarProgramIr::lower(program).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        compile,
        resolver::{ResolvedArgument, ResolvedStatement},
    };

    fn lower(source: &str) -> ScalarExpressionIr {
        let program = compile(source).unwrap();
        let expression = program
            .statements
            .iter()
            .find_map(|statement| match &statement.kind {
                ResolvedStatement::Output { arguments, .. } => {
                    arguments.iter().find_map(|arg| match arg {
                        ResolvedArgument::Expression(value) => Some(value),
                        _ => None,
                    })
                }
                _ => None,
            })
            .expect("source must contain a scalar output expression");
        ScalarExpressionIr::lower(
            expression,
            &program
                .binding_types()
                .iter()
                .map(|kind| kind.as_primitive().expect("scalar test type"))
                .collect::<Vec<_>>(),
            None,
            None,
        )
        .unwrap()
    }

    #[test]
    fn deterministic_typed_expression_ir_with_unicode_spans() {
        let source = "print(\"नमस्ते\"); print(1 + (2 * 3));";
        let a = lower(source);
        let b = lower(source);
        assert_eq!(a, b);
        assert!(a.steps.iter().any(|instruction| matches!(
            instruction.kind,
            Operation::Binary {
                op: BinaryOperator::Multiply,
                ..
            }
        )));
        assert!(a.steps[0].span.start > "print(\"नमस्ते\"); ".len() - 1);
        a.verify().unwrap();
    }

    #[test]
    fn short_circuit_branches_skip_the_right_hand_work() {
        for source in [
            "print(false and (1 / 0 == 1));",
            "print(true or (1 / 0 == 1));",
            "print(true and (false or false));",
            "print(not false and (2 << 3 == 16));",
        ] {
            let ir = lower(source);
            assert!(
                ir.steps
                    .iter()
                    .any(|step| matches!(step.kind, Operation::Branch { .. })),
                "{source}"
            );
            ir.verify().unwrap();
        }
    }

    #[test]
    fn standalone_verifier_rejects_mutated_targets_and_registers() {
        let mut ir = lower("print(false and (1 + 2 == 3));");
        let branch = ir
            .steps
            .iter_mut()
            .find_map(|instruction| match &mut instruction.kind {
                Operation::Branch { target, .. } => Some(target),
                _ => None,
            })
            .unwrap();
        *branch = 0;
        assert_eq!(
            ir.verify().unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );

        let mut ir = lower("print(1 + 2);");
        let root = ir.root;
        for instruction in &mut ir.steps {
            if let Operation::Binary { left, .. } = &mut instruction.kind {
                *left = root;
            }
        }
        assert_eq!(
            ir.verify().unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );

        let mut ir = lower("print(1 + 2);");
        ir.registers[ir.root] = ValueType::Boolean;
        assert_eq!(
            ir.verify().unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }

    #[test]
    fn branch_join_requires_assignment_on_both_paths() {
        let span = Span::new(2, 3);
        let instruction = |kind| Instruction { kind, span };
        let mut ir = ScalarExpressionIr {
            registers: vec![ValueType::Boolean, ValueType::Integer],
            slots: Vec::new(),
            root: 1,
            result_width: 1,
            steps: vec![
                instruction(Operation::Boolean {
                    dst: 0,
                    value: true,
                }),
                instruction(Operation::Branch {
                    condition: 0,
                    when_true: true,
                    target: 3,
                }),
                instruction(Operation::Integer { dst: 1, value: 7 }),
                instruction(Operation::Move { dst: 1, src: 1 }),
            ],
        };
        let error = ir.verify().unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::NativeUnsupported);
        assert_eq!(error.span, span);

        // With the branch and fallthrough pointing at the same instruction,
        // both paths initialize the integer before the join.
        let Operation::Branch { target, .. } = &mut ir.steps[1].kind else {
            unreachable!("test branch")
        };
        *target = 2;
        ir.verify().unwrap();
    }

    #[test]
    fn packed_join_checks_both_result_words_and_the_highest_source_register() {
        let highest = MAX_IR_REGISTERS - 1;
        let span = Span::new(2, 3);
        let mut registers = vec![ValueType::Integer; MAX_IR_REGISTERS];
        registers[0] = ValueType::Boolean;
        let mut ir = ScalarExpressionIr {
            registers,
            slots: Vec::new(),
            root: 63,
            result_width: 2,
            steps: [
                Operation::Boolean {
                    dst: 0,
                    value: true,
                },
                Operation::Integer {
                    dst: highest,
                    value: 7,
                },
                Operation::Integer { dst: 63, value: 2 },
                Operation::Branch {
                    condition: 0,
                    when_true: true,
                    target: 6,
                },
                Operation::Move {
                    dst: 64,
                    src: highest,
                },
                Operation::Jump { target: 7 },
                Operation::Move {
                    dst: 64,
                    src: highest,
                },
            ]
            .into_iter()
            .map(|kind| Instruction { kind, span })
            .collect(),
        };
        ir.verify().unwrap();

        ir.steps[6].kind = Operation::Move {
            dst: 64,
            src: MAX_IR_REGISTERS,
        };
        assert_eq!(ir.verify().unwrap_err().span, span);
        ir.steps[6].kind = Operation::Work;
        assert_eq!(ir.verify().unwrap_err().span, Span::default());
        ir.steps[6].kind = Operation::Move {
            dst: 64,
            src: highest,
        };
        ir.steps[1].kind = Operation::Work;
        assert_eq!(ir.verify().unwrap_err().span, span);
    }

    #[test]
    fn conditional_join_requires_a_value_from_each_selected_arm() {
        let intact = lower("print(if true { 1 } elif false { 2 } else { 3 });");
        let first_jump = intact
            .steps
            .iter()
            .position(|step| matches!(step.kind, Operation::Jump { .. }))
            .unwrap();
        let mut missing_value = intact.clone();
        missing_value.steps[first_jump - 1].kind = Operation::Work;
        assert_eq!(
            missing_value.verify().unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
        for target in [first_jump, intact.steps.len() + 1] {
            let mut bad_target = intact.clone();
            let span = bad_target.steps[first_jump].span;
            bad_target.steps[first_jump].kind = Operation::Jump { target };
            assert_eq!(bad_target.verify().unwrap_err().span, span);
        }
    }

    #[test]
    fn verifies_current_scalar_statement_expressions_without_new_cli() {
        for source in [
            "",
            "print(\"हिन्दी\");",
            "var x=1; while x<3 { x+=1; } print(x);",
            "repeat 3 as n { print(n); }",
            "if true { print(false and (1/0==1)); } else { print(42); }",
            "print(~0); print(-1 >>> 1); print(true == false);",
        ] {
            let program = compile(source).unwrap();
            crate::native_preflight::inspect(&program).unwrap();
            verify_program(&program).unwrap();
        }
    }
}
