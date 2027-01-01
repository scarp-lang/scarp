//! Private, bounded scalar program IR lowered from the canonical resolved plan.
//! No interpreter fallback, target ABI, public commands, or native object output.

mod calls;
mod definite_slots;
mod local_storage;

#[cfg(test)]
mod execute;

use super::{aggregates, invalid, IntegerWidth, ScalarExpressionIr};
use crate::{
    ast::{BinaryOperator, MatchLiteral, OutputTarget},
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    native_platform::{NativeIntrinsic, NativeProfile, NativeStatement},
    resolver::{
        DestructureStep, ResolvedArgument, ResolvedCall, ResolvedProgram, ResolvedStatement,
    },
    types::{TypeId, TypeKind, TypeRegistry},
    value::ValueType,
};
use std::ops::Range;

pub(super) use self::calls::{ScalarCallGraph, StackBound};
use self::definite_slots::SlotSet;
pub(super) use self::local_storage::LocalStorage;

const MAX_PROGRAM_SLOTS: usize = 256;
const MAX_PROGRAM_STEPS: usize = 4096;
const MAX_LITERAL_BYTES: usize = 65536;
const MAX_EXPRESSION_NODES: usize = 16384;
const MAX_UEFI_LITERAL_CHARACTERS: usize = 1024;

fn text_match_profile(profile: NativeProfile) -> bool {
    matches!(
        profile,
        NativeProfile::Scalar | NativeProfile::Linux | NativeProfile::Windows
    )
}

fn unsupported_text_match(span: Span) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::NativeUnsupported,
        span,
        "native text match requires string literals or lazy conditionals with literal results",
    )
    .with_help("use the interpreter for dynamically produced or stored strings")
}

type LoweredTextMatch = (
    crate::resolver::ResolvedExpression,
    Vec<(i64, usize)>,
    Vec<u32>,
);

fn lower_text_match(
    value: &crate::resolver::ResolvedExpression,
    cases: &[(MatchLiteral, usize)],
    literal_bytes: &mut usize,
    span: Span,
) -> Result<LoweredTextMatch, Diagnostic> {
    use crate::ast::ExpressionKind;
    // Match-local IDs use exact string identity and never cross the native ABI.
    let mut keys = std::collections::BTreeMap::<&str, i64>::new();
    let mut token = |text, at| {
        *literal_bytes = literal_bytes
            .checked_add(str::len(text))
            .filter(|total| *total <= MAX_LITERAL_BYTES)
            .ok_or_else(|| invalid(at).with_help("native literals exceed the 65536-byte limit"))?;
        let next = keys.len() as i64;
        Ok::<_, Diagnostic>(*keys.entry(text).or_insert(next))
    };
    let mut lowered = value.clone();
    let is_text = |i| value.types.get(i) == Some(&ValueType::String.id());
    for (index, node) in value.syntax.nodes().iter().enumerate() {
        if let ExpressionKind::Binary { left, right, .. } = &node.kind {
            if is_text(*left) || is_text(*right) {
                return Err(unsupported_text_match(node.span));
            }
        }
        if !is_text(index) {
            continue;
        }
        match &node.kind {
            ExpressionKind::String(text) => {
                lowered.syntax.nodes[index].kind =
                    ExpressionKind::Integer(token(text.as_str(), node.span)?);
            }
            ExpressionKind::Group { expression } if is_text(*expression) => {}
            ExpressionKind::Conditional {
                branches,
                otherwise,
            } if is_text(*otherwise) && branches.iter().all(|arm| is_text(arm.result)) => {}
            _ => return Err(unsupported_text_match(node.span)),
        }
        lowered.types[index] = ValueType::Integer.id();
    }
    let mut dispatch = Vec::with_capacity(cases.len());
    let mut costs = Vec::with_capacity(cases.len());
    for (literal, target) in cases {
        let MatchLiteral::Text(text) = literal else {
            return Err(unsupported_text_match(span));
        };
        dispatch.push((token(text.as_str(), span)?, *target));
        costs.push(1 + (text.len() as u32).div_ceil(64));
    }
    lowered.kind = ValueType::Integer.into();
    Ok((lowered, dispatch, costs))
}

fn uefi_literal(text: &str, span: Span) -> Result<(), Diagnostic> {
    if text.chars().take(MAX_UEFI_LITERAL_CHARACTERS + 1).count() > MAX_UEFI_LITERAL_CHARACTERS
        || text.chars().any(|ch| {
            ch > '\u{ffff}' || (ch.is_control() && !matches!(ch, '\r' | '\n' | '\t' | '\x08'))
        })
    {
        return Err(Diagnostic::new(
            DiagnosticKind::NativeUnsupported,
            span,
            "UEFI console output requires at most 1024 UCS-2 characters and no embedded NUL or unsupported control character",
        ));
    }
    Ok(())
}

fn native_call(expression: &crate::resolver::ResolvedExpression) -> Option<NativeIntrinsic> {
    match expression.calls.get(expression.syntax.root())? {
        Some(ResolvedCall::Native(intrinsic)) => Some(*intrinsic),
        _ => None,
    }
}

fn discardable_user_call(
    expression: &crate::resolver::ResolvedExpression,
    targets: Option<&super::CallTargets>,
) -> bool {
    targets.is_some_and(|targets| targets.profile == NativeProfile::Scalar)
        && matches!(
            expression.calls.get(expression.syntax.root()),
            Some(Some(ResolvedCall::User { .. }))
        )
}

type FunctionFrame<'a> = (&'a [Range<usize>], &'a TypeRegistry, &'a [TypeId]);

const MAX_PATTERN_WORK: u8 = 127;

type PatternStores = Vec<(usize, Range<usize>)>;

fn lower_pattern(
    pattern: &[DestructureStep],
    value: &crate::resolver::ResolvedExpression,
    registry: &TypeRegistry,
    span: Span,
    local: impl Fn(usize) -> Result<Range<usize>, Diagnostic>,
) -> Result<(u8, PatternStores), Diagnostic> {
    let unsupported = || {
        invalid(span).with_help(
            "native patterns require supported inline tuple, fixed-array or record values and at most 127 nested visits",
        )
    };
    let (root, members) = pattern.split_first().ok_or_else(unsupported)?;
    if !matches!(
        root,
        DestructureStep::Tuple(_) | DestructureStep::Array(_) | DestructureStep::Record(_)
    ) {
        return Err(unsupported());
    }
    let work = u8::try_from(members.len())
        .ok()
        .filter(|work| (1..=MAX_PATTERN_WORK).contains(work))
        .ok_or_else(unsupported)?;
    let kind = value.types[value.syntax.root()];
    let mut layouts = aggregates::AggregateLayouts::new(registry);
    let mut pending = vec![(kind, 0..layouts.lanes(kind, span)?.len())];
    let mut stores = Vec::new();
    for step in pattern {
        let (kind, source) = pending.pop().ok_or_else(unsupported)?;
        let mut push = |child, index| {
            let range = layouts.component(kind, index, span)?;
            pending.push((child, source.start + range.start..source.start + range.end));
            Ok::<_, Diagnostic>(())
        };
        match (step, registry.get(kind)) {
            (DestructureStep::Tuple(arity), Some(TypeKind::Tuple(fields)))
                if *arity == fields.len() =>
            {
                for (index, &child) in fields.iter().enumerate().rev() {
                    push(child, index)?;
                }
            }
            (
                DestructureStep::Array(arity),
                Some(TypeKind::Sequence {
                    element,
                    length: Some(len),
                }),
            ) if *len == *arity as u64 => {
                for index in (0..*arity).rev() {
                    push(*element, index)?;
                }
            }
            (DestructureStep::Record(offsets), Some(TypeKind::Record { fields, .. })) => {
                for &index in offsets.iter().rev() {
                    push(*fields.get(index).ok_or_else(unsupported)?, index)?;
                }
            }
            (DestructureStep::Bind(slot), _) => {
                let target = local(*slot)?;
                if target.len() != source.len() {
                    return Err(unsupported());
                }
                stores.push((target.start, source));
            }
            (DestructureStep::Discard, _) => {}
            _ => return Err(unsupported()),
        }
    }
    if !pending.is_empty() {
        return Err(unsupported());
    }
    // Named fields can appear out of declaration order. Values only become
    // observable after the whole pattern succeeds, so publish in lane order.
    stores.sort_unstable_by_key(|(_, source)| source.start);
    Ok((work, stores))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::scalar_ir) struct ProgramStep {
    pub(in crate::scalar_ir) span: Span,
    /// The interpreter charges one work step per resolved operation except
    /// retirement. This is an accounting event, not a loop-iteration bound.
    pub(in crate::scalar_ir) charge_work: bool,
    pub(in crate::scalar_ir) kind: ProgramOp,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::scalar_ir) enum ProgramOp {
    Return {
        value: ScalarExpressionIr,
    },
    Store {
        slot: usize,
        value: ScalarExpressionIr,
    },
    Destructure {
        value: ScalarExpressionIr,
        work: u8,
        stores: Vec<(usize, Range<usize>)>,
    },
    TupleSet {
        slot: usize,
        member: Range<usize>,
        index_span: Span,
        work: u8,
        value: ScalarExpressionIr,
    },
    Update {
        slot: usize,
        operator: BinaryOperator,
        operator_span: Span,
        value: ScalarExpressionIr,
    },
    RepeatInit {
        count: ScalarExpressionIr,
        count_slot: usize,
        index_slot: usize,
    },
    RepeatGuard {
        count_slot: usize,
        index_slot: usize,
        target: usize,
    },
    RepeatNext {
        index_slot: usize,
    },
    JumpIfFalse {
        condition: ScalarExpressionIr,
        target: usize,
    },
    Assert {
        condition: ScalarExpressionIr,
    },
    Dispatch {
        subject: ScalarExpressionIr,
        cases: Vec<(i64, usize)>,
        text_costs: Option<Vec<u32>>,
        otherwise: usize,
    },
    Jump {
        target: usize,
    },
    LoopControl {
        target: usize,
        retire: Vec<usize>,
    },
    Retire {
        slots: Vec<usize>,
    },
    PrintValue {
        value: ScalarExpressionIr,
    },
    PrintLiteral {
        text: Vec<u8>,
    },
    NativeStatement(NativeStatement),
    Evaluate {
        value: ScalarExpressionIr,
    },
}

impl ProgramOp {
    fn successors(&self, pc: usize) -> impl Iterator<Item = usize> + '_ {
        let (edges, cases): (_, &[(i64, usize)]) = match self {
            Self::Return { .. } => ([None, None], &[]),
            Self::Jump { target } | Self::LoopControl { target, .. } => {
                ([Some(*target), None], &[])
            }
            Self::JumpIfFalse { target, .. } | Self::RepeatGuard { target, .. } => {
                ([Some(pc + 1), Some(*target)], &[])
            }
            Self::Dispatch {
                cases, otherwise, ..
            } => ([Some(*otherwise), None], cases),
            _ => ([Some(pc + 1), None], &[]),
        };
        edges
            .into_iter()
            .flatten()
            .chain(cases.iter().map(|&(_, target)| target))
    }

    pub(super) fn expression(&self) -> Option<&ScalarExpressionIr> {
        match self {
            Self::Return { value }
            | Self::Store { value, .. }
            | Self::Destructure { value, .. }
            | Self::TupleSet { value, .. }
            | Self::Update { value, .. }
            | Self::RepeatInit { count: value, .. }
            | Self::JumpIfFalse {
                condition: value, ..
            }
            | Self::Assert { condition: value }
            | Self::Dispatch { subject: value, .. }
            | Self::PrintValue { value }
            | Self::Evaluate { value } => Some(value),
            _ => None,
        }
    }

    fn expression_mut(&mut self) -> Option<&mut ScalarExpressionIr> {
        match self {
            Self::Return { value }
            | Self::Store { value, .. }
            | Self::Destructure { value, .. }
            | Self::TupleSet { value, .. }
            | Self::Update { value, .. }
            | Self::RepeatInit { count: value, .. }
            | Self::JumpIfFalse {
                condition: value, ..
            }
            | Self::Assert { condition: value }
            | Self::Dispatch { subject: value, .. }
            | Self::PrintValue { value }
            | Self::Evaluate { value } => Some(value),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ScalarProgramIr {
    slots: Vec<ValueType>,
    slot_widths: Vec<usize>,
    steps: Vec<ProgramStep>,
    // None is a script; Some(0) is a genuine zero-argument function.
    function_parameters: Option<usize>,
    bounded: bool,
    profile: NativeProfile,
}

impl ScalarProgramIr {
    pub(super) fn lower(program: &ResolvedProgram) -> Result<Self, Diagnostic> {
        let slots = program
            .binding_types()
            .iter()
            .map(|kind| kind.as_primitive().ok_or_else(|| invalid(Span::default())))
            .collect::<Result<Vec<_>, _>>()?;
        Self::lower_operations(slots, &program.statements, None, false, None, None)
    }

    pub(super) fn lower_integer_function(
        program: &ResolvedProgram,
        max_parameters: usize,
    ) -> Result<Self, Diagnostic> {
        Self::lower_function(program, max_parameters, false)
    }

    pub(super) fn lower_bounded_integer_function(
        program: &ResolvedProgram,
        max_parameters: usize,
    ) -> Result<Self, Diagnostic> {
        Self::lower_function(program, max_parameters, true)
    }

    fn lower_function(
        program: &ResolvedProgram,
        max_parameters: usize,
        bounded: bool,
    ) -> Result<Self, Diagnostic> {
        if let Some(statement) = program.statements.first() {
            return Err(unsupported_function(statement.span));
        }
        if program.functions().len() != 1 || program.functions.len() != 1 {
            return Err(unsupported_function(Span::default()));
        }
        Self::lower_selected_function(program, 0, max_parameters, bounded, None)
    }

    fn lower_selected_function(
        program: &ResolvedProgram,
        id: usize,
        max_parameters: usize,
        bounded: bool,
        call_targets: Option<&super::CallTargets>,
    ) -> Result<Self, Diagnostic> {
        let signature = program.function_metadata(id);
        let function = &program.functions[id];
        let profile = call_targets.map_or(NativeProfile::Scalar, |targets| targets.profile);
        let unsupported = |span| {
            if profile == NativeProfile::Firmware {
                invalid(span).with_help("UEFI supports bounded integer functions, static print literals and x86_pause()")
            } else if profile == NativeProfile::Kernel {
                invalid(span)
                    .with_help("use bounded integer functions and supported kernel intrinsics")
            } else if profile.native_addresses() {
                invalid(span)
                    .with_help("use bounded integer functions and supported address observations")
            } else if call_targets.is_some() {
                invalid(span).with_help("use pure integer functions with required integer parameters, bounded locals and integer returns")
            } else {
                unsupported_function(span)
            }
        };
        let parameters = signature.parameters.len();
        if !signature.type_parameters.is_empty() {
            return Err(
                unsupported(signature.span).with_help("run generic functions in the interpreter")
            );
        }
        if (profile == NativeProfile::Scalar && !signature.pure)
            || signature.result != ValueType::Integer
            || parameters > max_parameters
        {
            return Err(unsupported(signature.span));
        }
        for parameter in &signature.parameters {
            if parameter.kind != ValueType::Integer || parameter.default.is_some() {
                return Err(unsupported(parameter.span));
            }
        }
        if let Some(contract) = signature.contracts.first() {
            return Err(unsupported(contract.span));
        }
        let len = function.statements.len();
        for (pc, step) in function.statements.iter().enumerate() {
            match &step.kind {
                ResolvedStatement::Store { .. }
                | ResolvedStatement::Update { .. }
                | ResolvedStatement::Return { value: Some(_) }
                | ResolvedStatement::Retire { .. } => {}
                ResolvedStatement::JumpIfFalse { target, .. }
                | ResolvedStatement::Jump { target }
                    if *target <= len && (bounded || *target > pc) => {}
                ResolvedStatement::Match { value, .. } if value.kind == ValueType::Boolean => {}
                ResolvedStatement::MatchLiteral { value, .. }
                    if value.kind == ValueType::Integer
                        || (value.kind == ValueType::String && text_match_profile(profile)) => {}
                ResolvedStatement::LoopControl { target, .. } if bounded && *target <= len => {}
                ResolvedStatement::RepeatInit { .. } | ResolvedStatement::RepeatNext { .. }
                    if bounded => {}
                ResolvedStatement::RepeatGuard { target, .. } if bounded && *target <= len => {}
                ResolvedStatement::Destructure { .. }
                | ResolvedStatement::TupleSet { .. }
                | ResolvedStatement::Assert { message: None, .. }
                    if bounded && profile == NativeProfile::Scalar => {}
                ResolvedStatement::Output {
                    arguments,
                    target: OutputTarget::Stdout,
                    newline: true,
                } if profile == NativeProfile::Firmware
                    && matches!(arguments.as_slice(), [ResolvedArgument::String(_)]) => {}
                ResolvedStatement::Call { expression }
                    if native_call(expression).is_some_and(|call| call.available(profile))
                        || discardable_user_call(expression, call_targets) => {}
                _ => return Err(unsupported(step.span)),
            }
        }
        let registry = program.type_registry();
        let mut layouts = aggregates::AggregateLayouts::new(registry);
        let mut slots = Vec::new();
        let mut ranges = Vec::new();
        for &kind in &function.slot_types {
            if kind == ValueType::String.id() && text_match_profile(profile) {
                return Err(unsupported_text_match(signature.span));
            }
            let start = slots.len();
            if let Some(kind) = aggregates::scalar(kind)
                .filter(|kind| bounded || IntegerWidth::fixed(*kind).is_none())
            {
                slots.push(kind);
            } else if bounded {
                slots.extend_from_slice(layouts.lanes(kind, signature.span)?);
            } else {
                return Err(unsupported(signature.span));
            }
            if slots.len() > MAX_PROGRAM_SLOTS {
                return Err(unsupported(signature.span));
            }
            ranges.push(start..slots.len());
        }
        Self::lower_operations(
            slots,
            &function.statements,
            Some(parameters),
            bounded,
            call_targets,
            bounded.then_some((&ranges, registry, &function.slot_types)),
        )
    }

    fn lower_operations(
        slots: Vec<ValueType>,
        operations: &[crate::resolver::ResolvedOperation],
        function_parameters: Option<usize>,
        bounded: bool,
        call_targets: Option<&super::CallTargets>,
        frame: Option<FunctionFrame<'_>>,
    ) -> Result<Self, Diagnostic> {
        if slots.len() > MAX_PROGRAM_SLOTS || operations.len() > MAX_PROGRAM_STEPS {
            return Err(invalid(Span::default()));
        }
        let mut steps = Vec::with_capacity(operations.len());
        let mut total_nodes = 0usize;
        let mut literal_bytes = 0usize;
        let profile = call_targets.map_or(NativeProfile::Scalar, |targets| targets.profile);
        let expression_frame = frame.map(|(ranges, registry, _)| (ranges, registry));
        let lower_expression =
            |value| ScalarExpressionIr::lower(value, &slots, call_targets, expression_frame);
        for statement in operations {
            let local = |slot| -> Result<Range<usize>, Diagnostic> {
                match frame {
                    Some((ranges, _, _)) => ranges
                        .get(slot)
                        .cloned()
                        .ok_or_else(|| invalid(statement.span)),
                    None => Ok(slot..slot + 1),
                }
            };
            let scalar_local = |slot| {
                let range = local(slot)?;
                if range.len() != 1 {
                    return Err(invalid(statement.span));
                }
                Ok(range.start)
            };
            let retired = |slots: &[usize]| -> Result<Vec<usize>, Diagnostic> {
                let mut retire = Vec::new();
                for &slot in slots {
                    retire.extend(local(slot)?);
                }
                Ok(retire)
            };
            let kind = match &statement.kind {
                ResolvedStatement::Return { value: Some(value) }
                    if function_parameters.is_some() =>
                {
                    ProgramOp::Return {
                        value: lower_expression(value)?,
                    }
                }
                ResolvedStatement::Store { slot, value } => ProgramOp::Store {
                    slot: local(*slot)?.start,
                    value: lower_expression(value)?,
                },
                ResolvedStatement::Destructure { steps, value }
                    if function_parameters.is_some()
                        && bounded
                        && profile == NativeProfile::Scalar =>
                {
                    let (_, registry, _) = frame.ok_or_else(|| invalid(statement.span))?;
                    let (work, stores) =
                        lower_pattern(steps, value, registry, statement.span, local)?;
                    ProgramOp::Destructure {
                        value: lower_expression(value)?,
                        work,
                        stores,
                    }
                }
                ResolvedStatement::TupleSet {
                    slot,
                    index,
                    value,
                    index_span,
                } if function_parameters.is_some()
                    && bounded
                    && profile == NativeProfile::Scalar =>
                {
                    let (_, registry, types) = frame.ok_or_else(|| invalid(statement.span))?;
                    let kind = *types.get(*slot).ok_or_else(|| invalid(*index_span))?;
                    let mut layouts = aggregates::AggregateLayouts::new(registry);
                    let (member, work) = layouts.tuple_member(kind, *index, *index_span)?;
                    ProgramOp::TupleSet {
                        slot: local(*slot)?.start,
                        member,
                        index_span: *index_span,
                        work,
                        value: lower_expression(value)?,
                    }
                }
                ResolvedStatement::Update {
                    slot,
                    operator,
                    operator_span,
                    value,
                } => ProgramOp::Update {
                    slot: scalar_local(*slot)?,
                    operator: *operator,
                    operator_span: *operator_span,
                    value: lower_expression(value)?,
                },
                ResolvedStatement::RepeatInit {
                    count,
                    count_slot,
                    index_slot,
                } => ProgramOp::RepeatInit {
                    count: lower_expression(count)?,
                    count_slot: scalar_local(*count_slot)?,
                    index_slot: scalar_local(*index_slot)?,
                },
                ResolvedStatement::RepeatGuard {
                    count_slot,
                    index_slot,
                    target,
                } => ProgramOp::RepeatGuard {
                    count_slot: scalar_local(*count_slot)?,
                    index_slot: scalar_local(*index_slot)?,
                    target: *target,
                },
                ResolvedStatement::RepeatNext { index_slot } => ProgramOp::RepeatNext {
                    index_slot: scalar_local(*index_slot)?,
                },
                ResolvedStatement::JumpIfFalse { condition, target } => ProgramOp::JumpIfFalse {
                    condition: lower_expression(condition)?,
                    target: *target,
                },
                ResolvedStatement::Match { value, dispatch }
                    if value.kind == ValueType::Boolean =>
                {
                    let [when_false, when_true] = dispatch.as_ref() else {
                        return Err(invalid(statement.span));
                    };
                    if when_false.payload.is_some() || when_true.payload.is_some() {
                        return Err(invalid(statement.span));
                    }
                    ProgramOp::Dispatch {
                        subject: lower_expression(value)?,
                        cases: vec![(0, when_false.instruction)],
                        text_costs: None,
                        otherwise: when_true.instruction,
                    }
                }
                ResolvedStatement::MatchLiteral {
                    value,
                    cases,
                    otherwise,
                } if value.kind == ValueType::Integer => {
                    let lowered = cases
                        .iter()
                        .map(|(literal, target)| match literal {
                            MatchLiteral::Integer(key) => Ok((*key, *target)),
                            MatchLiteral::Text(_) => Err(invalid(statement.span)),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    ProgramOp::Dispatch {
                        subject: lower_expression(value)?,
                        cases: lowered,
                        text_costs: None,
                        otherwise: *otherwise,
                    }
                }
                ResolvedStatement::MatchLiteral {
                    value,
                    cases,
                    otherwise,
                } if value.kind == ValueType::String && text_match_profile(profile) => {
                    let (subject, cases, costs) =
                        lower_text_match(value, cases, &mut literal_bytes, statement.span)?;
                    ProgramOp::Dispatch {
                        subject: ScalarExpressionIr::lower(
                            &subject,
                            &slots,
                            call_targets,
                            expression_frame,
                        )?,
                        cases,
                        text_costs: Some(costs),
                        otherwise: *otherwise,
                    }
                }
                ResolvedStatement::Jump { target } => ProgramOp::Jump { target: *target },
                ResolvedStatement::LoopControl { target, retire } => ProgramOp::LoopControl {
                    target: *target,
                    retire: retired(retire)?,
                },
                ResolvedStatement::Retire { slots } => ProgramOp::Retire {
                    slots: retired(slots)?,
                },
                ResolvedStatement::Assert {
                    condition,
                    message: None,
                } if function_parameters.is_some()
                    && bounded
                    && profile == NativeProfile::Scalar =>
                {
                    ProgramOp::Assert {
                        condition: lower_expression(condition)?,
                    }
                }

                ResolvedStatement::Output {
                    arguments,
                    target: OutputTarget::Stdout,
                    newline: true,
                } if arguments.len() == 1 => match &arguments[0] {
                    ResolvedArgument::Expression(value) => ProgramOp::PrintValue {
                        value: lower_expression(value)?,
                    },
                    ResolvedArgument::String(text) => {
                        if profile == NativeProfile::Firmware {
                            uefi_literal(text, statement.span)?;
                        }
                        literal_bytes = literal_bytes
                            .checked_add(text.len())
                            .ok_or_else(|| invalid(statement.span))?;
                        if literal_bytes > MAX_LITERAL_BYTES {
                            return Err(invalid(statement.span));
                        }
                        ProgramOp::PrintLiteral {
                            text: text.as_bytes().to_vec(),
                        }
                    }
                },
                ResolvedStatement::Call { expression } => match native_call(expression) {
                    Some(NativeIntrinsic::Statement(op)) => ProgramOp::NativeStatement(op),
                    Some(NativeIntrinsic::Value(_)) => ProgramOp::Evaluate {
                        value: lower_expression(expression)?,
                    },
                    None if discardable_user_call(expression, call_targets) => {
                        ProgramOp::Evaluate {
                            value: lower_expression(expression)?,
                        }
                    }
                    None => return Err(invalid(statement.span)),
                },
                _ => return Err(invalid(statement.span)),
            };
            let expression_nodes = kind.expression().map_or(0, |value| value.registers.len());
            total_nodes = total_nodes
                .checked_add(expression_nodes)
                .ok_or_else(|| invalid(statement.span))?;
            if total_nodes > MAX_EXPRESSION_NODES {
                return Err(invalid(statement.span));
            }
            let charge_work = !matches!(kind, ProgramOp::Retire { .. });
            steps.push(ProgramStep {
                span: statement.span,
                charge_work,
                kind,
            });
        }
        let mut slot_widths = vec![1; slots.len()];
        if let Some((ranges, _, _)) = frame {
            for range in ranges {
                slot_widths[range.start] = range.len();
                slot_widths[range.start + 1..range.end].fill(0);
            }
        }
        let ir = Self {
            slots,
            slot_widths,
            steps,
            function_parameters,
            bounded,
            profile,
        };
        ir.verify_with_calls(call_targets.map(|targets| targets.arities.as_slice()))?;
        Ok(ir)
    }

    /// A strictly linear program of integer stores may become a freestanding
    /// object kernel. Only the LAST store's integer value is returned. This is
    /// not execution of general Scarp statements, I/O or runtime budgets.
    pub(super) fn integer_kernel(&self) -> Result<&Self, Diagnostic> {
        if self.is_function()
            || self.steps.is_empty()
            || self.slots.is_empty()
            || self.slots.iter().any(|kind| *kind != ValueType::Integer)
        {
            return Err(invalid(Span::default()));
        }
        for step in &self.steps {
            match &step.kind {
                ProgramOp::Store { slot, value }
                    if self.slots.get(*slot) == Some(&ValueType::Integer)
                        && value.registers.get(value.root) == Some(&ValueType::Integer) => {}
                _ => return Err(invalid(step.span)),
            }
        }
        Ok(self)
    }

    pub(super) fn parameters(&self) -> usize {
        self.function_parameters.unwrap_or(0)
    }

    pub(super) fn is_function(&self) -> bool {
        self.function_parameters.is_some()
    }

    pub(super) fn is_bounded(&self) -> bool {
        self.bounded
    }

    pub(super) fn operations(&self) -> &[ProgramStep] {
        &self.steps
    }

    pub(super) fn integer_slot_count(&self) -> usize {
        self.slots.len()
    }

    pub(super) fn integer_stores(&self) -> impl Iterator<Item = (usize, &ScalarExpressionIr)> {
        self.steps.iter().map(|step| match &step.kind {
            ProgramOp::Store { slot, value } => (*slot, value),
            _ => unreachable!("only invoke after checking integer_kernel()"),
        })
    }

    fn check_slot(&self, slot: usize, kind: ValueType, span: Span) -> Result<(), Diagnostic> {
        if self.slots.get(slot) == Some(&kind) && self.slot_widths.get(slot) == Some(&1) {
            Ok(())
        } else {
            Err(invalid(span))
        }
    }

    fn check_retirement(&self, lanes: &[usize], span: Span) -> Result<(), Diagnostic> {
        if lanes.is_empty() {
            return Ok(());
        }

        let mut retired = SlotSet::empty();
        for &lane in lanes {
            if lane >= self.slots.len() {
                return Err(invalid(span));
            }
            retired.insert(lane);
        }

        // Definite initialization tracks individual lanes, while physical
        // stack allocation retires each aggregate as one contiguous group.
        // Both analyses must see the same lifetime at every exit.
        for (head, &width) in self.slot_widths.iter().enumerate() {
            if width > 1 {
                let retire_group = retired.contains(head);
                if (head + 1..head + width).any(|lane| retired.contains(lane) != retire_group) {
                    return Err(invalid(span));
                }
            }
        }
        Ok(())
    }

    pub(super) fn slot_kind(&self, slot: usize) -> Option<ValueType> {
        self.slots.get(slot).copied()
    }

    fn check_expression(
        &self,
        expression: &ScalarExpressionIr,
        kind: Option<ValueType>,
        span: Span,
        call_arities: Option<&[usize]>,
    ) -> Result<(), Diagnostic> {
        expression.verify_with_calls(call_arities)?;
        for instruction in &expression.steps {
            if instruction.span.start < span.start
                || instruction.span.end > span.end
                || (matches!(instruction.kind, super::Operation::AddressOf { .. })
                    && !self.profile.native_addresses())
            {
                return Err(invalid(instruction.span));
            }
        }
        if expression.slots != self.slots
            || kind.is_some_and(|expected| {
                expression.result_width != 1 || expression.registers[expression.root] != expected
            })
        {
            return Err(invalid(span));
        }
        Ok(())
    }

    /// Check every operation, including currently unreachable source code.
    /// Then walk possible statement edges without executing user expressions.
    pub(super) fn verify(&self) -> Result<(), Diagnostic> {
        self.verify_with_calls(None)
    }

    fn verify_with_calls(&self, call_arities: Option<&[usize]>) -> Result<(), Diagnostic> {
        let len = self.steps.len();
        let function = self.is_function();
        let parameters = self.parameters();
        if (self.bounded && !function)
            || (call_arities.is_some() && !self.bounded)
            || len > MAX_PROGRAM_STEPS
            || self.slots.len() > MAX_PROGRAM_SLOTS
            || self.slot_widths.len() != self.slots.len()
            || self.slots.get(..parameters).map_or(true, |kinds| {
                kinds.iter().any(|kind| *kind != ValueType::Integer)
            })
        {
            return Err(invalid(Span::default()));
        }
        let mut local = 0;
        while local < self.slot_widths.len() {
            let width = self.slot_widths[local];
            let tail = self.slot_widths.get(local + 1..local.saturating_add(width));
            if width == 0
                || width > aggregates::MAX_AGGREGATE_LANES
                || (local < parameters && width != 1)
                || !tail.is_some_and(|tail| tail.iter().all(|&width| width == 0))
            {
                return Err(invalid(Span::default()));
            }
            local += width;
        }
        let mut literal_bytes = 0usize;
        let mut total_nodes = 0usize;
        for (pc, instruction) in self.steps.iter().enumerate() {
            let span = instruction.span;
            if span.start > span.end
                || instruction.charge_work == matches!(instruction.kind, ProgramOp::Retire { .. })
            {
                return Err(invalid(span));
            }
            if function {
                match &instruction.kind {
                    ProgramOp::Store { slot, .. } | ProgramOp::Update { slot, .. }
                        if *slot >= parameters => {}
                    ProgramOp::JumpIfFalse { target, .. } | ProgramOp::Jump { target }
                        if self.bounded || *target > pc => {}
                    ProgramOp::Dispatch { .. } => {}
                    ProgramOp::LoopControl { retire, .. }
                        if self.bounded && retire.iter().all(|s| *s >= parameters) => {}
                    ProgramOp::RepeatInit {
                        count_slot,
                        index_slot,
                        ..
                    }
                    | ProgramOp::RepeatGuard {
                        count_slot,
                        index_slot,
                        ..
                    } if self.bounded && *count_slot >= parameters && *index_slot >= parameters => {
                    }
                    ProgramOp::RepeatNext { index_slot }
                        if self.bounded && *index_slot >= parameters => {}
                    ProgramOp::Retire { slots } if slots.iter().all(|s| *s >= parameters) => {}
                    ProgramOp::Destructure { .. } | ProgramOp::TupleSet { .. }
                        if self.bounded && self.profile == NativeProfile::Scalar => {}
                    ProgramOp::Return { .. } => {}
                    ProgramOp::Assert { .. }
                        if self.bounded && self.profile == NativeProfile::Scalar => {}
                    ProgramOp::PrintLiteral { .. } if self.profile == NativeProfile::Firmware => {}
                    ProgramOp::NativeStatement(op)
                        if NativeIntrinsic::Statement(*op).available(self.profile) => {}
                    ProgramOp::Evaluate { .. } if self.profile.native_addresses() => {}
                    ProgramOp::Evaluate { value }
                        if self.profile == NativeProfile::Scalar
                            && self.bounded
                            && call_arities.is_some()
                            && matches!(
                                value.steps.last().map(|step| &step.kind),
                                Some(super::Operation::Call { dst, .. }) if *dst == value.root
                            ) => {}
                    _ => return Err(invalid(span)),
                }
            }
            let expression = match &instruction.kind {
                ProgramOp::Return { value } if function => {
                    self.check_expression(value, Some(ValueType::Integer), span, call_arities)?;
                    Some(value)
                }
                ProgramOp::Return { .. } => return Err(invalid(span)),
                ProgramOp::Store { slot, value } => {
                    self.check_expression(value, None, span, call_arities)?;
                    let range = *slot..slot.saturating_add(value.result_width);
                    if self.slot_widths.get(*slot) != Some(&value.result_width)
                        || self.slots.get(range) != Some(&value.registers[value.results()])
                    {
                        return Err(invalid(span));
                    }
                    Some(value)
                }
                ProgramOp::Destructure {
                    value,
                    work,
                    stores,
                } if function && self.bounded && self.profile == NativeProfile::Scalar => {
                    self.check_expression(value, None, span, call_arities)?;
                    if !(1..=MAX_PATTERN_WORK).contains(work) || stores.len() > usize::from(*work) {
                        return Err(invalid(span));
                    }
                    let lanes = &value.registers[value.results()];
                    let mut previous_end = 0;
                    let mut written = [false; MAX_PROGRAM_SLOTS];
                    for (slot, source) in stores {
                        if *slot < parameters
                            || source.start < previous_end
                            || source.is_empty()
                            || self.slot_widths.get(*slot) != Some(&source.len())
                            || self.slots.get(*slot..slot.saturating_add(source.len()))
                                != lanes.get(source.clone())
                            || source.end > lanes.len()
                            || written[*slot]
                        {
                            return Err(invalid(span));
                        }
                        written[*slot] = true;
                        previous_end = source.end;
                    }
                    Some(value)
                }
                ProgramOp::Destructure { .. } => return Err(invalid(span)),
                ProgramOp::TupleSet {
                    slot,
                    member,
                    index_span,
                    work,
                    value,
                } if function && self.bounded && self.profile == NativeProfile::Scalar => {
                    self.check_expression(value, None, span, call_arities)?;
                    let width = *self.slot_widths.get(*slot).ok_or_else(|| invalid(span))?;
                    if *slot < parameters
                        || index_span.start < span.start
                        || index_span.start > index_span.end
                        || index_span.end > span.end
                        || !(1..=width).contains(&usize::from(*work))
                        || member.end > width
                        || member.len() != value.result_width
                        || self.slots.get(*slot + member.start..*slot + member.end)
                            != Some(&value.registers[value.results()])
                    {
                        return Err(invalid(span));
                    }
                    Some(value)
                }
                ProgramOp::TupleSet { .. } => return Err(invalid(span)),
                ProgramOp::Update {
                    slot,
                    operator,
                    operator_span,
                    value,
                } => {
                    if operator.is_comparison()
                        || operator_span.start > operator_span.end
                        || operator_span.start < span.start
                        || operator_span.end > span.end
                    {
                        return Err(invalid(*operator_span));
                    }
                    let kind = self
                        .slot_kind(*slot)
                        .filter(|&kind| IntegerWidth::of(kind).is_some())
                        .ok_or_else(|| invalid(*operator_span))?;
                    self.check_slot(*slot, kind, span)?;
                    let rhs = if crate::value::fixed_integer::is_shift(*operator) {
                        ValueType::Integer
                    } else {
                        kind
                    };
                    self.check_expression(value, Some(rhs), span, call_arities)?;
                    Some(value)
                }
                ProgramOp::RepeatInit {
                    count,
                    count_slot,
                    index_slot,
                } => {
                    if count_slot == index_slot {
                        return Err(invalid(span));
                    }
                    self.check_slot(*count_slot, ValueType::Integer, span)?;
                    self.check_slot(*index_slot, ValueType::Integer, span)?;
                    self.check_expression(count, Some(ValueType::Integer), span, call_arities)?;
                    Some(count)
                }
                ProgramOp::RepeatGuard {
                    count_slot,
                    index_slot,
                    target,
                } => {
                    if count_slot == index_slot || *target > len {
                        return Err(invalid(span));
                    }
                    self.check_slot(*count_slot, ValueType::Integer, span)?;
                    self.check_slot(*index_slot, ValueType::Integer, span)?;
                    None
                }
                ProgramOp::RepeatNext { index_slot } => {
                    self.check_slot(*index_slot, ValueType::Integer, span)?;
                    None
                }
                ProgramOp::JumpIfFalse { condition, target } => {
                    self.check_expression(condition, Some(ValueType::Boolean), span, call_arities)?;
                    if *target > len {
                        return Err(invalid(span));
                    }
                    Some(condition)
                }
                ProgramOp::Dispatch {
                    subject,
                    cases,
                    otherwise,
                    text_costs,
                } => {
                    self.check_expression(subject, None, span, call_arities)?;
                    let valid_subject = match subject.registers[subject.root] {
                        ValueType::Boolean => matches!(cases.as_slice(), [(0, _)]),
                        ValueType::Integer => cases.len() <= crate::types::MAX_VARIANT_CASES,
                        _ => false,
                    };
                    if subject.result_width != 1
                        || !valid_subject
                        || text_costs.as_ref().is_some_and(|costs| {
                            subject.registers[subject.root] != ValueType::Integer
                                || costs.len() != cases.len()
                                || costs.iter().any(|&cost| cost == 0 || cost > 1025)
                        })
                        || *otherwise > len
                        || *otherwise <= pc
                        || cases
                            .iter()
                            .any(|&(_, target)| target <= pc || target > len)
                        || cases
                            .iter()
                            .enumerate()
                            .any(|(i, &(key, _))| cases[..i].iter().any(|&(seen, _)| key == seen))
                    {
                        return Err(invalid(span));
                    }
                    Some(subject)
                }
                ProgramOp::Assert { condition }
                    if function && self.bounded && self.profile == NativeProfile::Scalar =>
                {
                    self.check_expression(condition, Some(ValueType::Boolean), span, call_arities)?;
                    Some(condition)
                }
                ProgramOp::Assert { .. } => return Err(invalid(span)),
                ProgramOp::Jump { target } => {
                    if *target > len {
                        return Err(invalid(span));
                    }
                    None
                }
                ProgramOp::LoopControl { target, retire } => {
                    if *target > len {
                        return Err(invalid(span));
                    }
                    self.check_retirement(retire, span)?;
                    None
                }
                ProgramOp::Retire { slots } => {
                    self.check_retirement(slots, span)?;
                    None
                }
                ProgramOp::PrintValue { value } => {
                    self.check_expression(value, None, span, call_arities)?;
                    Some(value)
                }
                ProgramOp::PrintLiteral { text } => {
                    literal_bytes = literal_bytes
                        .checked_add(text.len())
                        .ok_or_else(|| invalid(span))?;
                    if literal_bytes > MAX_LITERAL_BYTES {
                        return Err(invalid(span));
                    }
                    let text = std::str::from_utf8(text).map_err(|_| invalid(span))?;
                    if self.profile == NativeProfile::Firmware {
                        uefi_literal(text, span)?;
                    }
                    None
                }
                ProgramOp::NativeStatement(_) if function => None,
                ProgramOp::Evaluate { value } if function && value.result_width == 1 => {
                    let expected =
                        (self.profile == NativeProfile::Scalar).then_some(ValueType::Integer);
                    self.check_expression(value, expected, span, call_arities)?;
                    Some(value)
                }
                ProgramOp::NativeStatement(_) | ProgramOp::Evaluate { .. } => {
                    return Err(invalid(span));
                }
            };
            if let Some(value) = expression {
                total_nodes = total_nodes
                    .checked_add(value.registers.len())
                    .ok_or_else(|| invalid(span))?;
                if total_nodes > MAX_EXPRESSION_NODES {
                    return Err(invalid(span));
                }
            }
        }

        // The definite-slot dataflow performs bounded CFG reachability,
        // intersects all predecessors, and rejects reads that can bypass a
        // Store/RepeatInit or follow binding retirement.
        self.verify_definite_slots()?;
        Ok(())
    }
}

fn unsupported_function(span: Span) -> Diagnostic {
    invalid(span).with_help(
        "use one pure integer function with required integer parameters, scalar locals, forward conditionals and integer returns",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compile, diagnostics::DiagnosticKind};

    fn program(source: &str) -> ScalarProgramIr {
        let resolved = compile(source).unwrap();
        crate::native_preflight::inspect(&resolved).unwrap();
        ScalarProgramIr::lower(&resolved).unwrap()
    }

    fn function_ir(source: &str) -> ScalarProgramIr {
        ScalarProgramIr::lower_integer_function(&compile(source).unwrap(), 6).unwrap()
    }

    #[test]
    fn dispatch_rejects_repeated_keys_bad_fallback_and_backward_arm() {
        let source =
            "match on 7 { case 3 { print(3); } case 7 { print(7); } case _ { print(0); } }";
        for defect in 0..4 {
            let mut ir = program(source);
            let len = ir.steps.len();
            let ProgramOp::Dispatch {
                cases, otherwise, ..
            } = &mut ir.steps[0].kind
            else {
                panic!("integer match did not lower to dispatch");
            };
            match defect {
                0 => cases[1].0 = cases[0].0,
                1 => *otherwise = len + 1,
                2 => cases[0].1 = 0,
                _ => cases.resize(crate::types::MAX_VARIANT_CASES + 1, (90, 1)),
            }
            assert_eq!(
                ir.verify().unwrap_err().kind,
                DiagnosticKind::NativeUnsupported
            );
        }
    }

    #[test]
    fn dispatch_checks_initialization_along_every_incoming_edge() {
        let source = "match on 7 { case 3 { print(3); } case 7 { print(7); } case _ { print(0); } } bind value = 8; print(value);";
        let mut ir = program(source);
        let read = ir.steps.len() - 1;
        let ProgramOp::Dispatch { cases, .. } = &mut ir.steps[0].kind else {
            panic!("integer match did not lower to dispatch");
        };
        // A single non-first comparison edge now bypasses the store.
        cases[1].1 = read;
        assert_eq!(
            ir.verify().unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }

    #[test]
    fn bounded_function_ir_accepts_cycles_only_in_explicit_mode() {
        let source = "pure funcra f(n: integer) -> integer {
            var i = n; while i > 0 { i -= 1; } return i;
        }";
        let resolved = compile(source).unwrap();
        assert!(ScalarProgramIr::lower_integer_function(&resolved, 16).is_err());
        let mut ir = ScalarProgramIr::lower_bounded_integer_function(&resolved, 16).unwrap();
        assert!(ir.is_bounded());
        assert!(ir.verify().is_ok());
        ir.bounded = false;
        assert!(ir.verify().is_err());
    }

    #[test]
    fn zero_argument_function_is_not_a_script_and_cannot_fall_through() {
        let ir = function_ir("pure funcra answer() -> integer { return 42; }");
        assert!(ir.is_function());
        assert_eq!(ir.parameters(), 0);
        assert!(ir.integer_kernel().is_err());
        let mut malformed = ir.clone();
        let end = malformed.steps.len();
        malformed.steps[0].kind = ProgramOp::Jump { target: end };
        assert!(malformed.verify().is_err());
        let mut script = ir;
        script.function_parameters = None;
        assert!(script.verify().is_err());
    }

    #[test]
    fn verifier_rejects_spans_outside_the_enclosing_statement() {
        let source = "// नमस्ते 🌏\r\nvar n = 4; n += 2; print(n);";
        let ir = program(source);

        let mut malformed = ir.clone();
        let ProgramOp::Store { value, .. } = &mut malformed.steps[0].kind else {
            unreachable!()
        };
        let outside = Span::new(0, 2);
        value.steps[0].span = outside;
        assert_eq!(malformed.verify().unwrap_err().span, outside);

        let mut malformed = ir;
        let ProgramOp::Update { operator_span, .. } = &mut malformed.steps[1].kind else {
            unreachable!()
        };
        let outside = Span::new(source.len(), source.len() + 1);
        *operator_span = outside;
        assert_eq!(malformed.verify().unwrap_err().span, outside);
    }

    #[test]
    fn function_verifier_requires_typed_returns_and_forbids_fallthrough() {
        let source = "pure funcra choose(x: integer) -> integer {
            if x < 0 { return x; } return 0;
        }";
        let ir = function_ir(source);
        let mut malformed = ir.clone();
        let conditional = malformed
            .steps
            .iter_mut()
            .find(|step| matches!(step.kind, ProgramOp::JumpIfFalse { .. }))
            .unwrap();
        let ProgramOp::JumpIfFalse { target, .. } = &mut conditional.kind else {
            unreachable!()
        };
        *target = ir.steps.len();
        assert!(malformed.verify().is_err());
        *malformed
            .steps
            .iter_mut()
            .find_map(|step| match &mut step.kind {
                ProgramOp::JumpIfFalse { target, .. } => Some(target),
                _ => None,
            })
            .unwrap() = 0;
        assert!(malformed.verify().is_err());

        let mut malformed = ir;
        let ProgramOp::JumpIfFalse { condition, .. } = &malformed.steps[0].kind else {
            unreachable!()
        };
        let condition = condition.clone();
        malformed.steps[1].kind = ProgramOp::Return { value: condition };
        assert!(malformed.verify().is_err());
    }

    #[test]
    fn function_verifier_requires_local_initialization_and_protects_parameters() {
        let source = "pure funcra f(x: integer) -> integer { bind local = x; return local; }";
        let ir = function_ir(source);
        let mut malformed = ir.clone();
        malformed.steps[0].kind = ProgramOp::Jump { target: 1 };
        assert!(malformed.verify().is_err());

        let mut malformed = ir;
        let ProgramOp::Store { slot, .. } = &mut malformed.steps[0].kind else {
            unreachable!()
        };
        *slot = 0;
        assert!(malformed.verify().is_err());
        let ProgramOp::Store { slot, .. } = &mut malformed.steps[0].kind else {
            unreachable!()
        };
        *slot = usize::MAX;
        assert!(malformed.verify().is_err());
    }

    #[test]
    fn deterministic_control_flow_and_utf8_literals() {
        let source =
            "var n=0; while n<3 { n+=1; if n==2 { continue; } print(n); } print(\"नमस्ते\");";
        let a = program(source);
        assert_eq!(a, program(source));
        assert!(a
            .steps
            .iter()
            .any(|step| matches!(step.kind, ProgramOp::JumpIfFalse { .. })));
        assert!(a
            .steps
            .iter()
            .any(|step| matches!(step.kind, ProgramOp::LoopControl { .. })));
        assert!(a.steps.iter().any(|step| matches!(
            &step.kind,
            ProgramOp::PrintLiteral { text } if text == "नमस्ते".as_bytes()
        )));
        a.verify().unwrap();
    }

    #[test]
    fn counted_repeat_and_scope_retirement_keep_explicit_charges() {
        let ir = program("repeat 4 as i { bind copy=i; print(copy); }");
        assert!(ir
            .steps
            .iter()
            .any(|step| matches!(step.kind, ProgramOp::RepeatGuard { .. })));
        assert!(ir
            .steps
            .iter()
            .any(|step| matches!(step.kind, ProgramOp::RepeatNext { .. })));
        assert!(ir
            .steps
            .iter()
            .any(|step| { matches!(step.kind, ProgramOp::Retire { .. }) && !step.charge_work }));
        assert!(ir
            .steps
            .iter()
            .all(|step| { step.charge_work == !matches!(step.kind, ProgramOp::Retire { .. }) }));
    }

    #[test]
    fn corrupt_branch_and_retirement_slots_fail_without_panicking() {
        let mut ir = program("var i=0; while i<2 { bind j=i; i+=1; }");
        let count = ir.steps.len();
        for step in &mut ir.steps {
            if let ProgramOp::JumpIfFalse { target, .. } = &mut step.kind {
                *target = count + 1;
                break;
            }
        }
        assert_eq!(
            ir.verify().unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );

        let mut ir = program("{ bind x=1; }");
        for step in &mut ir.steps {
            if let ProgramOp::Retire { slots } = &mut step.kind {
                slots.push(usize::MAX);
            }
        }
        assert_eq!(
            ir.verify().unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );

        let mut ir = program("print(1);");
        ir.steps[0].charge_work = false;
        assert_eq!(
            ir.verify().unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }

    #[test]
    fn aggregate_retirement_requires_every_lane_on_each_control_flow_edge() {
        let source = "
            pure funcra entry(n: integer) -> integer {
                { bind table = [array: 11, 22]; bind unused = table[0]; }
                repeat n as i {
                    bind table = [array: 33, 44];
                    if n > 0 { break; }
                }
                return 0;
            }";
        let resolved = crate::compile(source).unwrap();
        let intact = ScalarProgramIr::lower_bounded_integer_function(&resolved, 16).unwrap();
        intact.verify().unwrap();

        for loop_edge in [false, true] {
            for omit_first in [false, true] {
                let mut ir = intact.clone();
                let span = ir
                    .steps
                    .iter_mut()
                    .find_map(|step| {
                        let slots = match &mut step.kind {
                            ProgramOp::Retire { slots } if !loop_edge => slots,
                            ProgramOp::LoopControl { retire, .. } if loop_edge => retire,
                            _ => return None,
                        };
                        let head = slots
                            .iter()
                            .copied()
                            .find(|&lane| ir.slot_widths[lane] > 1)?;
                        let omitted = head + usize::from(!omit_first);
                        assert!(slots.contains(&omitted));
                        slots.retain(|&lane| lane != omitted);
                        Some(step.span)
                    })
                    .expect("aggregate retirement in the selected lowering path");
                let error = ir.verify().unwrap_err();
                assert_eq!(error.kind, DiagnosticKind::NativeUnsupported);
                assert_eq!(error.span, span);
            }
        }
    }

    #[test]
    fn repeat_count_and_index_cannot_share_a_slot() {
        let intact = program("repeat 2 as i { print(i); }");
        for corrupt_guard in [false, true] {
            let mut ir = intact.clone();
            let span = ir
                .steps
                .iter_mut()
                .find_map(|step| {
                    let (count_slot, index_slot) = match &mut step.kind {
                        ProgramOp::RepeatInit {
                            count_slot,
                            index_slot,
                            ..
                        } if !corrupt_guard => (count_slot, index_slot),
                        ProgramOp::RepeatGuard {
                            count_slot,
                            index_slot,
                            ..
                        } if corrupt_guard => (count_slot, index_slot),
                        _ => return None,
                    };
                    *count_slot = *index_slot;
                    Some(step.span)
                })
                .unwrap();

            let diagnostic = ir.verify().unwrap_err();
            assert_eq!(diagnostic.kind, DiagnosticKind::NativeUnsupported);
            assert_eq!(diagnostic.span, span);
        }
    }

    #[test]
    fn rejects_corrupted_print_payload_and_expression_registers() {
        let mut ir = program("print(\"é\");");
        for step in &mut ir.steps {
            if let ProgramOp::PrintLiteral { text } = &mut step.kind {
                text[0] = 0xff;
            }
        }
        assert_eq!(
            ir.verify().unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );

        let mut ir = program("print(true and false);");
        if let ProgramOp::PrintValue { value } = &mut ir.steps[0].kind {
            value.root = usize::MAX;
        }
        assert_eq!(
            ir.verify().unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }

    #[test]
    fn matches_supported_scalar_program_families() {
        for source in [
            "",
            "print(1+2*3);",
            "print(true == false);",
            "print(false and (1/0 == 1));",
            "var sum=0; repeat 3 as i { sum+=i; } print(sum);",
            "var x=0; while x<2 { { bind y=x; print(y); } x+=1; }",
            "if true { print(\"नमस्ते\"); } else { print(3); }",
            "repeat 3 as i { if i == 1 { continue; } if i == 2 { break; } print(i); }",
        ] {
            let resolved = compile(source).unwrap();
            crate::native_preflight::inspect(&resolved).unwrap();
            ScalarProgramIr::lower(&resolved).unwrap();
        }
    }
}
