//! Shared, target-neutral preflight for the experimental scalar code generator.
//!
//! This is deliberately not a native compiler or a complete intermediate
//! representation. It validates the current resolver's immutable typed plan
//! without invoking a C compiler or creating artifacts, so subsequent native
//! backends can share exactly the same initial acceptance and resource gate.

use crate::{
    ast::{ExpressionKind, OutputTarget},
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    resolver::{ResolvedArgument, ResolvedProgram, ResolvedStatement},
    value::ValueType,
};

const MAX_SCALAR_SLOTS: usize = 256;
const MAX_OPERATIONS: usize = 4096;
const MAX_EXPRESSION_NODES: usize = 1024;
const MAX_TOTAL_EXPRESSION_NODES: usize = 16384;
const MAX_LITERAL_BYTES: usize = 65536;
const MAX_OUTPUT_ARGUMENTS: usize = 16384;

/// Backend workspace requirements after checking the exact supported subset.
/// These are logical counts, not a process-heap allocation bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScalarRequirements {
    pub(crate) slot_count: usize,
    pub(crate) temporary_count: usize,
}

fn unsupported(span: Span) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::NativeUnsupported,
        span,
        "program exceeds the experimental scalar C11 subset or its resource limits",
    )
    .with_help(
        "use scalar integer/boolean expressions and scalar or literal stdout arguments; see docs/proposals/0035-native-scalar-c11.md",
    )
}

fn verify_plan_shape(program: &ResolvedProgram) -> Result<(), Diagnostic> {
    let slot_count = program.binding_count();
    let operation_count = program.statements.len();
    for operation in &program.statements {
        if operation.span.start > operation.span.end {
            return Err(unsupported(operation.span));
        }
        let valid = match &operation.kind {
            ResolvedStatement::Store { slot, .. }
            | ResolvedStatement::Update { slot, .. }
            | ResolvedStatement::TupleSet { slot, .. } => *slot < slot_count,
            ResolvedStatement::RepeatInit {
                count_slot,
                index_slot,
                ..
            } => count_slot != index_slot && *count_slot < slot_count && *index_slot < slot_count,
            ResolvedStatement::RepeatGuard {
                count_slot,
                index_slot,
                target,
            } => {
                count_slot != index_slot
                    && *count_slot < slot_count
                    && *index_slot < slot_count
                    && *target <= operation_count
            }
            ResolvedStatement::RepeatNext { index_slot } => *index_slot < slot_count,
            ResolvedStatement::JumpIfFalse { target, .. } | ResolvedStatement::Jump { target } => {
                *target <= operation_count
            }
            ResolvedStatement::LoopControl { target, retire } => {
                *target <= operation_count && retire.iter().all(|slot| *slot < slot_count)
            }
            ResolvedStatement::Retire { slots } => slots.iter().all(|slot| *slot < slot_count),
            _ => true,
        };
        if !valid {
            return Err(unsupported(operation.span));
        }
    }
    Ok(())
}

/// A resolved expression is an immutable postorder tree. The native backend
/// must not trust a plan whose scalar types, indices or side tables disagree.
/// This is a defensive verifier for an already type-checked plan, not a second
/// source-language resolver.
fn operand_type(types: &[ValueType], child: usize, span: Span) -> Result<ValueType, Diagnostic> {
    types.get(child).copied().ok_or_else(|| unsupported(span))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScalarBackend {
    BindingElf64,
    C11,
}

fn verify_expression_shape(
    expression: &crate::resolver::ResolvedExpression,
    binding_types: &[crate::types::SourceType],
    backend: ScalarBackend,
) -> Result<(), Diagnostic> {
    let nodes = expression.syntax.nodes();
    if nodes.len() > MAX_EXPRESSION_NODES
        || expression.syntax.root() >= nodes.len()
        || expression.slots.len() != nodes.len()
        || expression.types.len() != nodes.len()
        || expression.calls.len() != nodes.len()
    {
        return Err(unsupported(Span::default()));
    }

    let mut inferred = Vec::with_capacity(nodes.len());
    for (index, node) in nodes.iter().enumerate() {
        if node.span.start > node.span.end
            || expression.calls[index].is_some()
            || (!matches!(node.kind, ExpressionKind::Name(_)) && expression.slots[index].is_some())
        {
            return Err(unsupported(node.span));
        }
        let kind = match &node.kind {
            ExpressionKind::Conditional {
                branches,
                otherwise,
            } => {
                if backend == ScalarBackend::BindingElf64 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::NativeUnsupported,
                        node.span,
                        "conditional expressions are not supported by the binding-only ELF64 emitter",
                    ));
                }
                let result = operand_type(&inferred, *otherwise, node.span)?;
                if branches.is_empty() {
                    return Err(unsupported(node.span));
                }
                for branch in branches {
                    if operand_type(&inferred, branch.condition, node.span)? != ValueType::Boolean
                        || operand_type(&inferred, branch.result, node.span)? != result
                    {
                        return Err(unsupported(node.span));
                    }
                }
                result
            }
            ExpressionKind::Integer(_) => ValueType::Integer,
            ExpressionKind::Boolean(_) => ValueType::Boolean,
            ExpressionKind::Name(_) => {
                let slot = expression.slots[index].ok_or_else(|| unsupported(node.span))?;
                binding_types
                    .get(slot)
                    .and_then(|kind| kind.as_primitive())
                    .ok_or_else(|| unsupported(node.span))?
            }
            ExpressionKind::Group { expression: child } => {
                operand_type(&inferred, *child, node.span)?
            }
            ExpressionKind::Negate {
                operand,
                operator_span,
            }
            | ExpressionKind::BitNot {
                operand,
                operator_span,
            } => {
                if operator_span.start > operator_span.end
                    || operand_type(&inferred, *operand, node.span)? != ValueType::Integer
                {
                    return Err(unsupported(node.span));
                }
                ValueType::Integer
            }
            ExpressionKind::Not {
                operand,
                operator_span,
            } => {
                if operator_span.start > operator_span.end
                    || operand_type(&inferred, *operand, node.span)? != ValueType::Boolean
                {
                    return Err(unsupported(node.span));
                }
                ValueType::Boolean
            }
            ExpressionKind::Logical {
                left,
                right,
                operator_span,
                ..
            } => {
                if operator_span.start > operator_span.end
                    || operand_type(&inferred, *left, node.span)? != ValueType::Boolean
                    || operand_type(&inferred, *right, node.span)? != ValueType::Boolean
                {
                    return Err(unsupported(node.span));
                }
                ValueType::Boolean
            }
            ExpressionKind::Binary {
                left,
                right,
                operator,
                operator_span,
            } => {
                if operator_span.start > operator_span.end {
                    return Err(unsupported(node.span));
                }
                let left_kind = operand_type(&inferred, *left, node.span)?;
                let right_kind = operand_type(&inferred, *right, node.span)?;
                if left_kind != right_kind
                    || (!matches!(
                        operator,
                        crate::ast::BinaryOperator::Equal | crate::ast::BinaryOperator::NotEqual
                    ) && left_kind != ValueType::Integer)
                {
                    return Err(unsupported(node.span));
                }
                if operator.is_comparison() {
                    ValueType::Boolean
                } else {
                    ValueType::Integer
                }
            }
            _ => return Err(unsupported(node.span)),
        };
        if expression.types[index] != kind.id() {
            return Err(unsupported(node.span));
        }
        inferred.push(kind);
    }
    if inferred.get(expression.syntax.root()).copied() != expression.kind.as_primitive() {
        return Err(unsupported(Span::default()));
    }
    Ok(())
}

/// The resolver already checked statements, but a native backend must reject
/// corrupted expression-to-slot and guard types before producing any output.
fn verify_operation_types(program: &ResolvedProgram) -> Result<(), Diagnostic> {
    let slots = program.binding_types();
    for operation in &program.statements {
        let valid = match &operation.kind {
            ResolvedStatement::Store { slot, value } => slots.get(*slot) == Some(&value.kind),
            ResolvedStatement::Update {
                slot,
                value,
                operator,
                operator_span,
            } => {
                slots
                    .get(*slot)
                    .is_some_and(|kind| kind == &ValueType::Integer)
                    && value.kind == ValueType::Integer
                    && !operator.is_comparison()
                    && operator_span.start <= operator_span.end
            }
            ResolvedStatement::RepeatInit {
                count,
                count_slot,
                index_slot,
            } => {
                count.kind == ValueType::Integer
                    && slots
                        .get(*count_slot)
                        .is_some_and(|kind| kind == &ValueType::Integer)
                    && slots
                        .get(*index_slot)
                        .is_some_and(|kind| kind == &ValueType::Integer)
            }
            ResolvedStatement::RepeatGuard {
                count_slot,
                index_slot,
                ..
            } => {
                slots
                    .get(*count_slot)
                    .is_some_and(|kind| kind == &ValueType::Integer)
                    && slots
                        .get(*index_slot)
                        .is_some_and(|kind| kind == &ValueType::Integer)
            }
            ResolvedStatement::RepeatNext { index_slot } => slots
                .get(*index_slot)
                .is_some_and(|kind| kind == &ValueType::Integer),
            ResolvedStatement::JumpIfFalse { condition, .. }
            | ResolvedStatement::Assert { condition, .. } => condition.kind == ValueType::Boolean,
            ResolvedStatement::MatchLiteral { value, .. } => value.kind == ValueType::Integer,
            ResolvedStatement::Match { value, .. } => value.kind == ValueType::Boolean,
            _ => true,
        };
        if !valid {
            return Err(unsupported(operation.span));
        }
    }
    Ok(())
}

/// Reject unsupported constructs and bound native scalar workspace BEFORE
/// generating any code. This consumes only the current typed resolver plan:
/// no separate lexer, parser, type checker, loader or runtime evaluation.
pub(crate) fn inspect(program: &ResolvedProgram) -> Result<ScalarRequirements, Diagnostic> {
    inspect_for(program, ScalarBackend::BindingElf64)
}

pub(crate) fn inspect_c11(program: &ResolvedProgram) -> Result<ScalarRequirements, Diagnostic> {
    inspect_for(program, ScalarBackend::C11)
}

fn inspect_for(
    program: &ResolvedProgram,
    backend: ScalarBackend,
) -> Result<ScalarRequirements, Diagnostic> {
    if !program.functions.is_empty()
        || program.binding_count() > MAX_SCALAR_SLOTS
        || program.statements.len() > MAX_OPERATIONS
        || program.binding_types().iter().any(|kind| {
            !matches!(
                kind.as_primitive(),
                Some(ValueType::Integer | ValueType::Boolean)
            )
        })
    {
        return Err(unsupported(Span::default()));
    }

    verify_plan_shape(program)?;
    verify_operation_types(program)?;

    let mut temporary_count = 1usize;
    let mut expression_nodes = 0usize;
    let mut literal_bytes = 0usize;
    let mut output_arguments = 0usize;
    let mut inspect_expression =
        |expression: &crate::resolver::ResolvedExpression, span: Span| -> Result<(), Diagnostic> {
            verify_expression_shape(expression, program.binding_types(), backend)?;
            if !matches!(
                expression.kind.as_primitive(),
                Some(ValueType::Integer | ValueType::Boolean)
            ) {
                return Err(unsupported(span));
            }
            let count = expression.syntax.nodes().len();
            temporary_count = temporary_count.max(count);
            expression_nodes = expression_nodes
                .checked_add(count)
                .filter(|&total| total <= MAX_TOTAL_EXPRESSION_NODES)
                .ok_or_else(|| unsupported(span))?;
            Ok(())
        };
    for operation in &program.statements {
        let span = operation.span;
        match &operation.kind {
            ResolvedStatement::Store { value, .. }
            | ResolvedStatement::Update { value, .. }
            | ResolvedStatement::RepeatInit { count: value, .. }
            | ResolvedStatement::JumpIfFalse {
                condition: value, ..
            } => {
                inspect_expression(value, span)?;
            }
            ResolvedStatement::Assert {
                condition,
                message: None,
            } if backend == ScalarBackend::C11 => inspect_expression(condition, span)?,
            ResolvedStatement::MatchLiteral { value, .. } if backend == ScalarBackend::C11 => {
                inspect_expression(value, span)?;
            }
            ResolvedStatement::Match { value, .. } if backend == ScalarBackend::C11 => {
                inspect_expression(value, span)?;
            }
            ResolvedStatement::Output {
                arguments,
                target: OutputTarget::Stdout,
                newline,
            } if backend == ScalarBackend::C11 || (*newline && arguments.len() == 1) => {
                // Empty string arguments emit no payload but still have a
                // separator and C source cost. Bound them independently.
                output_arguments = output_arguments
                    .checked_add(arguments.len())
                    .filter(|&total| total <= MAX_OUTPUT_ARGUMENTS)
                    .ok_or_else(|| unsupported(span))?;
                for argument in arguments {
                    match argument {
                        ResolvedArgument::Expression(value) => inspect_expression(value, span)?,
                        ResolvedArgument::String(value) => {
                            literal_bytes = literal_bytes
                                .checked_add(value.len())
                                .filter(|&total| total <= MAX_LITERAL_BYTES)
                                .ok_or_else(|| unsupported(span))?;
                        }
                    }
                }
            }
            ResolvedStatement::Jump { .. }
            | ResolvedStatement::LoopControl { .. }
            | ResolvedStatement::Retire { .. }
            | ResolvedStatement::RepeatGuard { .. }
            | ResolvedStatement::RepeatNext { .. } => {}
            _ => return Err(unsupported(span)),
        }
    }
    Ok(ScalarRequirements {
        slot_count: program.binding_count().max(1),
        temporary_count,
    })
}

#[cfg(test)]
mod tests {
    use super::inspect;
    use crate::{
        compile,
        diagnostics::{DiagnosticKind, Span},
    };

    #[test]
    fn counts_scalar_storage_and_utf8_literals_without_execution() {
        let program = compile("var count=7; print(count+1); print(\"é\");").unwrap();
        let requirements = inspect(&program).unwrap();
        assert_eq!(requirements.slot_count, 1);
        assert_eq!(requirements.temporary_count, 3);
    }

    #[test]
    fn rejects_unsupported_values_and_output_before_emission() {
        for source in [
            "print(1.5);",
            "print();",
            "eprint(1);",
            "write(1);",
            "print(1, 2);",
        ] {
            let program = compile(source).unwrap();
            let diagnostic = inspect(&program).unwrap_err();
            assert_eq!(
                diagnostic.kind,
                DiagnosticKind::NativeUnsupported,
                "{source}"
            );
        }
    }

    #[test]
    fn c11_output_caps_count_later_expressions_and_empty_arguments() {
        use super::{inspect_c11, MAX_OUTPUT_ARGUMENTS};
        let source = format!("print(1,\"{}\"); print(\"\",\"x\");", "a".repeat(65536));
        let program = compile(&source).unwrap();
        assert_eq!(
            inspect_c11(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );

        let prefix = "\"\",".repeat(MAX_OUTPUT_ARGUMENTS / 2 - 1);
        let program = compile(&format!("write({prefix}\"\"); write({prefix}\"\");")).unwrap();
        assert!(inspect_c11(&program).is_ok());

        let program = compile(&format!("write({prefix}\"\"); write({prefix}\"\",\"\");")).unwrap();
        assert_eq!(
            inspect_c11(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );

        let program = compile("print(true, \"text\", 1 + 2 * 3);").unwrap();
        assert_eq!(inspect_c11(&program).unwrap().temporary_count, 5);
        assert_eq!(
            inspect(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }

    #[test]
    fn rejects_malformed_c11_control_flow_before_emitting_c() {
        let source =
            "match on 1 { case 1 { print(1); } case 2 { print(2); } case _ { print(3); } }";
        for duplicate in [false, true] {
            let mut program = compile(source).unwrap();
            let bad_target = program.statements.len() + 1;
            let crate::resolver::ResolvedStatement::MatchLiteral {
                cases, otherwise, ..
            } = &mut program.statements[0].kind
            else {
                panic!("expected literal dispatch");
            };
            if duplicate {
                cases[1].0 = cases[0].0.clone();
            } else {
                *otherwise = bad_target;
            }
            assert_eq!(
                crate::c_backend::emit_program(&program).unwrap_err().kind,
                DiagnosticKind::NativeUnsupported,
            );
        }

        let mut program = compile("assert(1 < 2);").unwrap();
        let crate::resolver::ResolvedStatement::Assert { condition, .. } =
            &mut program.statements[0].kind
        else {
            panic!("expected assertion");
        };
        condition.kind = crate::value::ValueType::Integer.into();
        assert_eq!(
            crate::c_backend::emit_program(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported,
        );
    }

    #[test]
    fn boolean_dispatch_rejects_corrupt_arity_and_targets() {
        let source = "match on true { case false { print(0); } case true { print(1); } }";
        for corruption in 0..3 {
            let mut program = compile(source).unwrap();
            let Span { start, end } = program.statements[0].span;
            let bad_target = program.statements.len() + 1;
            let crate::resolver::ResolvedStatement::Match { dispatch, .. } =
                &mut program.statements[0].kind
            else {
                panic!("expected boolean dispatch");
            };
            match corruption {
                0 => *dispatch = Box::new([]),
                1 => dispatch[0].instruction = bad_target,
                _ => dispatch[1].instruction = 0,
            }
            let error = crate::c_backend::emit_program(&program).unwrap_err();
            assert_eq!(error.kind, DiagnosticKind::NativeUnsupported);
            assert_eq!(error.span, Span::new(start, end));
        }
    }

    #[test]
    fn corrupted_jump_and_store_slots_fail_before_c_emission() {
        use crate::resolver::ResolvedStatement;

        let mut program = compile("var count=0; while(count<2) { count+=1; }").unwrap();
        let beyond_end = program.statements.len() + 1;
        let jump = program
            .statements
            .iter_mut()
            .find(|operation| matches!(operation.kind, ResolvedStatement::Jump { .. }))
            .expect("while loop must contain a jump");
        if let ResolvedStatement::Jump { target } = &mut jump.kind {
            *target = beyond_end;
        }
        assert_eq!(
            inspect(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
        assert_eq!(
            crate::c_backend::emit_program(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );

        let mut program = compile("bind count=1; print(count);").unwrap();
        let out_of_bounds = program.binding_count();
        let store = program
            .statements
            .iter_mut()
            .find(|operation| matches!(operation.kind, ResolvedStatement::Store { .. }))
            .expect("binding must be stored");
        if let ResolvedStatement::Store { slot, .. } = &mut store.kind {
            *slot = out_of_bounds;
        }
        assert_eq!(
            inspect(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }

    #[test]
    fn corrupted_repeat_slot_aliases_fail_before_c_emission() {
        use crate::resolver::ResolvedStatement;

        let source = "repeat 2 as i { print(i); }";
        for corrupt_guard in [false, true] {
            let mut program = compile(source).unwrap();
            let span = program
                .statements
                .iter_mut()
                .find_map(|operation| {
                    let (count_slot, index_slot) = match &mut operation.kind {
                        ResolvedStatement::RepeatInit {
                            count_slot,
                            index_slot,
                            ..
                        } if !corrupt_guard => (count_slot, index_slot),
                        ResolvedStatement::RepeatGuard {
                            count_slot,
                            index_slot,
                            ..
                        } if corrupt_guard => (count_slot, index_slot),
                        _ => return None,
                    };
                    *count_slot = *index_slot;
                    Some(operation.span)
                })
                .unwrap();

            let diagnostic = inspect(&program).unwrap_err();
            assert_eq!(diagnostic.kind, DiagnosticKind::NativeUnsupported);
            assert_eq!(diagnostic.span, span);
            assert_eq!(
                crate::c_backend::emit_program(&program).unwrap_err(),
                diagnostic
            );
        }
    }

    #[test]
    fn corrupted_expression_references_fail_before_c_emission() {
        use crate::{
            ast::ExpressionKind,
            resolver::{ResolvedArgument, ResolvedStatement},
        };

        let mut program = compile("bind count=1; print(count);").unwrap();
        let invalid_slot = program.binding_count();
        for operation in &mut program.statements {
            if let ResolvedStatement::Output { arguments, .. } = &mut operation.kind {
                if let ResolvedArgument::Expression(expression) = &mut arguments[0] {
                    let name = expression
                        .syntax
                        .nodes()
                        .iter()
                        .position(|node| matches!(node.kind, ExpressionKind::Name(_)))
                        .expect("output reads a binding");
                    expression.slots[name] = Some(invalid_slot);
                }
            }
        }
        assert_eq!(
            crate::c_backend::emit_program(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );

        let mut program = compile("print(1+2);").unwrap();
        for operation in &mut program.statements {
            if let ResolvedStatement::Output { arguments, .. } = &mut operation.kind {
                if let ResolvedArgument::Expression(expression) = &mut arguments[0] {
                    let bad_index = expression.syntax.nodes().len();
                    let binary = expression
                        .syntax
                        .nodes
                        .iter_mut()
                        .find(|node| matches!(node.kind, ExpressionKind::Binary { .. }))
                        .expect("output has a binary expression");
                    if let ExpressionKind::Binary { left, .. } = &mut binary.kind {
                        *left = bad_index;
                    }
                }
            }
        }
        assert_eq!(
            crate::c_backend::emit_program(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }

    #[test]
    fn corrupt_conditional_arms_are_rejected_before_c_emission() {
        use crate::{
            ast::ExpressionKind,
            resolver::{ResolvedArgument, ResolvedStatement},
        };

        for corruption in 0..4 {
            let mut program = compile("print(if true { 1 } else { 2 });").unwrap();
            let ResolvedStatement::Output { arguments, .. } = &mut program.statements[0].kind
            else {
                unreachable!("test requires an output statement")
            };
            let ResolvedArgument::Expression(expression) = &mut arguments[0] else {
                unreachable!("test requires an expression argument")
            };
            let root = expression.syntax.root();
            let span = expression.syntax.nodes()[root].span;
            let ExpressionKind::Conditional {
                branches,
                otherwise,
            } = &mut expression.syntax.nodes[root].kind
            else {
                unreachable!("test requires a conditional root")
            };
            match corruption {
                0 => branches[0].condition = branches[0].result,
                1 => branches[0].result = branches[0].condition,
                2 => *otherwise = root,
                _ => branches.clear(),
            }
            let error = crate::c_backend::emit_program(&program).unwrap_err();
            assert_eq!(error.kind, DiagnosticKind::NativeUnsupported);
            assert_eq!(error.span, span);
        }
    }

    #[test]
    fn corrupted_expression_type_metadata_is_rejected_before_emission() {
        use crate::{
            resolver::{ResolvedArgument, ResolvedStatement},
            value::ValueType,
        };

        for corruption in 0..6 {
            let mut program = compile("bind value=1; print(value + 2);").unwrap();
            let expression = program
                .statements
                .iter_mut()
                .find_map(|operation| match &mut operation.kind {
                    ResolvedStatement::Output { arguments, .. } => match &mut arguments[0] {
                        ResolvedArgument::Expression(value) => Some(value),
                        _ => None,
                    },
                    _ => None,
                })
                .unwrap();
            match corruption {
                0 => expression.kind = ValueType::Boolean.into(),
                1 => expression.types[0] = ValueType::Boolean.id(),
                2 => {
                    expression.slots.clear();
                }
                3 => {
                    expression.calls.pop();
                }
                4 => {
                    expression.syntax.root = expression.syntax.nodes().len();
                }
                5 => {
                    expression.slots[1] = Some(0);
                }
                _ => unreachable!(),
            }
            assert_eq!(
                crate::c_backend::emit_program(&program).unwrap_err().kind,
                DiagnosticKind::NativeUnsupported,
                "corruption {corruption}"
            );
        }
    }

    #[test]
    fn corrupted_scalar_statement_types_fail_closed() {
        use crate::{ast::BinaryOperator, resolver::ResolvedStatement, value::ValueType};

        let mut program = compile("var count=1; count+=2;").unwrap();
        for operation in &mut program.statements {
            if let ResolvedStatement::Update { operator, .. } = &mut operation.kind {
                *operator = BinaryOperator::Equal;
            }
        }
        assert_eq!(
            inspect(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );

        let mut program = compile("if true { print(1); }").unwrap();
        for operation in &mut program.statements {
            if let ResolvedStatement::JumpIfFalse { condition, .. } = &mut operation.kind {
                condition.kind = ValueType::Integer.into();
            }
        }
        assert_eq!(
            inspect(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );

        let mut program = compile("repeat 2 as index { print(index); }").unwrap();
        for operation in &mut program.statements {
            if let ResolvedStatement::RepeatInit { count, .. } = &mut operation.kind {
                count.kind = ValueType::Boolean.into();
            }
        }
        assert_eq!(
            inspect(&program).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }

    #[test]
    fn scalar_boolean_comparisons_and_short_circuit_remain_accepted() {
        for source in [
            "print(true == false);",
            "print(1 < 2);",
            "print(not false and (true or false));",
            "print(false and (1 / 0 == 1));",
            "print(4 & 3); print(5 >> 1);",
            "repeat 2 as i { print(i == 1); }",
        ] {
            let program = compile(source).unwrap();
            inspect(&program).unwrap();
            crate::c_backend::emit_program(&program).unwrap();
        }
    }

    #[test]
    fn scalar_only_entry_with_no_bindings_still_has_one_storage_slot() {
        let program = compile("print(true);").unwrap();
        let requirements = inspect(&program).unwrap();
        assert_eq!(requirements.slot_count, 1);
        assert_eq!(requirements.temporary_count, 1);
    }
}
