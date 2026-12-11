//! Test-only scalar IR execution oracle.
//!
//! Runs *lowered instructions* rather than the resolver or interpreter
//! state machine. Checked arithmetic and work-budget helpers are shared
//! intentionally so differential tests isolate control flow, metering,
//! output, source spans and storage semantics, not duplicate numeric rules.

use super::*;
use crate::{
    diagnostics::{DiagnosticKind, Span},
    evaluator,
    limits::{Budget, ExecutionOptions},
    value::Value,
};

fn register(values: &[Value], index: usize, span: Span) -> Result<Value, Diagnostic> {
    values.get(index).cloned().ok_or_else(|| invalid(span))
}

impl ScalarExpressionIr {
    fn execute(&self, storage: &[Value], budget: &mut Budget) -> Result<Value, Diagnostic> {
        self.verify()?;
        let mut values = vec![Value::Unit; self.registers.len()];
        let mut pc = 0;
        while pc < self.steps.len() {
            let instruction = &self.steps[pc];
            pc += 1;
            let span = instruction.span;
            match &instruction.kind {
                super::super::Operation::Work => budget.charge(1, span)?,
                super::super::Operation::Integer { dst, value } => {
                    values[*dst] = Value::Integer(*value);
                }
                super::super::Operation::Boolean { dst, value } => {
                    values[*dst] = Value::Boolean(*value);
                }
                super::super::Operation::Load { dst, slot } => {
                    values[*dst] = storage.get(*slot).cloned().ok_or_else(|| invalid(span))?;
                }
                super::super::Operation::Move { dst, src } => {
                    values[*dst] = register(&values, *src, span)?;
                }
                super::super::Operation::IntegerUtility {
                    dst,
                    src,
                    kind,
                    argument_span,
                    count,
                } => {
                    let value = register(&values, *src, span)?;
                    values[*dst] = if let Some((count, count_span)) = *count {
                        let count = register(&values, count, span)?;
                        crate::numeric::evaluate_with_spans(
                            kind.builtin(),
                            &[value, count],
                            budget,
                            span,
                            |index| {
                                if index == 0 {
                                    *argument_span
                                } else {
                                    count_span
                                }
                            },
                        )?
                    } else {
                        crate::numeric::evaluate_with_spans(
                            kind.builtin(),
                            &[value],
                            budget,
                            span,
                            |_| *argument_span,
                        )?
                    };
                }
                super::super::Operation::Unary { dst, src, op } => {
                    let input = register(&values, *src, span)?;
                    values[*dst] = match op {
                        super::super::Unary::Negate => {
                            let value = input.require_integer(span)?;
                            Value::Integer(value.checked_neg().ok_or_else(|| {
                                Diagnostic::new(
                                    DiagnosticKind::ArithmeticOverflow,
                                    span,
                                    "integer arithmetic overflow",
                                )
                                .with_help("each result must fit in a signed 64-bit integer")
                            })?)
                        }
                        super::super::Unary::BitNot => {
                            Value::Integer(!input.require_integer(span)?)
                        }
                        super::super::Unary::Not => Value::Boolean(!input.require_boolean(span)?),
                    };
                }
                super::super::Operation::Binary {
                    dst,
                    left,
                    right,
                    op,
                } => {
                    let left = register(&values, *left, span)?;
                    let right = register(&values, *right, span)?;
                    values[*dst] = evaluator::apply_binary(*op, &left, &right, span)?;
                }
                super::super::Operation::Index {
                    dst,
                    index,
                    elements,
                } => {
                    let index = register(&values, *index, span)?.require_integer(span)?;
                    let element = usize::try_from(index)
                        .ok()
                        .and_then(|index| elements.get(index))
                        .ok_or_else(|| {
                            Diagnostic::new(
                                DiagnosticKind::ArrayIndex,
                                span,
                                format!(
                                    "index {index} is outside fixed array length {}",
                                    elements.len()
                                ),
                            )
                        })?;
                    values[*dst] = register(&values, *element, span)?;
                }
                super::super::Operation::Branch {
                    condition,
                    when_true,
                    target,
                } => {
                    if register(&values, *condition, span)?.require_boolean(span)? == *when_true {
                        pc = *target;
                    }
                }
                super::super::Operation::Jump { target } => pc = *target,
                super::super::Operation::Call { .. }
                | super::super::Operation::Native { .. }
                | super::super::Operation::FixedIntrinsic { .. }
                | super::super::Operation::FixedCast { .. } => {
                    return Err(invalid(span));
                }
            }
        }
        register(&values, self.root, Span::default())
    }
}

impl ScalarProgramIr {
    /// Evaluates the private IR into one transactionally committed UTF-8
    /// stdout buffer, mirroring interpreter validation-before-write behavior.
    fn execute(&self, options: ExecutionOptions) -> Result<Vec<u8>, Diagnostic> {
        self.verify()?;
        if self.slots.len() > options.max_live_slots {
            return Err(Diagnostic::new(
                DiagnosticKind::CallLimit,
                Span::default(),
                format!("live binding slot limit of {} exceeded", options.max_live_slots),
            )
            .with_help(
                "check recursion and frame size, or raise --max-live-slots / ExecutionOptions.max_live_slots",
            ));
        }
        let mut budget =
            Budget::new(options.limits.max_steps).with_text_bytes(options.max_text_bytes);
        let mut storage = vec![Value::Unit; self.slots.len()];
        let mut output = Vec::new();
        let mut captured = 0usize;
        let mut prints = 0usize;
        let mut pc = 0usize;

        while pc < self.steps.len() {
            let instruction = &self.steps[pc];
            let span = instruction.span;
            if instruction.charge_work {
                budget.charge(1, span)?;
            }
            pc += 1;
            match &instruction.kind {
                ProgramOp::Return { .. }
                | ProgramOp::NativeStatement(_)
                | ProgramOp::Evaluate { .. } => return Err(invalid(span)),
                ProgramOp::Store { slot, value } => {
                    storage[*slot] = value.execute(&storage, &mut budget)?;
                }
                ProgramOp::Update {
                    slot,
                    operator,
                    operator_span,
                    value,
                } => {
                    let previous = storage[*slot].clone();
                    let next = value.execute(&storage, &mut budget)?;
                    storage[*slot] =
                        evaluator::apply_binary(*operator, &previous, &next, *operator_span)?;
                }
                ProgramOp::RepeatInit {
                    count,
                    count_slot,
                    index_slot,
                } => {
                    let count = count
                        .execute(&storage, &mut budget)?
                        .require_integer(span)?;
                    if count < 0 {
                        return Err(Diagnostic::new(
                            DiagnosticKind::RepeatCount,
                            span,
                            "repeat count must be nonnegative",
                        )
                        .with_help("use zero to skip the loop or a positive integer count"));
                    }
                    storage[*count_slot] = Value::Integer(count);
                    storage[*index_slot] = Value::Integer(0);
                }
                ProgramOp::RepeatGuard {
                    count_slot,
                    index_slot,
                    target,
                } => {
                    let index = storage[*index_slot].require_integer(span)?;
                    let count = storage[*count_slot].require_integer(span)?;
                    if index >= count {
                        pc = *target;
                    }
                }
                ProgramOp::RepeatNext { index_slot } => {
                    let index = storage[*index_slot].require_integer(span)?;
                    let next = index.checked_add(1).ok_or_else(|| {
                        Diagnostic::new(
                            DiagnosticKind::ArithmeticOverflow,
                            span,
                            "repeat index overflow",
                        )
                    })?;
                    storage[*index_slot] = Value::Integer(next);
                }
                ProgramOp::JumpIfFalse { condition, target } => {
                    if !condition
                        .execute(&storage, &mut budget)?
                        .require_boolean(span)?
                    {
                        pc = *target;
                    }
                }
                ProgramOp::Jump { target } => pc = *target,
                ProgramOp::LoopControl { target, retire } => {
                    for &slot in retire {
                        storage[slot] = Value::Unit;
                    }
                    pc = *target;
                }
                ProgramOp::Retire { slots } => {
                    for &slot in slots {
                        storage[slot] = Value::Unit;
                    }
                }
                ProgramOp::PrintValue { value } => {
                    if prints >= options.limits.max_prints {
                        return Err(print_limit(span, options.limits.max_prints));
                    }
                    prints += 1;
                    let value = value.execute(&storage, &mut budget)?;
                    charge_snapshot(&mut captured, 8, options, span)?;
                    output.extend_from_slice(value.to_string().as_bytes());
                    output.push(b'\n');
                }
                ProgramOp::PrintLiteral { text, visits } => {
                    if prints >= options.limits.max_prints {
                        return Err(print_limit(span, options.limits.max_prints));
                    }
                    prints += 1;
                    for &visit in visits {
                        budget.charge(1, visit)?;
                    }
                    if let Some(&literal) = visits.last() {
                        budget.charge_text_allocation(text.len(), literal)?;
                    }
                    charge_snapshot(&mut captured, text.len(), options, span)?;
                    output.extend_from_slice(text);
                    output.push(b'\n');
                }
            }
        }
        Ok(output)
    }
}

fn print_limit(span: Span, count: usize) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::OutputLimit,
        span,
        format!("print count limit of {count} exceeded"),
    )
    .with_help("reduce output calls or raise --max-prints / ExecutionLimits.max_prints")
}

fn charge_snapshot(
    used: &mut usize,
    payload: usize,
    options: ExecutionOptions,
    span: Span,
) -> Result<(), Diagnostic> {
    // Mirror the interpreter's logical snapshot accounting, not the actual
    // vector allocation of this test oracle.
    let amount = payload.saturating_add(64);
    if amount > options.max_capture_bytes.saturating_sub(*used) {
        return Err(Diagnostic::new(
            DiagnosticKind::CaptureLimit,
            span,
            format!(
                "output snapshot storage limit of {} exceeded",
                options.max_capture_bytes
            ),
        )
        .with_help(
            "reduce selected output or raise --max-capture-bytes / ExecutionOptions.max_capture_bytes",
        ));
    }
    *used += amount;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compile, interpreter, limits::ExecutionLimits, native_preflight, RunError};

    fn outcomes(
        source: &str,
        options: ExecutionOptions,
    ) -> (Result<Vec<u8>, Diagnostic>, Result<Vec<u8>, Diagnostic>) {
        let program = compile(source).unwrap();
        native_preflight::inspect(&program).unwrap();
        let ir = ScalarProgramIr::lower(&program).unwrap();

        let mut interpreted = Vec::new();
        let expected = interpreter::execute_with_options(&program, &mut interpreted, options)
            .map(|_| interpreted)
            .map_err(|error| match error {
                RunError::Diagnostic(error) => error,
                RunError::Output(error) => panic!("unexpected writer failure: {error}"),
            });
        let actual = ir.execute(options);
        (expected, actual)
    }

    fn same(source: &str, options: ExecutionOptions) {
        let (expected, actual) = outcomes(source, options);
        match (expected, actual) {
            (Ok(expected), Ok(actual)) => assert_eq!(
                actual, expected,
                "IR output differs from interpreter for {source:?}"
            ),
            (Err(expected), Err(actual)) => {
                assert_eq!(actual.kind, expected.kind, "kind for {source:?}");
                assert_eq!(actual.span, expected.span, "span for {source:?}");
                assert_eq!(actual.message, expected.message, "message for {source:?}");
            }
            (expected, actual) => panic!(
                "IR/interpreter success or failure differs for {source:?}: expected {expected:?}, got {actual:?}"
            ),
        }
    }

    #[test]
    fn grouped_text_literal_keeps_work_and_logical_text_charges_in_ir() {
        let source = "print(\"queued\"); print(((\"नमस्ते 🌍\")));";
        for max_steps in 0..=10 {
            same(
                source,
                ExecutionOptions {
                    limits: ExecutionLimits {
                        max_steps,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
        }
        same(
            source,
            ExecutionOptions {
                max_text_bytes: 3,
                ..Default::default()
            },
        );
        same(
            source,
            ExecutionOptions {
                max_capture_bytes: 8,
                ..Default::default()
            },
        );
    }

    #[test]
    fn differential_success_including_repeated_work_and_short_circuit() {
        for source in [
            "",
            "print(1 + 2 * 3); print(false);",
            "print(true == false); print(not false); print(~0);",
            "print(false and (1 / 0 == 1)); print(true or (1 / 0 == 1));",
            "print(true and (false or true)); print((4 + 3) == 7);",
            "var n=0; while n<4 { print(n); n+=1; }",
            "var n=0; while n<4 { n+=1; if n==2 { continue; } print(n); }",
            "repeat 3 as i { if i == 1 { continue; } print(i); }",
            "repeat 4 as i { if i == 2 { break; } print(i); }",
            "var total=0; repeat 5 as i { total+=i; } print(total);",
            "if false { print(1/0); } else { print(\"मिलान\"); }",
            "print(9223372036854775807); print(1 << 63);",
            "print(-1 >>> 1); print(8 & 3); print(6 ^ 2);",
            "{ bind inner=true; if inner { print(\"नमस्ते 🌍\"); } }",
            "print(\"\"); print(\"é\tदेवनागरी\");",
        ] {
            same(source, ExecutionOptions::default());
        }
    }

    #[test]
    fn checked_integer_utilities_keep_call_and_argument_diagnostics_in_ir() {
        for source in [
            "print(integer_sign(integer_abs(-23)));",
            "print(integer_sign(-9223372036854775808));",
            "print(3); print(integer_abs((-9223372036854775808)));",
            "print(integer_abs(integer_sign(1 / 0)));",
        ] {
            for max_steps in 0..=18 {
                same(
                    source,
                    ExecutionOptions {
                        limits: ExecutionLimits {
                            max_steps,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                );
            }
        }
    }

    #[test]
    fn scalar_ir_bit_rotations_preserve_operand_order_and_error_spans() {
        for source in [
            "print(bits_rotate_left(-9223372036854775808, 1));",
            "print(bits_rotate_right(1, 63));",
            "// नमस्ते 🌍\r\nprint(3); print(bits_rotate_left(4, (64)));",
            "print(bits_rotate_right(1, -1));",
            "print(bits_rotate_left(1 / 0, -1));",
            "print(bits_rotate_right(0, 1 / 0));",
        ] {
            for max_steps in 0..=24 {
                let options = ExecutionOptions {
                    limits: ExecutionLimits {
                        max_steps,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                same(source, options);
            }
        }
    }

    #[test]
    fn scalar_conditional_matches_interpreter_at_each_work_boundary() {
        for source in [
            "print(if true { 7 } elif 1 / 0 == 1 { 2 } else { 1 / 0 });",
            "print(if false { 1 / 0 } elif true { if false { 3 } else { 8 } } else { 0 });",
            "print(if false { 7 } else { 1 / 0 });",
        ] {
            let program = compile(source).unwrap();
            let ir = ScalarProgramIr::lower(&program).unwrap();
            for max_steps in 0..24 {
                let options = ExecutionOptions {
                    limits: ExecutionLimits {
                        max_steps,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let mut expected = Vec::new();
                let result = interpreter::execute_with_options(&program, &mut expected, options);
                match result {
                    Ok(()) => assert_eq!(ir.execute(options).unwrap(), expected),
                    Err(RunError::Diagnostic(error)) => {
                        let actual = ir.execute(options).unwrap_err();
                        assert_eq!((actual.kind, actual.span), (error.kind, error.span));
                    }
                    Err(error) => panic!("{error:?}"),
                }
            }
        }
    }

    #[test]
    fn optimized_expressions_match_the_unoptimized_ir_at_each_work_boundary() {
        for expression in [
            "(if x < 0 { 2 * 3 } else { 1 + 5 }) + 4",
            "(if x < 0 { 2 * 3 } else { 1 + 6 }) + 4",
            "(not false or ((2 * 3) / 0 == 42)) and (x < ((1 << 3) - 1))",
            "if x < 0 { (2 * 3) + (-9223372036854775808 % -1) } else { 2 * 3 }",
            "(2 * 3) + (if x < 0 { 1 << 64 } else { 5 / 0 })",
            "(if true { 6 * 7 } else { 1 / 0 }) + x",
            "(if false { 1 / 0 } else { 6 * 7 }) + x",
            "(true or ((1 / 0) == 0)) and (x < 10)",
            "(false and ((1 / 0) == 0)) or (x < 10)",
            "if true { 1 / 0 } else { 42 }",
        ] {
            let source = format!("// चयन\r\nbind x = 0; print({expression});");
            let ir = ScalarProgramIr::lower(&compile(&source).unwrap()).unwrap();
            let original = ir
                .operations()
                .iter()
                .find_map(|step| match &step.kind {
                    ProgramOp::PrintValue { value } => Some(value),
                    _ => None,
                })
                .unwrap();
            let optimized = original.optimize_verified(None).unwrap();
            assert!(optimized.steps.len() < original.steps.len());
            for input in [-1, 0, 7] {
                let storage = [Value::Integer(input)];
                for max_work in 0..=40 {
                    let evaluate = |ir: &ScalarExpressionIr| {
                        ir.execute(&storage, &mut Budget::new(max_work))
                            .map_err(|error| (error.kind, error.span))
                    };
                    assert_eq!(
                        evaluate(&optimized),
                        evaluate(original),
                        "{expression}, input {input}, work {max_work}"
                    );
                }
            }
        }
    }

    #[test]
    fn optimized_constant_index_preserves_results_and_failure_spans() {
        use crate::{
            scalar_ir::{Instruction, Operation},
            value::ValueType,
        };

        for index in [-1, 0, 1, 2, i64::MAX] {
            for dynamic in [false, true] {
                let span = Span::new(4, 9);
                let instructions = [
                    if dynamic {
                        Operation::Load { dst: 0, slot: 0 }
                    } else {
                        Operation::Integer { dst: 0, value: 17 }
                    },
                    Operation::Integer { dst: 1, value: 23 },
                    Operation::Integer {
                        dst: 2,
                        value: index,
                    },
                    Operation::Work,
                    Operation::Index {
                        dst: 3,
                        index: 2,
                        elements: vec![0, 1],
                    },
                ];
                let original = ScalarExpressionIr {
                    registers: vec![ValueType::Integer; 4],
                    slots: vec![ValueType::Integer],
                    root: 3,
                    result_width: 1,
                    steps: instructions
                        .into_iter()
                        .map(|kind| Instruction { kind, span })
                        .collect(),
                };
                original.verify().unwrap();
                let optimized = original.optimize_verified(None).unwrap();
                let checked = optimized
                    .steps
                    .iter()
                    .any(|step| matches!(step.kind, Operation::Index { .. }));
                assert_eq!(checked, !(0..2).contains(&index));
                for input in [-99, 0, 99] {
                    for max_work in 0..=3 {
                        let storage = [Value::Integer(input)];
                        let evaluate = |ir: &ScalarExpressionIr| {
                            ir.execute(&storage, &mut Budget::new(max_work))
                                .map_err(|error| (error.kind, error.span, error.message))
                        };
                        assert_eq!(
                            evaluate(&optimized),
                            evaluate(&original),
                            "index {index}, dynamic {dynamic}, work {max_work}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn differential_execution_and_print_budgets_at_boundaries() {
        let sources = [
            "print(1);",
            "print(false and (1/0==1));",
            "print(true and false);",
            "var x=0; while x<2 { x+=1; } print(x);",
            "repeat 2 as i { print(i); }",
            "repeat 0 as i { print(i); }",
            "print(\"नमस्ते\"); print(true);",
        ];
        for source in sources {
            for steps in 0..=60u64 {
                let mut options = ExecutionOptions::default();
                options.limits.max_steps = steps;
                same(source, options);
            }
            for prints in 0..=3 {
                let mut options = ExecutionOptions::default();
                options.limits.max_prints = prints;
                same(source, options);
            }
        }
    }

    #[test]
    fn differential_runtime_error_diagnostics_and_source_byte_spans() {
        for source in [
            "print(9223372036854775807 + 1);",
            "print(1 / 0);",
            "print(1 % 0);",
            "print(1 << 64);",
            "print(1 >> -1);",
            "print(-(0 - 9223372036854775807 - 1));",
            "var n=9223372036854775807; n+=1;",
            "repeat -1 as n { print(n); }",
            "print(\"हिन्दी\"); print(1 / 0);",
            "if true { print(1/0); } else { print(3); }",
        ] {
            same(source, ExecutionOptions::default());
        }
    }

    #[test]
    fn differential_capture_and_slot_budget_boundaries() {
        for source in [
            "print(1);",
            "print(\"\");",
            "print(\"नमस्ते\");",
            "print(true); print(false);",
            "var x=1; print(x);",
        ] {
            for bytes in [0, 63, 64, 65, 71, 72, 73, 100, 144, 1024] {
                let options = ExecutionOptions {
                    max_capture_bytes: bytes,
                    ..ExecutionOptions::default()
                };
                same(source, options);
            }
            for slots in [0, 1, 2, 256] {
                let options = ExecutionOptions {
                    max_live_slots: slots,
                    ..ExecutionOptions::default()
                };
                same(source, options);
            }
        }
    }

    #[test]
    fn verified_ir_rejects_mutation_before_any_execution() {
        let resolved = compile("print(false and (1/0==1));").unwrap();
        let mut ir = ScalarProgramIr::lower(&resolved).unwrap();
        if let ProgramOp::PrintValue { value } = &mut ir.steps[0].kind {
            for instruction in &mut value.steps {
                if let super::super::super::Operation::Branch { target, .. } = &mut instruction.kind
                {
                    *target = 0;
                    break;
                }
            }
        }
        assert_eq!(
            ir.execute(ExecutionOptions::default()).unwrap_err().kind,
            DiagnosticKind::NativeUnsupported
        );
    }

    #[test]
    fn interpreter_and_ir_keep_selected_output_transactional() {
        let source = "print(1); print(1/0);";
        let (expected, actual) = outcomes(source, ExecutionOptions::default());
        assert_eq!(actual.unwrap_err().span, expected.unwrap_err().span);
    }

    #[test]
    fn exact_print_count_is_enforced_for_repeat_runs() {
        let mut options = ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 1_000_000,
                max_prints: 3,
            },
            ..ExecutionOptions::default()
        };
        same("repeat 3 as i { print(i); }", options);
        options.limits.max_prints = 2;
        same("repeat 3 as i { print(i); }", options);
    }
}
