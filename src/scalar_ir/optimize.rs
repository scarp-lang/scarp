//! Constant propagation and dead definitions in verified native expressions.

use super::{Diagnostic, Operation, ScalarExpressionIr, Span, Unary};
use crate::{evaluator, value::Value};
use std::borrow::Cow;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Constant {
    Integer(i64),
    Boolean(bool),
}

impl Constant {
    fn value(self) -> Value {
        match self {
            Self::Integer(value) => Value::Integer(value),
            Self::Boolean(value) => Value::Boolean(value),
        }
    }

    fn definition(self, dst: usize) -> Operation {
        match self {
            Self::Integer(value) => Operation::Integer { dst, value },
            Self::Boolean(value) => Operation::Boolean { dst, value },
        }
    }
}

fn constant_result(
    operation: &Operation,
    known: &[Option<Constant>],
    span: Span,
) -> Option<Constant> {
    match *operation {
        Operation::Integer { value, .. } => Some(Constant::Integer(value)),
        Operation::Boolean { value, .. } => Some(Constant::Boolean(value)),
        Operation::Move { src, .. } => known[src],
        Operation::Unary { src, op, .. } => match (op, known[src]?) {
            (Unary::Negate, Constant::Integer(value)) => value.checked_neg().map(Constant::Integer),
            (Unary::BitNot, Constant::Integer(value)) => Some(Constant::Integer(!value)),
            (Unary::Not, Constant::Boolean(value)) => Some(Constant::Boolean(!value)),
            _ => None,
        },
        Operation::Binary {
            left, right, op, ..
        } => {
            // Leave a failing operation in place so the native status, span
            // and ordering relative to earlier work checks stay observable.
            match evaluator::apply_binary(op, &known[left]?.value(), &known[right]?.value(), span)
                .ok()?
            {
                Value::Integer(value) => Some(Constant::Integer(value)),
                Value::Boolean(value) => Some(Constant::Boolean(value)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn literal(operation: &Operation) -> bool {
    matches!(
        operation,
        Operation::Integer { .. } | Operation::Boolean { .. }
    )
}

/// Select a lane only when the verified index is known and in bounds.
/// Invalid constants retain the checked operation and its failure span.
fn constant_index_source(operation: &Operation, known: &[Option<Constant>]) -> Option<usize> {
    let Operation::Index {
        index, elements, ..
    } = operation
    else {
        return None;
    };
    let Constant::Integer(index) = known[*index]? else {
        return None;
    };
    elements.get(usize::try_from(index).ok()?).copied()
}

fn constant_branch_target(
    operation: &Operation,
    known: &[Option<Constant>],
    pc: usize,
) -> Option<usize> {
    let Operation::Branch {
        condition,
        when_true,
        target,
    } = *operation
    else {
        return None;
    };
    let Constant::Boolean(value) = known[condition]? else {
        return None;
    };
    Some(if value == when_true { target } else { pc + 1 })
}

fn join(destination: &mut Option<Vec<Option<Constant>>>, incoming: Cow<'_, [Option<Constant>]>) {
    if let Some(existing) = destination {
        for (value, other) in existing.iter_mut().zip(incoming.iter()) {
            if value != other {
                *value = None;
            }
        }
    } else {
        *destination = Some(incoming.into_owned());
    }
}

impl ScalarExpressionIr {
    /// The original expression has passed preflight and IR verification.
    /// Narrow proven branches during propagation, then compact unreachable arms.
    /// Statement slots and results of calls are treated as unknown.
    pub(super) fn optimize_verified(
        &self,
        call_arities: Option<&[usize]>,
    ) -> Result<Cow<'_, Self>, Diagnostic> {
        if self.steps.len() <= 2 || !self.steps.iter().any(|step| literal(&step.kind)) {
            return Ok(Cow::Borrowed(self));
        }

        let mut branch_inputs: Vec<Option<Vec<Option<Constant>>>> = Vec::new();
        let mut fallthrough = Some(vec![None; self.registers.len()]);
        let mut rewrites = Vec::new();
        for (pc, step) in self.steps.iter().enumerate() {
            // Every edge moves forward, so all incoming branch facts are
            // available here. Carry straight-line facts without snapshots.
            if let Some(incoming) = branch_inputs.get_mut(pc).and_then(Option::take) {
                join(&mut fallthrough, Cow::Owned(incoming));
            }
            let Some(known) = &mut fallthrough else {
                // The full original graph was verified; only a proven branch
                // can remove every incoming edge during this forward pass.
                continue;
            };
            let (writes, _, _) = step.kind.register_accesses();
            match writes {
                [Some(dst), None] => {
                    let indexed = constant_index_source(&step.kind, known);
                    let value = indexed
                        .map(|source| known[source])
                        .unwrap_or_else(|| constant_result(&step.kind, known, step.span));
                    if let Some(source) = indexed {
                        // All lanes have the verified destination type. The
                        // original work charge remains even if dispatch is gone.
                        rewrites.push((
                            pc,
                            value.map_or(Operation::Move { dst, src: source }, |constant| {
                                constant.definition(dst)
                            }),
                        ));
                    } else if let Some(constant) = value.filter(|_| !literal(&step.kind)) {
                        rewrites.push((pc, constant.definition(dst)));
                    }
                    known[dst] = value;
                }
                [Some(dst), Some(other)] => {
                    known[dst] = None;
                    known[other] = None;
                }
                _ => {}
            }
            let (next, alternative) =
                if let Some(target) = constant_branch_target(&step.kind, known, pc) {
                    rewrites.push((pc, Operation::Jump { target }));
                    (target, None)
                } else {
                    step.kind.successors(pc)
                };
            let alternative = alternative.filter(|&target| target != next);
            if next == pc + 1 && alternative.is_none() {
                continue;
            }
            branch_inputs.resize_with(self.steps.len() + 1, || None);
            if let Some(target) = alternative {
                join(&mut branch_inputs[target], Cow::Borrowed(known));
            }
            if next != pc + 1 {
                let incoming = std::mem::take(known);
                fallthrough = None;
                join(&mut branch_inputs[next], Cow::Owned(incoming));
            }
        }
        if rewrites.is_empty() {
            return Ok(Cow::Borrowed(self));
        }

        let mut optimized = self.clone();
        for (pc, definition) in rewrites {
            optimized.steps[pc].kind = definition;
        }
        optimized.remove_unreachable();
        optimized.remove_unused_definitions();
        optimized.verify_with_calls(call_arities)?;
        Ok(Cow::Owned(optimized))
    }

    fn remove_unreachable(&mut self) {
        // The original verified graph and the replacement edges are forward
        // only. One scan therefore marks every reachable boundary.
        let len = self.steps.len();
        let mut reachable = vec![false; len + 1];
        reachable[0] = true;
        for (pc, step) in self.steps.iter().enumerate() {
            if reachable[pc] {
                let (next, alternative) = step.kind.successors(pc);
                reachable[next] = true;
                if let Some(target) = alternative {
                    reachable[target] = true;
                }
            }
        }
        if reachable[..len].iter().all(|&keep| keep) {
            return;
        }
        self.compact(&mut reachable[..len]);
    }

    fn remove_unused_definitions(&mut self) {
        // Count uses across the entire expression, conservatively retaining
        // all definitions of a register if any can still be read.
        let mut uses = vec![0usize; self.registers.len()];
        uses[self.results()].fill(1);
        for step in &self.steps {
            let (_, reads, arguments) = step.kind.register_accesses();
            for source in reads.into_iter().flatten().chain(arguments.iter().copied()) {
                uses[source] += 1;
            }
        }

        let mut kept = vec![true; self.steps.len()];
        for (step, keep) in self.steps.iter().zip(&mut kept).rev() {
            let (writes, reads, _) = step.kind.register_accesses();
            // Literals and moves have no runtime effects. The enclosing
            // program's definite-slot verifier proved every local load
            // reads initialized storage. Keep the original Work checks and
            // all calls or potentially failing operations.
            if matches!(writes, [Some(dst), None] if uses[dst] == 0)
                && (literal(&step.kind)
                    || matches!(step.kind, Operation::Move { .. } | Operation::Load { .. }))
            {
                *keep = false;
                for source in reads.into_iter().flatten() {
                    uses[source] -= 1;
                }
            }
        }

        self.compact(&mut kept);
    }

    fn compact(&mut self, kept: &mut [bool]) {
        // A forward jump to the next live boundary is now a fallthrough.
        // Work backward so a jump whose target is itself erased can also
        // disappear. The original label still maps to its next retained step.
        let mut next = kept.len();
        for (pc, (step, keep)) in self.steps.iter().zip(kept.iter_mut()).enumerate().rev() {
            if *keep {
                if matches!(step.kind, Operation::Jump { target } if target <= next) {
                    *keep = false;
                } else {
                    next = pc;
                }
            }
        }

        // Map each original instruction boundary to its compacted boundary,
        // including jump labels on a removed definition or at the end.
        let mut offsets = Vec::with_capacity(kept.len() + 1);
        let mut offset = 0;
        for &keep in kept.iter() {
            offsets.push(offset);
            offset += usize::from(keep);
        }
        offsets.push(offset);
        let mut pc = 0;
        self.steps.retain_mut(|step| {
            if let Operation::Branch { target, .. } | Operation::Jump { target } = &mut step.kind {
                *target = offsets[*target];
            }
            let keep = kept[pc];
            pc += 1;
            keep
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ast::BinaryOperator,
        scalar_ir::program::{ProgramOp, ScalarProgramIr},
    };

    fn lower(expression: &str) -> ScalarExpressionIr {
        let program =
            crate::compile(&format!("// गणना\nbind x = 0; print({expression});")).unwrap();
        let ir = ScalarProgramIr::lower(&program).unwrap();
        ir.operations()
            .iter()
            .find_map(|step| match &step.kind {
                ProgramOp::PrintValue { value } => Some(value.clone()),
                _ => None,
            })
            .unwrap()
    }

    fn work_spans(ir: &ScalarExpressionIr) -> Vec<Span> {
        ir.steps
            .iter()
            .filter(|step| matches!(step.kind, Operation::Work))
            .map(|step| step.span)
            .collect()
    }

    #[test]
    fn folding_removes_dead_values_but_preserves_every_work_span() {
        let ir = lower("(6 * (7 + 2) - (~0)) >> (1 + 0)");
        let optimized = ir.optimize_verified(None).unwrap();
        let work = work_spans(&ir);
        assert_eq!(work_spans(&optimized), work);
        assert_eq!(optimized.steps.len(), work.len() + 1);
        assert_eq!(
            optimized.steps.last().unwrap().kind,
            Operation::Integer {
                dst: ir.root,
                value: 27
            }
        );
    }

    #[test]
    fn propagation_at_a_join_requires_matching_constants_on_all_edges() {
        for (alternative, expected) in [("1 + 5", Some(10)), ("1 + 6", None)] {
            let ir = lower(&format!(
                "(if x == 0 {{ 2 * 3 }} else {{ {alternative} }}) + 4"
            ));
            let optimized = ir.optimize_verified(None).unwrap();
            assert_eq!(work_spans(&optimized), work_spans(&ir));
            assert!(optimized
                .steps
                .iter()
                .any(|step| matches!(step.kind, Operation::Branch { .. })));
            match (expected, &optimized.steps.last().unwrap().kind) {
                (Some(expected), Operation::Integer { dst, value }) => {
                    assert_eq!((*dst, *value), (ir.root, expected));
                }
                (
                    None,
                    Operation::Binary {
                        dst,
                        op: BinaryOperator::Add,
                        ..
                    },
                ) => {
                    assert_eq!(*dst, ir.root);
                }
                (expected, operation) => panic!("expected {expected:?}, got {operation:?}"),
            }
        }
    }

    #[test]
    fn constant_branches_propagate_only_reachable_values_through_joins() {
        for (test, left, right) in [("2 < 3", "2 * 3", "1 / 0"), ("2 > 3", "1 / 0", "2 * 3")] {
            let expression = format!(
                "if ((if {test} {{ {left} }} else {{ {right} }}) + 4) == 10 {{ 21 }} else {{ 1 / 0 }}"
            );
            let ir = lower(&expression);
            let optimized = ir.optimize_verified(None).unwrap();
            assert!(optimized.steps.iter().any(|step| matches!(
                step.kind,
                Operation::Integer { dst, value: 21 } if dst == ir.root
            )));
            assert!(!optimized.steps.iter().any(|step| matches!(
                step.kind,
                Operation::Branch { .. } | Operation::Binary { .. }
            )));
            assert!(work_spans(&optimized).len() < work_spans(&ir).len());
        }
    }

    #[test]
    fn compact_drops_fallthrough_jumps_but_keeps_dynamic_branch_edges() {
        let static_choice = lower("if 1 < 2 { 42 } else { 1 / 0 }");
        let static_choice = static_choice.optimize_verified(None).unwrap();
        assert!(!static_choice
            .steps
            .iter()
            .any(|step| matches!(step.kind, Operation::Branch { .. } | Operation::Jump { .. })));

        let dynamic_choice =
            lower("if x == 0 { if true { 7 } else { 8 } } else { if false { 9 } else { 10 } }");
        let optimized = dynamic_choice.optimize_verified(None).unwrap();
        assert_eq!(
            optimized
                .steps
                .iter()
                .filter(|step| matches!(step.kind, Operation::Branch { .. }))
                .count(),
            1,
        );
        let mut jumps =
            optimized
                .steps
                .iter()
                .enumerate()
                .filter_map(|(pc, step)| match step.kind {
                    Operation::Jump { target } => Some((pc, target)),
                    _ => None,
                });
        let (pc, target) = jumps.next().unwrap();
        assert!(target > pc + 1);
        assert_eq!(jumps.next(), None);
        optimized.verify().unwrap();
    }

    #[test]
    fn folding_a_constant_index_discards_only_unneeded_verified_local_loads() {
        let lanes = (0..32)
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        for (index, expected_loads) in [("3 * 5 + 2", 2), ("x", 34), ("-1", 33)] {
            let source = format!(
                "pure funcra f(x: integer) -> integer {{
                    bind lanes = [array: {lanes}];
                    return x + lanes[{index}];
                }}"
            );
            let compiled = crate::compile(&source).unwrap();
            let program = ScalarProgramIr::lower_bounded_integer_function(&compiled, 16).unwrap();
            program.verify().unwrap();
            let original = program
                .operations()
                .iter()
                .find_map(|step| match &step.kind {
                    ProgramOp::Return { value } => Some(value),
                    _ => None,
                })
                .unwrap();
            let optimized = original.optimize_verified(None).unwrap();
            let loads = |ir: &ScalarExpressionIr| {
                ir.steps
                    .iter()
                    .filter(|step| matches!(step.kind, Operation::Load { .. }))
                    .count()
            };
            assert_eq!(loads(&optimized), expected_loads, "{index}");
            assert_eq!(work_spans(original), work_spans(&optimized), "{index}");
            assert_eq!(
                optimized
                    .steps
                    .iter()
                    .any(|step| matches!(step.kind, Operation::Index { .. })),
                index != "3 * 5 + 2",
            );
        }
    }

    #[test]
    fn potentially_failing_operations_keep_their_original_instructions() {
        for (expression, operator) in [
            ("(1 / 0) + (2 * 3)", BinaryOperator::Divide),
            (
                "(-9223372036854775808 % -1) + (2 * 3)",
                BinaryOperator::Remainder,
            ),
            ("(9223372036854775807 + 1) * (2 * 3)", BinaryOperator::Add),
            ("(1 << 64) + (2 * 3)", BinaryOperator::ShiftLeft),
        ] {
            let ir = lower(expression);
            let optimized = ir.optimize_verified(None).unwrap();
            let original = ir
                .steps
                .iter()
                .find(|step| matches!(step.kind, Operation::Binary { op, .. } if op == operator))
                .unwrap();
            assert!(optimized.steps.contains(original), "{expression}");
            assert_eq!(work_spans(&optimized), work_spans(&ir));
        }
    }
}
