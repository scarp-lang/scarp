//! Constant propagation and dead definitions in verified native expressions.

use super::{Diagnostic, Operation, ScalarExpressionIr, Span, Unary, ValueType};
use crate::{ast::BinaryOperator, evaluator, value::Value};
use std::{borrow::Cow, collections::HashMap};

// Limit pending forward-branch facts, not programs. The optimizer is
// optional: when snapshots exceed this budget the verified original is
// emitted instead, preserving its work charges and diagnostics exactly.
const MAX_PENDING_CONSTANT_BYTES: usize = 2 * 1024 * 1024;
// A small number of live snapshots does not bound repeated full-width
// copies or joins across a long branch chain. Count cells visited separately
// from retained bytes; this does not debit the program's runtime work meter.
const MAX_BRANCH_FACT_VISITS: usize = 256 * 1024;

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

// These identities preserve every i64 value and cannot fail, including
// at MIN/MAX. Rewrite only the result, not the evaluation of either
// operand: earlier work charges, calls, and faulting definitions still run.
fn integer_identity_source(
    operation: &Operation,
    known: &[Option<Constant>],
    registers: &[ValueType],
) -> Option<usize> {
    use BinaryOperator::*;
    let Operation::Binary {
        op, left, right, ..
    } = *operation
    else {
        return None;
    };
    if registers[left] != ValueType::Integer || registers[right] != ValueType::Integer {
        return None;
    }
    match (op, known[left], known[right]) {
        (Add | BitOr | BitXor, Some(Constant::Integer(0)), _)
        | (Multiply, Some(Constant::Integer(1)), _)
        | (BitAnd, Some(Constant::Integer(-1)), _) => Some(right),
        (
            Add | Subtract | BitOr | BitXor | ShiftLeft | ShiftRight | UnsignedRight,
            _,
            Some(Constant::Integer(0)),
        )
        | (Multiply, _, Some(Constant::Integer(1)))
        | (BitAnd, _, Some(Constant::Integer(-1))) => Some(left),
        _ => None,
    }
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

fn charge_fact_visits(remaining: &mut usize, cells: usize) -> Option<()> {
    *remaining = remaining.checked_sub(cells)?;
    Some(())
}

fn merge_constants(
    existing: &mut [Option<Constant>],
    incoming: &[Option<Constant>],
    remaining: &mut usize,
) -> Option<()> {
    charge_fact_visits(remaining, existing.len())?;
    for (value, other) in existing.iter_mut().zip(incoming) {
        if value != other {
            *value = None;
        }
    }
    Some(())
}

struct PendingConstants {
    // Store only branch targets that have received facts. Reserving one slot
    // per instruction would grow with unrelated straight-line code.
    targets: HashMap<usize, Vec<Option<Constant>>>,
    bytes: usize,
    entry_cost: usize,
    limit: usize,
    remaining_visits: usize,
}

impl PendingConstants {
    fn new(registers: usize, limit: usize, remaining_visits: usize) -> Option<Self> {
        let entry_cost = registers
            .checked_mul(std::mem::size_of::<Option<Constant>>())?
            .checked_add(std::mem::size_of::<(usize, Vec<Option<Constant>>)>())?;
        Some(Self {
            targets: HashMap::new(),
            bytes: 0,
            entry_cost,
            limit,
            remaining_visits,
        })
    }

    fn take(&mut self, target: usize) -> Option<Vec<Option<Constant>>> {
        let facts = self.targets.remove(&target)?;
        self.bytes -= self.entry_cost;
        Some(facts)
    }

    fn add(&mut self, target: usize, facts: Cow<'_, [Option<Constant>]>) -> Option<()> {
        if let Some(existing) = self.targets.get_mut(&target) {
            return merge_constants(existing, &facts, &mut self.remaining_visits);
        }
        let total = self.bytes.checked_add(self.entry_cost)?;
        if total > self.limit {
            return None;
        }
        self.targets.try_reserve(1).ok()?;
        let facts = match facts {
            Cow::Owned(facts) => facts,
            Cow::Borrowed(facts) => {
                charge_fact_visits(&mut self.remaining_visits, facts.len())?;
                let mut snapshot = Vec::new();
                snapshot.try_reserve_exact(facts.len()).ok()?;
                snapshot.extend_from_slice(facts);
                snapshot
            }
        };
        self.targets.insert(target, facts);
        self.bytes = total;
        Some(())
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
        self.optimize_with_branch_limits(
            call_arities,
            MAX_PENDING_CONSTANT_BYTES,
            MAX_BRANCH_FACT_VISITS,
        )
    }

    fn optimize_with_branch_limits(
        &self,
        call_arities: Option<&[usize]>,
        snapshot_limit: usize,
        fact_visits: usize,
    ) -> Result<Cow<'_, Self>, Diagnostic> {
        if self.steps.len() <= 2 || !self.steps.iter().any(|step| literal(&step.kind)) {
            return Ok(Cow::Borrowed(self));
        }

        let Some(mut branch_inputs) =
            PendingConstants::new(self.registers.len(), snapshot_limit, fact_visits)
        else {
            return Ok(Cow::Borrowed(self));
        };
        let mut initial = Vec::new();
        if initial.try_reserve_exact(self.registers.len()).is_err() {
            return Ok(Cow::Borrowed(self));
        }
        initial.resize(self.registers.len(), None);
        let mut fallthrough = Some(initial);
        let mut rewrites = Vec::new();
        for (pc, step) in self.steps.iter().enumerate() {
            // Every edge moves forward, so all incoming branch facts are
            // available here. Carry straight-line facts without snapshots.
            if let Some(incoming) = branch_inputs.take(pc) {
                if let Some(known) = fallthrough.as_mut() {
                    if merge_constants(known, &incoming, &mut branch_inputs.remaining_visits)
                        .is_none()
                    {
                        return Ok(Cow::Borrowed(self));
                    }
                } else {
                    fallthrough = Some(incoming);
                }
            }
            let Some(known) = &mut fallthrough else {
                // The full original graph was verified; only a proven branch
                // can remove every incoming edge during this forward pass.
                continue;
            };
            let (writes, _, _) = step.kind.register_accesses();
            match writes {
                [Some(dst), None] => {
                    let forwarded = constant_index_source(&step.kind, known)
                        .or_else(|| integer_identity_source(&step.kind, known, &self.registers));
                    let value = forwarded
                        .map(|source| known[source])
                        .unwrap_or_else(|| constant_result(&step.kind, known, step.span));
                    if let Some(source) = forwarded {
                        // The verified destination type and original work
                        // charge remain unchanged when dispatch is gone.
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
            if let Some(target) = alternative {
                if branch_inputs.add(target, Cow::Borrowed(known)).is_none() {
                    return Ok(Cow::Borrowed(self));
                }
            }
            if next != pc + 1 {
                let incoming = std::mem::take(known);
                fallthrough = None;
                if branch_inputs.add(next, Cow::Owned(incoming)).is_none() {
                    return Ok(Cow::Borrowed(self));
                }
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
    fn integer_identities_forward_unknown_values_without_removing_work() {
        for expression in [
            "x + 0", "0 + x", "x - 0", "x * 1", "1 * x", "x | 0", "0 | x", "x ^ 0", "0 ^ x",
            "x & -1", "-1 & x", "x << 0", "x >> 0", "x >>> 0",
        ] {
            let ir = lower(expression);
            let optimized = ir.optimize_verified(None).unwrap();
            assert_eq!(work_spans(&optimized), work_spans(&ir), "{expression}");
            assert!(
                matches!(optimized.steps.last().unwrap().kind,
                Operation::Move { dst, .. } if dst == ir.root),
                "{expression}"
            );
            assert!(
                !optimized.steps.iter().any(|step| literal(&step.kind)),
                "{expression}"
            );
        }
    }

    #[test]
    fn integer_identities_do_not_replace_nonidentity_or_faulting_operations() {
        for expression in ["0 - x", "x * -1", "x << 64", "1 >> x", "x & 0", "x + 1"] {
            let ir = lower(expression);
            let optimized = ir.optimize_verified(None).unwrap();
            assert!(
                matches!(
                    optimized.steps.last().unwrap().kind,
                    Operation::Binary { .. }
                ),
                "{expression}"
            );
        }
        let ir = lower("(x / 0) + 0");
        let optimized = ir.optimize_verified(None).unwrap();
        assert_eq!(work_spans(&optimized), work_spans(&ir));
        assert!(optimized.steps.iter().any(|step| matches!(
            step.kind,
            Operation::Binary {
                op: BinaryOperator::Divide,
                ..
            }
        )));
        assert!(matches!(
            optimized.steps.last().unwrap().kind,
            Operation::Move { .. }
        ));
    }

    #[test]
    fn snapshot_budget_falls_back_without_rewriting_verified_branches() {
        let ir = lower("(if x == 0 { 2 * 3 } else { 1 + 5 }) + 4");
        assert!(matches!(ir.optimize_verified(None).unwrap(), Cow::Owned(_)));
        let fallback = ir.optimize_with_branch_limits(None, 0, usize::MAX).unwrap();
        assert!(matches!(&fallback, Cow::Borrowed(value) if std::ptr::eq(*value, &ir)));
        assert_eq!(work_spans(&fallback), work_spans(&ir));

        let straight = lower("(2 * 3) + 4");
        assert!(matches!(
            straight.optimize_with_branch_limits(None, 0, 0).unwrap(),
            Cow::Owned(_)
        ));
    }

    #[test]
    fn pending_budget_counts_shared_targets_once_and_can_reuse_released_space() {
        let mut pending = PendingConstants::new(1, usize::MAX, usize::MAX).unwrap();
        pending.limit = pending.entry_cost;
        let left = [Some(Constant::Integer(4))];
        let right = [Some(Constant::Integer(9))];

        assert!(pending.add(40_000, Cow::Borrowed(&left)).is_some());
        assert!(pending.add(40_000, Cow::Borrowed(&right)).is_some());
        assert_eq!(pending.targets.len(), 1);
        assert_eq!(pending.bytes, pending.limit);
        assert!(pending.add(70_000, Cow::Borrowed(&left)).is_none());
        assert!(pending.take(70_000).is_none());
        assert!(matches!(pending.take(40_000).as_deref(), Some([None])));
        assert_eq!(pending.bytes, 0);
        assert!(pending.add(70_000, Cow::Owned(left.to_vec())).is_some());
        assert!(matches!(
            pending.take(70_000).as_deref(),
            Some([Some(Constant::Integer(4))])
        ));
    }

    #[test]
    fn fact_visit_limit_charges_repeated_joins_without_charging_more_memory() {
        let mut pending = PendingConstants::new(2, usize::MAX, 4).unwrap();
        let original = [Some(Constant::Integer(4)), Some(Constant::Integer(9))];
        let conflict = [None, None];

        assert!(pending.add(10, Cow::Borrowed(&original)).is_some());
        assert!(pending.add(10, Cow::Borrowed(&original)).is_some());
        assert_eq!(pending.bytes, pending.entry_cost);
        assert_eq!(pending.remaining_visits, 0);
        assert!(pending.add(10, Cow::Borrowed(&conflict)).is_none());
        assert!(matches!(
            pending.take(10).as_deref(),
            Some([Some(Constant::Integer(4)), Some(Constant::Integer(9))])
        ));
        assert_eq!(pending.bytes, 0);
        assert!(pending.add(11, Cow::Borrowed(&original)).is_none());
    }

    #[test]
    fn fact_visit_fallback_keeps_the_original_work_and_arithmetic_failure() {
        let ir = lower("(if x == 0 { 2 * 3 } else { 1 + 5 }) + (1 / 0)");
        // One borrowed branch copy and one merge with the fallthrough; the
        // jump to the join transfers an owned snapshot without scanning it.
        let exact = ir.registers.len() * 2;
        let optimized = ir
            .optimize_with_branch_limits(None, usize::MAX, exact)
            .unwrap();
        assert!(matches!(&optimized, Cow::Owned(_)));
        let fallback = ir
            .optimize_with_branch_limits(None, usize::MAX, exact - 1)
            .unwrap();
        assert!(matches!(&fallback, Cow::Borrowed(value) if std::ptr::eq(*value, &ir)));
        assert_eq!(work_spans(&fallback), work_spans(&optimized));
        let division = |ir: &ScalarExpressionIr| {
            ir.steps.iter().find_map(|step| {
                matches!(
                    step.kind,
                    Operation::Binary {
                        op: BinaryOperator::Divide,
                        ..
                    }
                )
                .then_some(step.span)
            })
        };
        assert!(division(&fallback).is_some());
        assert_eq!(division(&fallback), division(&optimized));
    }

    #[test]
    fn default_limit_skips_a_verified_multi_edge_join_below_the_memory_cap() {
        use crate::{
            scalar_ir::{Instruction, MAX_IR_REGISTERS},
            value::ValueType,
        };

        let mut registers = vec![ValueType::Integer; MAX_IR_REGISTERS];
        registers[1] = ValueType::Boolean;
        let branch_count = MAX_BRANCH_FACT_VISITS / registers.len() + 1;
        let target = 3 + branch_count * 2;
        let mut ir = ScalarExpressionIr {
            registers,
            slots: vec![ValueType::Boolean],
            root: 0,
            result_width: 1,
            steps: Vec::new(),
        };
        let step = |kind| Instruction {
            kind,
            span: Span::default(),
        };
        ir.steps.push(step(Operation::Integer { dst: 0, value: 7 }));
        // Read a Boolean slot so the optimizer must retain both branch edges.
        ir.steps.push(step(Operation::Load { dst: 1, slot: 0 }));
        // Supply a rewrite independent of branch resolution.
        ir.steps.push(step(Operation::Binary {
            dst: 0,
            left: 0,
            right: 0,
            op: BinaryOperator::Add,
        }));
        for _ in 0..branch_count {
            ir.steps.push(step(Operation::Branch {
                condition: 1,
                when_true: true,
                target,
            }));
            ir.steps.push(step(Operation::Work));
        }
        ir.verify().unwrap();

        // All unknown branches target the same snapshot. The fact-visit cap
        // must fall back even though a separate constant fold is possible.
        let without_cap = ir
            .optimize_with_branch_limits(None, MAX_PENDING_CONSTANT_BYTES, usize::MAX)
            .unwrap();
        assert!(matches!(&without_cap, Cow::Owned(_)));
        let limited = ir.optimize_verified(None).unwrap();
        assert!(matches!(&limited, Cow::Borrowed(original) if std::ptr::eq(*original, &ir)));
        assert_eq!(work_spans(&limited), work_spans(&without_cap));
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
