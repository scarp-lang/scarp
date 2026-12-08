//! Temporary storage for verified scalar expressions.
use super::{failure, Diagnostic, Operation, ScalarExpressionIr};
use crate::scalar_ir::register_set::RegisterSet;
use std::collections::BTreeSet;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct TemporaryLayout {
    slots: Vec<usize>,
    count: usize,
    r11: bool,
    has_branches: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TemporaryHome {
    Stack(usize),
    R11,
}

impl TemporaryHome {
    pub(super) fn stack_slot(self) -> Result<usize, Diagnostic> {
        match self {
            Self::Stack(slot) => Ok(slot),
            Self::R11 => Err(failure()),
        }
    }
}

fn register_sets(len: usize) -> Result<Vec<RegisterSet>, Diagnostic> {
    let mut sets = Vec::new();
    sets.try_reserve_exact(len).map_err(|_| failure())?;
    sets.resize(len, RegisterSet::EMPTY);
    Ok(sets)
}

impl TemporaryLayout {
    /// The containing program has already verified the expression's indices,
    /// definite initialization and forward-only edges.
    pub(super) fn plan_verified(
        expression: &ScalarExpressionIr,
        coalesce: bool,
    ) -> Result<Self, Diagnostic> {
        if expression
            .steps
            .iter()
            .any(|step| matches!(step.kind, Operation::Branch { .. } | Operation::Jump { .. }))
        {
            return Self::plan_branches(expression, coalesce);
        }

        let mut last_use = vec![None; expression.registers.len()];
        let mut starts = Vec::new();
        for (pc, step) in expression.steps.iter().enumerate() {
            let (mut writes, reads, arguments) = step.kind.register_accesses();
            for register in reads.into_iter().flatten().chain(arguments.iter().copied()) {
                *last_use
                    .get_mut(register)
                    .and_then(Option::as_mut)
                    .ok_or_else(failure)? = pc;
            }
            // All first touches are definitions in this verified straight-line
            // expression. The only tie is a dual write; order those two slots
            // by register number to keep emitted frame layouts deterministic.
            if writes[0] > writes[1] {
                writes.swap(0, 1);
            }
            for register in writes.into_iter().flatten() {
                let end = last_use.get_mut(register).ok_or_else(failure)?;
                if end.replace(pc).is_none() {
                    starts.push((pc, register));
                }
            }
        }
        for register in expression.results() {
            *last_use
                .get_mut(register)
                .and_then(Option::as_mut)
                .ok_or_else(failure)? = expression.steps.len();
        }

        let mut slots = vec![usize::MAX; expression.registers.len()];
        // Active intervals ordered by their last use, then physical slot.
        let mut active = BTreeSet::<(usize, usize)>::new();
        let mut available = BTreeSet::<usize>::new();
        let mut count = 0usize;
        for (first, register) in starts {
            while let Some(&(last, slot)) = active.first() {
                // Keep both source and destination live at the same IR
                // instruction: allocation never assumes an operand order.
                if last >= first {
                    break;
                }
                active.remove(&(last, slot));
                available.insert(slot);
            }
            let slot = if let Some(slot) = available.pop_first() {
                slot
            } else {
                let slot = count;
                count = count.checked_add(1).ok_or_else(failure)?;
                slot
            };
            slots[register] = slot;
            let last = last_use[register].ok_or_else(failure)?;
            active.insert((last, slot));
        }
        Ok(Self {
            slots,
            count,
            r11: false,
            has_branches: false,
        })
    }

    fn plan_branches(expression: &ScalarExpressionIr, coalesce: bool) -> Result<Self, Diagnostic> {
        let registers = expression.registers.len();
        let mut target_states = vec![None; expression.steps.len() + 1];
        let mut targets = 0;
        for (pc, step) in expression.steps.iter().enumerate() {
            let (next, alternative) = step.kind.successors(pc);
            let target = alternative.or((next != pc + 1).then_some(next));
            if let Some(target) = target {
                target_states[target].get_or_insert_with(|| {
                    let state = targets;
                    targets += 1;
                    state
                });
            }
        }
        let mut live_targets = register_sets(targets)?;
        let mut conflicts = register_sets(registers)?;
        let mut legacy_copy_conflicts = None;
        let mut written = RegisterSet::EMPTY;
        // Include the implicit read performed when the emitter loads the result.
        let mut fallthrough = RegisterSet::EMPTY;
        for register in expression.results() {
            fallthrough.insert(register);
        }
        if let Some(state) = target_states[expression.steps.len()] {
            live_targets[state] = fallthrough;
        }
        for (pc, step) in expression.steps.iter().enumerate().rev() {
            let (next, alternative) = step.kind.successors(pc);
            let live_at = |target: usize| {
                target_states[target]
                    .map(|state| live_targets[state])
                    .ok_or_else(failure)
            };
            let mut outgoing = if next == pc + 1 {
                fallthrough
            } else {
                live_at(next)?
            };
            if let Some(target) = alternative {
                outgoing.union(live_at(target)?);
            }

            let (writes, reads, arguments) = step.kind.register_accesses();
            let inputs = reads.into_iter().flatten().chain(arguments.iter().copied());
            for dst in writes.into_iter().flatten() {
                written.insert(dst);
                outgoing.remove(dst);
            }
            let dead_copy_source = match step.kind {
                Operation::Move { dst, src }
                    if coalesce && dst != src && !outgoing.contains(src) =>
                {
                    if legacy_copy_conflicts.is_none() {
                        legacy_copy_conflicts = Some(register_sets(registers)?);
                    }
                    let extra = legacy_copy_conflicts.as_mut().ok_or_else(failure)?;
                    extra[dst].insert(src);
                    extra[src].insert(dst);
                    Some(src)
                }
                _ => None,
            };
            for dst in writes.into_iter().flatten() {
                // A store cannot overwrite anything still live after it.
                // Keep the two destinations and all operands separate at dispatch,
                // except a copy from a dead source. In that case using the same
                // slot already implements the copy; other conflicts still apply.
                let mut neighbors = outgoing;
                for src in inputs.clone().chain(writes.into_iter().flatten()) {
                    if src != dst && Some(src) != dead_copy_source {
                        neighbors.insert(src);
                    }
                }
                conflicts[dst].union(neighbors);
                for neighbor in neighbors.members() {
                    conflicts[neighbor].insert(dst);
                }
            }
            if let [Some(left), Some(right)] = reads {
                if left != right {
                    conflicts[left].insert(right);
                    conflicts[right].insert(left);
                }
            }
            // Every argument is live at dispatch, even when evaluated in
            // separate short-circuit arms within its own subexpression.
            for (index, &left) in arguments.iter().enumerate() {
                for &right in &arguments[index + 1..] {
                    if left != right {
                        conflicts[left].insert(right);
                        conflicts[right].insert(left);
                    }
                }
            }
            for src in inputs {
                outgoing.insert(src);
            }
            fallthrough = outgoing;
            // Only non-fallthrough targets need a saved liveness state.
            if let Some(state) = target_states[pc] {
                live_targets[state] = fallthrough;
            }
        }

        let color = |legacy_conflicts: Option<&[RegisterSet]>| -> Result<Self, Diagnostic> {
            let mut slots = vec![usize::MAX; registers];
            let mut count = 0;
            // Color deterministically by register number using the lowest
            // available slot. Repeated definitions of one register share a slot.
            for register in written.members() {
                let mut neighbors = conflicts[register];
                if let Some(extra) = legacy_conflicts {
                    neighbors.union(extra[register]);
                }
                let mut occupied = RegisterSet::EMPTY;
                for neighbor in neighbors.members() {
                    let assigned = slots[neighbor];
                    if assigned != usize::MAX {
                        occupied.insert(assigned);
                    }
                }
                let slot = occupied.first_free().ok_or_else(failure)?;
                slots[register] = slot;
                count = count.max(slot + 1);
            }
            Ok(Self {
                slots,
                count,
                r11: false,
                has_branches: true,
            })
        };
        let optimized = color(None)?;
        if let Some(extra) = legacy_copy_conflicts.as_deref() {
            let legacy = color(Some(extra))?;
            // Removing edges from a greedy coloring can sometimes increase
            // its color count. Never make an existing caller stack limit fail.
            if legacy.count < optimized.count {
                return Ok(legacy);
            }
        }
        Ok(optimized)
    }

    /// Move slot zero's noninterfering lifetimes into caller-saved R11.
    /// Scalar operations use RAX, RCX, RDX and the R10 meter. The emitter
    /// hands the root back in RAX, so R11 is dead at statement boundaries.
    pub(super) fn allocate_r11(&mut self, expression: &ScalarExpressionIr) {
        self.r11 = self.count != 0
            && expression.steps.iter().all(|step| match step.kind {
                Operation::Call { .. } | Operation::Branch { .. } | Operation::Jump { .. } => false,
                Operation::Work
                | Operation::Integer { .. }
                | Operation::Boolean { .. }
                | Operation::Load { .. }
                | Operation::Move { .. }
                | Operation::FixedCast { .. }
                | Operation::FixedIntrinsic { .. }
                | Operation::Unary { .. }
                | Operation::Binary { .. }
                | Operation::Index { .. }
                | Operation::Native { .. } => true,
            });
    }

    pub(super) fn has_branches(&self) -> bool {
        self.has_branches
    }

    pub(super) fn count(&self) -> usize {
        self.count - usize::from(self.r11)
    }

    fn slot(&self, register: usize) -> Result<usize, Diagnostic> {
        self.slots
            .get(register)
            .copied()
            .filter(|slot| *slot < self.count)
            .ok_or_else(failure)
    }

    pub(super) fn home(&self, register: usize) -> Result<TemporaryHome, Diagnostic> {
        let slot = self.slot(register)?;
        Ok(match (self.r11, slot) {
            (true, 0) => TemporaryHome::R11,
            (true, slot) => TemporaryHome::Stack(slot - 1),
            (false, slot) => TemporaryHome::Stack(slot),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        diagnostics::Span,
        scalar_ir::{
            program::{ProgramOp, ScalarProgramIr},
            Instruction,
        },
        value::ValueType,
    };

    fn plan(expression: &ScalarExpressionIr) -> Result<TemporaryLayout, Diagnostic> {
        expression.verify()?;
        TemporaryLayout::plan_verified(expression, false)
    }

    fn expression(source: &str) -> ScalarExpressionIr {
        let program = crate::compile(source).unwrap();
        let ir = ScalarProgramIr::lower_integer_function(&program, 16).unwrap();
        ir.operations()
            .iter()
            .find_map(|step| match &step.kind {
                ProgramOp::Return { value } => Some(value.clone()),
                _ => None,
            })
            .unwrap()
    }

    #[test]
    fn long_arithmetic_chain_reuses_three_slots() {
        let source = format!(
            "pure funcra f(x: integer) -> integer {{ return x{}; }}",
            " + 1".repeat(200)
        );
        let expression = expression(&source);
        let layout = plan(&expression).unwrap();
        assert_eq!(layout.count(), 3);
        assert!(!layout.has_branches());
        assert!(expression.registers.len() > 400);
        assert_eq!(layout, plan(&expression).unwrap());
        assert!(layout.slot(expression.root).is_ok());
        assert!(layout.slot(usize::MAX).is_err());
    }

    #[test]
    fn straight_line_definition_ties_keep_register_order_for_dual_writes() {
        let ir = ScalarExpressionIr {
            registers: vec![
                ValueType::Integer,
                ValueType::Boolean,
                ValueType::U8,
                ValueType::U8,
                ValueType::U8,
            ],
            slots: Vec::new(),
            root: 2,
            result_width: 1,
            steps: [
                Operation::Integer { dst: 0, value: 8 },
                Operation::FixedCast { dst: 3, src: 0 },
                Operation::FixedCast { dst: 4, src: 0 },
                Operation::FixedIntrinsic {
                    dst: 2,
                    overflow: Some(1),
                    left: 3,
                    right: Some(4),
                    op: crate::value::fixed_integer::intrinsics::Intrinsic::named(
                        "overflowing_add",
                    )
                    .unwrap(),
                },
            ]
            .into_iter()
            .map(|kind| Instruction {
                kind,
                span: Span::default(),
            })
            .collect(),
        };
        let layout = plan(&ir).unwrap();
        assert_eq!(layout.slots, [0, 0, 3, 1, 2]);
        assert_eq!(layout.count(), 4);
    }

    #[test]
    fn branch_expressions_reuse_slots_across_short_circuit_paths() {
        let program = crate::compile(
            "pure funcra f(x: integer) -> integer {
                if x > 0 and x < 10 { return 1; }
                return 0;
            }",
        )
        .unwrap();
        let ir = ScalarProgramIr::lower_integer_function(&program, 16).unwrap();
        let expression = ir
            .operations()
            .iter()
            .find_map(|step| match &step.kind {
                ProgramOp::JumpIfFalse { condition, .. } => Some(condition),
                _ => None,
            })
            .unwrap();
        let layout = plan(expression).unwrap();
        assert_eq!(layout.count(), 3);
        assert!(layout.has_branches());
        assert_eq!(layout, plan(expression).unwrap());
        let mut allocated = plan(expression).unwrap();
        allocated.allocate_r11(expression);
        assert_eq!(allocated, layout);
    }

    #[test]
    fn distinct_binary_operands_and_destination_do_not_alias() {
        let expression =
            expression("pure funcra f(x: integer) -> integer { return (x + 2) * (x - 3); }");
        let mut layout = plan(&expression).unwrap();
        layout.allocate_r11(&expression);
        assert_eq!(layout.count(), 3);
        assert_eq!(layout.home(0).unwrap(), TemporaryHome::R11);
        for step in expression.steps {
            if let Operation::Binary {
                dst, left, right, ..
            } = step.kind
            {
                assert_ne!(layout.home(dst).unwrap(), layout.home(left).unwrap());
                assert_ne!(layout.home(dst).unwrap(), layout.home(right).unwrap());
                assert_ne!(layout.home(left).unwrap(), layout.home(right).unwrap());
            }
        }
    }

    #[test]
    fn coalescing_never_aliases_a_copy_source_live_on_the_taken_edge() {
        let ir = ScalarExpressionIr {
            registers: vec![ValueType::Boolean; 5],
            slots: Vec::new(),
            root: 0,
            result_width: 1,
            steps: [
                Operation::Boolean {
                    dst: 1,
                    value: true,
                },
                Operation::Boolean {
                    dst: 2,
                    value: false,
                },
                Operation::Move { dst: 3, src: 1 },
                Operation::Branch {
                    condition: 2,
                    when_true: true,
                    target: 6,
                },
                Operation::Move { dst: 0, src: 3 },
                Operation::Jump { target: 7 },
                Operation::Move { dst: 0, src: 1 },
                Operation::Move { dst: 4, src: 0 },
            ]
            .into_iter()
            .map(|kind| Instruction {
                kind,
                span: Span::default(),
            })
            .collect(),
        };
        ir.verify().unwrap();
        let layout = TemporaryLayout::plan_verified(&ir, true).unwrap();
        assert_ne!(layout.slot(1).unwrap(), layout.slot(3).unwrap());
    }

    #[test]
    fn allocation_distinguishes_a_value_live_on_both_edges_from_a_killed_one() {
        let mut ir = ScalarExpressionIr {
            registers: vec![ValueType::Boolean; 5],
            slots: Vec::new(),
            root: 0,
            result_width: 1,
            steps: [
                Operation::Boolean {
                    dst: 0,
                    value: true,
                },
                Operation::Boolean {
                    dst: 1,
                    value: true,
                },
                Operation::Branch {
                    condition: 1,
                    when_true: true,
                    target: 6,
                },
                Operation::Boolean {
                    dst: 2,
                    value: false,
                },
                Operation::Boolean {
                    dst: 3,
                    value: false,
                },
                Operation::Move { dst: 0, src: 3 },
            ]
            .into_iter()
            .map(|kind| Instruction {
                kind,
                span: Span::default(),
            })
            .collect(),
        };
        let layout = plan(&ir).unwrap();
        // The original root is read on the taken edge. On the fallthrough
        // it is overwritten before the final read, so this dead store may
        // borrow its slot.
        assert_eq!(layout.slot(0).unwrap(), layout.slot(2).unwrap());
        assert_ne!(layout.slot(0).unwrap(), layout.slot(3).unwrap());
        let coalesced = TemporaryLayout::plan_verified(&ir, true).unwrap();
        assert_eq!(coalesced.slot(0).unwrap(), coalesced.slot(3).unwrap());
        assert!(coalesced.count() <= layout.count());

        ir.steps[5].kind = Operation::Move { dst: 4, src: 3 };
        let layout = plan(&ir).unwrap();
        // With no redefinition, even the dead writes must preserve the root.
        assert_ne!(layout.slot(0).unwrap(), layout.slot(2).unwrap());
        assert_ne!(layout.slot(0).unwrap(), layout.slot(4).unwrap());

        let Operation::Branch { target, .. } = &mut ir.steps[2].kind else {
            unreachable!()
        };
        *target = usize::MAX;
        assert!(plan(&ir).is_err());
    }
}
