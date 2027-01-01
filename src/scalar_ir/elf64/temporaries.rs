//! Temporary storage for verified scalar expressions.
use super::{failure, Diagnostic, Operation, ScalarExpressionIr};
use crate::scalar_ir::register_set::RegisterSet;
use std::collections::BTreeSet;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct TemporaryLayout {
    slots: Vec<usize>,
    local_lanes: Vec<Option<usize>>,
    count: usize,
    r11: Option<usize>,
    r9: Option<usize>,
    r8: Option<usize>,
    has_branches: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TemporaryHome {
    Stack(usize),
    R11,
    R9,
    R8,
}

impl TemporaryHome {
    pub(super) fn stack_slot(self) -> Result<usize, Diagnostic> {
        match self {
            Self::Stack(slot) => Ok(slot),
            Self::R11 | Self::R9 | Self::R8 => Err(failure()),
        }
    }
}

#[derive(Clone, Copy)]
struct Interval {
    first: usize,
    last: usize,
    register: usize,
}

fn register_sets(len: usize) -> Result<Vec<RegisterSet>, Diagnostic> {
    let mut sets = Vec::new();
    sets.try_reserve_exact(len).map_err(|_| failure())?;
    sets.resize(len, RegisterSet::EMPTY);
    Ok(sets)
}

/// Retain a register bitset only for a distinct non-fallthrough target.
/// The immediately following instruction is handled by the reverse scan.
struct LivenessTargets {
    slot: Vec<Option<usize>>,
    states: Vec<RegisterSet>,
}

impl LivenessTargets {
    fn new(expression: &ScalarExpressionIr) -> Result<Self, Diagnostic> {
        let mut slot = Vec::new();
        let mut count = 0;
        for (pc, step) in expression.steps.iter().enumerate() {
            let (next, alternative) = step.kind.successors(pc);
            if let Some(target) = alternative
                .filter(|&target| target != pc + 1)
                .or((next != pc + 1).then_some(next))
            {
                if slot.is_empty() {
                    let boundaries = expression.steps.len() + 1;
                    slot.try_reserve_exact(boundaries).map_err(|_| failure())?;
                    slot.resize(boundaries, None);
                }
                slot[target].get_or_insert_with(|| {
                    let state = count;
                    count += 1;
                    state
                });
            }
        }
        Ok(Self {
            slot,
            states: register_sets(count)?,
        })
    }

    fn save(&mut self, pc: usize, live: RegisterSet) {
        if let Some(state) = self.slot.get(pc).copied().flatten() {
            self.states[state] = live;
        }
    }

    fn outgoing(
        &self,
        pc: usize,
        operation: &Operation,
        fallthrough: RegisterSet,
    ) -> Result<RegisterSet, Diagnostic> {
        let live_at = |target: usize| {
            self.slot[target]
                .map(|state| self.states[state])
                .ok_or_else(failure)
        };
        let (next, alternative) = operation.successors(pc);
        let mut live = if next == pc + 1 {
            fallthrough
        } else {
            live_at(next)?
        };
        if let Some(target) = alternative.filter(|&target| target != pc + 1) {
            live.union(live_at(target)?);
        }
        Ok(live)
    }
}

/// An Index lane can borrow a verified local instead of making a temporary
/// copy. The frame's local region is unchanged until the expression completes.
/// Only unique Load definitions with no uses outside lane selection qualify.
fn borrowed_index_lanes(expression: &ScalarExpressionIr) -> Vec<Option<usize>> {
    if !expression
        .steps
        .iter()
        .any(|step| matches!(step.kind, Operation::Index { .. }))
        || expression
            .steps
            .iter()
            .any(|step| matches!(step.kind, Operation::Native { .. }))
    {
        return Vec::new();
    }
    #[derive(Clone, Copy, Default)]
    struct Usage {
        defined: bool,
        local: Option<usize>,
        lane: bool,
        other: bool,
    }
    let mut uses = vec![Usage::default(); expression.registers.len()];
    for step in &expression.steps {
        let (writes, reads, args) = step.kind.register_accesses();
        let lanes = matches!(step.kind, Operation::Index { .. });
        for register in writes.into_iter().flatten() {
            let use_ = &mut uses[register];
            use_.local = match step.kind {
                Operation::Load { slot, .. } if !use_.defined => Some(slot),
                _ => None,
            };
            use_.defined = true;
        }
        for register in reads.into_iter().flatten() {
            uses[register].other = true;
        }
        for &register in args {
            if lanes {
                uses[register].lane = true;
            } else {
                uses[register].other = true;
            }
        }
    }
    for register in expression.results() {
        uses[register].other = true;
    }
    uses.into_iter()
        .map(|use_| {
            if use_.lane && !use_.other {
                use_.local
            } else {
                None
            }
        })
        .collect()
}

impl TemporaryLayout {
    /// The containing program has already verified the expression's indices,
    /// definite initialization and forward-only edges.
    pub(super) fn plan_verified(expression: &ScalarExpressionIr) -> Result<Self, Diagnostic> {
        if expression
            .steps
            .iter()
            .any(|step| matches!(step.kind, Operation::Branch { .. } | Operation::Jump { .. }))
        {
            return Self::plan_branches(expression);
        }

        let local_lanes = borrowed_index_lanes(expression);
        let mut intervals = vec![None; expression.registers.len()];
        for (pc, step) in expression.steps.iter().enumerate() {
            let mut touch = |register: usize| -> Result<(), Diagnostic> {
                if local_lanes.get(register).is_some_and(Option::is_some) {
                    return Ok(());
                }
                let interval = intervals.get_mut(register).ok_or_else(failure)?;
                match interval {
                    Some(Interval { last, .. }) => *last = pc,
                    None => {
                        *interval = Some(Interval {
                            first: pc,
                            last: pc,
                            register,
                        });
                    }
                }
                Ok(())
            };
            let (writes, reads, arguments) = step.kind.register_accesses();
            for register in reads
                .into_iter()
                .flatten()
                .chain(arguments.iter().copied())
                .chain(writes.into_iter().flatten())
            {
                touch(register)?;
            }
        }
        for register in expression.results() {
            intervals
                .get_mut(register)
                .and_then(Option::as_mut)
                .ok_or_else(failure)?
                .last = expression.steps.len();
        }

        let mut ordered = intervals.into_iter().flatten().collect::<Vec<_>>();
        ordered.sort_unstable_by_key(|interval| (interval.first, interval.register));
        let mut slots = vec![usize::MAX; expression.registers.len()];
        // Active intervals ordered by their last use, then physical slot.
        let mut active = BTreeSet::<(usize, usize)>::new();
        let mut available = BTreeSet::<usize>::new();
        let mut count = 0usize;
        for interval in ordered {
            while let Some(&(last, slot)) = active.first() {
                // Keep both source and destination live at the same IR
                // instruction: allocation never assumes an operand order.
                if last >= interval.first {
                    break;
                }
                active.remove(&(last, slot));
                available.insert(slot);
            }
            // A dead source may pass its physical home directly to a Move
            // destination. All other instructions retain conservative
            // read/write overlap, even when their input dies at dispatch.
            if let Operation::Move { dst, src } = expression.steps[interval.first].kind {
                if dst == interval.register && src != dst {
                    let source_slot = slots[src];
                    if source_slot != usize::MAX && active.remove(&(interval.first, source_slot)) {
                        slots[interval.register] = source_slot;
                        active.insert((interval.last, source_slot));
                        continue;
                    }
                }
            }
            let slot = if let Some(slot) = available.pop_first() {
                slot
            } else {
                let slot = count;
                count = count.checked_add(1).ok_or_else(failure)?;
                slot
            };
            slots[interval.register] = slot;
            active.insert((interval.last, slot));
        }
        Ok(Self {
            slots,
            local_lanes,
            count,
            r11: None,
            r9: None,
            r8: None,
            has_branches: false,
        })
    }

    fn plan_branches(expression: &ScalarExpressionIr) -> Result<Self, Diagnostic> {
        let registers = expression.registers.len();
        // Borrow only within pure branch-bearing expressions. A call or an
        // observed address could make a local's storage visible beyond this
        // scan; keep the snapshots in those cases, even on disjoint paths.
        let local_lanes = if expression.steps.iter().any(|step| {
            matches!(
                step.kind,
                Operation::Call { .. } | Operation::AddressOf { .. }
            )
        }) {
            Vec::new()
        } else {
            borrowed_index_lanes(expression)
        };
        let needs_slot = |register: usize| !local_lanes.get(register).is_some_and(Option::is_some);
        let mut targets = LivenessTargets::new(expression)?;
        let mut conflicts = register_sets(registers)?;
        let mut written = RegisterSet::EMPTY;
        // Include the implicit read performed when the emitter loads the result.
        let mut fallthrough = RegisterSet::EMPTY;
        for register in expression.results() {
            fallthrough.insert(register);
        }
        targets.save(expression.steps.len(), fallthrough);
        for (pc, step) in expression.steps.iter().enumerate().rev() {
            let mut outgoing = targets.outgoing(pc, &step.kind, fallthrough)?;

            let (writes, reads, arguments) = step.kind.register_accesses();
            let inputs = reads
                .into_iter()
                .flatten()
                .chain(arguments.iter().copied())
                .filter(|&register| needs_slot(register));
            let writes = writes
                .into_iter()
                .flatten()
                .filter(|&register| needs_slot(register));
            let coalescible_source = match step.kind {
                Operation::Move { src, .. } if !outgoing.contains(src) => Some(src),
                _ => None,
            };
            for dst in writes.clone() {
                written.insert(dst);
                outgoing.remove(dst);
            }
            for dst in writes.clone() {
                // A store cannot overwrite anything still live after it.
                // Keep the two destinations and all operands separate at dispatch.
                let mut neighbors = outgoing;
                for src in inputs.clone().chain(writes.clone()) {
                    // A Move reads before writing. If the old source is
                    // dead on every successor, its storage can become the
                    // destination's without corrupting a live value.
                    if src != dst && Some(src) != coalescible_source {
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
                if !needs_slot(left) {
                    continue;
                }
                for &right in &arguments[index + 1..] {
                    if left != right && needs_slot(right) {
                        conflicts[left].insert(right);
                        conflicts[right].insert(left);
                    }
                }
            }
            for src in inputs {
                outgoing.insert(src);
            }
            fallthrough = outgoing;
            targets.save(pc, fallthrough);
        }

        let mut slots = vec![usize::MAX; registers];
        let mut count = 0;
        // Color deterministically by register number using the lowest
        // available slot. Repeated definitions of one register share a slot.
        for register in written.members() {
            let mut occupied = RegisterSet::EMPTY;
            for neighbor in conflicts[register].members() {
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
            local_lanes,
            count,
            r11: None,
            r9: None,
            r8: None,
            has_branches: true,
        })
    }

    /// Promote noninterfering stack-slot groups into volatile registers.
    /// R11 is reserved from scratch use except at calls. R9 is also an ABI
    /// argument register, so both homes exclude call operands and survivors.
    /// Keep call results on the stack for the existing call emitter.
    pub(super) fn allocate_registers(&mut self, expression: &ScalarExpressionIr) {
        self.r11 = None;
        self.r9 = None;
        self.r8 = None;
        if self.count == 0 {
            return;
        }
        let Some(mut blocked) = self.call_blocked_slots(expression) else {
            return;
        };
        self.r11 = blocked.first_free().filter(|&slot| slot < self.count);
        let Some(first) = self.r11 else {
            return;
        };
        // Keep the established small-expression encoding. R9 is not
        // available to fixed-width or platform-specific operations, whose
        // emitter may use it as scratch. Ordinary integer/boolean operations
        // use RAX, RCX and RDX; the work meter uses R10.
        if self.count < 3
            || !expression.registers.iter().all(|kind| {
                matches!(
                    kind,
                    crate::value::ValueType::Integer | crate::value::ValueType::Boolean
                )
            })
            || expression.steps.iter().any(|step| {
                matches!(
                    step.kind,
                    Operation::Native { .. }
                        | Operation::FixedCast { .. }
                        | Operation::FixedIntrinsic { .. }
                        | Operation::AddressOf { .. }
                )
            })
        {
            return;
        }
        blocked.insert(first);
        self.r9 = blocked.first_free().filter(|&slot| slot < self.count);
        if let Some(second) = self.r9 {
            blocked.insert(second);
            // One extra volatile ABI register can hold a third temporary
            // without requiring callee-saved prologue/epilogue changes.
            // The same conservative operation whitelist protects R8 and R9.
            if self.count >= 4 {
                self.r8 = blocked.first_free().filter(|&slot| slot < self.count);
            }
        }
    }

    fn call_blocked_slots(&self, expression: &ScalarExpressionIr) -> Option<RegisterSet> {
        if !expression
            .steps
            .iter()
            .any(|step| matches!(step.kind, Operation::Call { .. }))
        {
            // The verified stack-coloring already separates simultaneous
            // lifetimes. Without calls, the emitter preserves R11.
            return Some(RegisterSet::EMPTY);
        }

        let mut live = RegisterSet::EMPTY;
        let mut blocked = RegisterSet::EMPTY;
        for register in expression.results() {
            live.insert(register);
        }
        // Allocation failure retains the original stack-only layout.
        let mut targets = LivenessTargets::new(expression).ok()?;
        targets.save(expression.steps.len(), live);
        for (pc, step) in expression.steps.iter().enumerate().rev() {
            live = targets.outgoing(pc, &step.kind, live).ok()?;
            let (writes, reads, arguments) = step.kind.register_accesses();
            // Kill definitions before testing the call boundary: the newly
            // defined result is not a value surviving the call itself.
            for dst in writes.into_iter().flatten() {
                live.remove(dst);
            }
            let inputs = reads.into_iter().flatten().chain(arguments.iter().copied());
            if matches!(step.kind, Operation::Call { .. }) {
                // Block entire physical slot groups, not only virtual values.
                // A different lifetime sharing the slot must not promote it.
                for register in live
                    .members()
                    .chain(inputs.clone())
                    .chain(writes.into_iter().flatten())
                {
                    blocked.insert(self.slot(register).ok()?);
                }
            }
            for src in inputs {
                live.insert(src);
            }
            targets.save(pc, live);
        }
        Some(blocked)
    }

    pub(super) fn has_branches(&self) -> bool {
        self.has_branches
    }

    pub(super) fn count(&self) -> usize {
        self.count
            - usize::from(self.r11.is_some())
            - usize::from(self.r9.is_some())
            - usize::from(self.r8.is_some())
    }

    fn slot(&self, register: usize) -> Result<usize, Diagnostic> {
        self.slots
            .get(register)
            .copied()
            .filter(|slot| *slot < self.count)
            .ok_or_else(failure)
    }

    pub(super) fn borrowed_local(&self, register: usize) -> Option<usize> {
        self.local_lanes.get(register).copied().flatten()
    }

    pub(super) fn home(&self, register: usize) -> Result<TemporaryHome, Diagnostic> {
        let slot = self.slot(register)?;
        if self.r11 == Some(slot) {
            return Ok(TemporaryHome::R11);
        }
        if self.r9 == Some(slot) {
            return Ok(TemporaryHome::R9);
        }
        if self.r8 == Some(slot) {
            return Ok(TemporaryHome::R8);
        }
        let removed = usize::from(self.r11.is_some_and(|promoted| promoted < slot))
            + usize::from(self.r9.is_some_and(|promoted| promoted < slot))
            + usize::from(self.r8.is_some_and(|promoted| promoted < slot));
        Ok(TemporaryHome::Stack(slot - removed))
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
        TemporaryLayout::plan_verified(expression)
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
    fn borrowed_lanes_do_not_consume_temporary_slots() {
        let mut ir = ScalarExpressionIr {
            registers: vec![ValueType::Integer; 4],
            slots: vec![ValueType::Integer; 3],
            root: 3,
            result_width: 1,
            steps: [
                Operation::Load { dst: 0, slot: 0 },
                Operation::Load { dst: 1, slot: 1 },
                Operation::Work,
                Operation::Load { dst: 2, slot: 2 },
                Operation::Index {
                    dst: 3,
                    index: 0,
                    elements: vec![1, 2],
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
        assert_eq!(layout.count(), 2);
        assert_eq!(layout.borrowed_local(0), None);
        assert_eq!(layout.borrowed_local(1), Some(1));
        assert_eq!(layout.borrowed_local(2), Some(2));
        assert!(layout.home(1).is_err());
        assert!(layout.home(2).is_err());

        ir.steps.insert(
            4,
            Instruction {
                kind: Operation::Load { dst: 1, slot: 0 },
                span: Span::default(),
            },
        );
        let layout = plan(&ir).unwrap();
        assert_eq!(layout.borrowed_local(1), None);
        assert_eq!(layout.borrowed_local(2), Some(2));
        assert_eq!(layout.count(), 3);

        let Operation::Index { index, .. } = &mut ir.steps[5].kind else {
            unreachable!()
        };
        *index = 2;
        let layout = plan(&ir).unwrap();
        assert_eq!(layout.borrowed_local(2), None);
        assert!(layout.home(2).is_ok());
    }

    #[test]
    fn conditional_index_lanes_borrow_in_call_free_expressions() {
        let source = "pure funcra entry(mode: integer, index: integer) -> integer {
            bind values = [array: 11, 23, 37, 51];
            return if mode > 0 { values[index] } else { index };
        }";
        let resolved = crate::compile(source).unwrap();
        let program = ScalarProgramIr::lower_bounded_integer_function(&resolved, 16).unwrap();
        let ir = program
            .operations()
            .iter()
            .find_map(|step| match &step.kind {
                ProgramOp::Return { value } => Some(value.clone()),
                _ => None,
            })
            .expect("compiled return expression");
        assert!(ir
            .steps
            .iter()
            .any(|step| matches!(step.kind, Operation::Branch { .. })));
        let layout = plan(&ir).unwrap();
        let elements = ir
            .steps
            .iter()
            .find_map(|step| match &step.kind {
                Operation::Index { elements, .. } => Some(elements),
                _ => None,
            })
            .expect("conditional array access lowers to Index");
        assert_eq!(elements.len(), 4);
        assert!(elements.iter().all(|&element| {
            layout.borrowed_local(element).is_some() && layout.home(element).is_err()
        }));
        assert!(layout.home(ir.root).is_ok());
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
        assert!(expression.registers.len() > 400);
        assert_eq!(layout, plan(&expression).unwrap());
        assert!(layout.slot(expression.root).is_ok());
        assert!(layout.slot(usize::MAX).is_err());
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
        assert_eq!(layout, plan(expression).unwrap());
        let mut allocated = plan(expression).unwrap();
        allocated.allocate_registers(expression);
        assert_eq!(allocated.count(), layout.count() - 2);
        assert_eq!(allocated.home(0).unwrap(), TemporaryHome::R11);
    }

    #[test]
    fn distinct_binary_operands_and_destination_do_not_alias() {
        let expression =
            expression("pure funcra f(x: integer) -> integer { return (x + 2) * (x - 3); }");
        let mut layout = plan(&expression).unwrap();
        layout.allocate_registers(&expression);
        assert_eq!(layout.count(), 1);
        assert_eq!(layout.home(0).unwrap(), TemporaryHome::R11);
        assert!((0..expression.registers.len())
            .any(|register| layout.home(register).ok() == Some(TemporaryHome::R9)));
        assert!((0..expression.registers.len())
            .any(|register| layout.home(register).ok() == Some(TemporaryHome::R8)));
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
    fn dead_move_sources_reuse_physical_slots() {
        let ir = straight_line_calls(
            vec![
                Operation::Integer { dst: 0, value: 7 },
                Operation::Move { dst: 1, src: 0 },
                Operation::Move { dst: 2, src: 1 },
            ],
            2,
        );
        let layout = plan(&ir).unwrap();
        assert_eq!(layout.count(), 1);
        assert_eq!(layout.slot(0), layout.slot(1));
        assert_eq!(layout.slot(1), layout.slot(2));
        let mut allocated = plan(&ir).unwrap();
        allocated.allocate_registers(&ir);
        assert_eq!(allocated.count(), 0);
        assert_eq!(allocated.home(0).unwrap(), TemporaryHome::R11);
        assert_eq!(allocated.home(2).unwrap(), TemporaryHome::R11);
    }

    #[test]
    fn live_move_sources_must_not_alias_their_destinations() {
        let ir = straight_line_calls(
            vec![
                Operation::Integer { dst: 0, value: 7 },
                Operation::Move { dst: 1, src: 0 },
                Operation::Binary {
                    dst: 2,
                    left: 0,
                    right: 1,
                    op: crate::ast::BinaryOperator::Add,
                },
            ],
            2,
        );
        let layout = plan(&ir).unwrap();
        assert_ne!(layout.slot(0), layout.slot(1));
    }

    #[test]
    fn conditional_move_coalescing_respects_successor_liveness() {
        let mut ir = straight_line_calls(
            vec![
                Operation::Boolean {
                    dst: 0,
                    value: true,
                },
                Operation::Integer { dst: 1, value: 7 },
                Operation::Branch {
                    condition: 0,
                    when_true: true,
                    target: 5,
                },
                Operation::Move { dst: 2, src: 1 },
                Operation::Jump { target: 6 },
                Operation::Move { dst: 2, src: 1 },
                Operation::Move { dst: 3, src: 2 },
            ],
            3,
        );
        ir.registers[0] = ValueType::Boolean;
        let layout = plan(&ir).unwrap();
        assert_eq!(layout.slot(2), layout.slot(3));
        assert_ne!(layout.slot(0), layout.slot(1));
    }

    fn straight_line_calls(operations: Vec<Operation>, root: usize) -> ScalarExpressionIr {
        ScalarExpressionIr {
            registers: vec![ValueType::Integer; root + 1],
            slots: Vec::new(),
            root,
            result_width: 1,
            steps: operations
                .into_iter()
                .map(|kind| Instruction {
                    kind,
                    span: Span::default(),
                })
                .collect(),
        }
    }

    #[test]
    fn call_aware_allocation_can_promote_a_nonzero_slot() {
        let ir = straight_line_calls(
            vec![
                Operation::Integer { dst: 0, value: 7 },
                Operation::Call {
                    dst: 1,
                    callee: 0,
                    arguments: vec![0],
                },
                Operation::Integer { dst: 2, value: 5 },
                Operation::Binary {
                    dst: 3,
                    left: 1,
                    right: 2,
                    op: crate::ast::BinaryOperator::Add,
                },
            ],
            3,
        );
        let mut layout = TemporaryLayout::plan_verified(&ir).unwrap();
        assert_eq!(layout.count(), 3);
        layout.allocate_registers(&ir);
        assert_eq!(layout.count(), 2);
        assert_eq!(layout.home(0).unwrap(), TemporaryHome::Stack(0));
        assert_eq!(layout.home(1).unwrap(), TemporaryHome::Stack(1));
        assert_eq!(layout.home(2).unwrap(), TemporaryHome::Stack(0));
        assert_eq!(layout.home(3).unwrap(), TemporaryHome::R11);
        layout.allocate_registers(&ir);
        assert_eq!(layout.count(), 2);
    }

    #[test]
    fn call_aware_allocation_preserves_values_live_across_call() {
        let ir = straight_line_calls(
            vec![
                Operation::Integer { dst: 0, value: 7 },
                Operation::Integer { dst: 1, value: 5 },
                Operation::Call {
                    dst: 2,
                    callee: 0,
                    arguments: vec![1],
                },
                Operation::Binary {
                    dst: 3,
                    left: 0,
                    right: 2,
                    op: crate::ast::BinaryOperator::Add,
                },
            ],
            3,
        );
        let mut layout = TemporaryLayout::plan_verified(&ir).unwrap();
        assert_eq!(layout.count(), 3);
        layout.allocate_registers(&ir);
        // Every slot group contains a call operand, result or survivor.
        assert_eq!(layout.count(), 3);
        for register in 0..4 {
            assert!(matches!(
                layout.home(register).unwrap(),
                TemporaryHome::Stack(_)
            ));
        }
    }

    #[test]
    fn multiple_calls_accumulate_slot_restrictions() {
        let ir = straight_line_calls(
            vec![
                Operation::Call {
                    dst: 0,
                    callee: 0,
                    arguments: vec![],
                },
                Operation::Call {
                    dst: 1,
                    callee: 0,
                    arguments: vec![],
                },
                Operation::Binary {
                    dst: 2,
                    left: 0,
                    right: 1,
                    op: crate::ast::BinaryOperator::Add,
                },
            ],
            2,
        );
        let mut layout = TemporaryLayout::plan_verified(&ir).unwrap();
        layout.allocate_registers(&ir);
        assert_eq!(layout.count(), 2);
        assert_eq!(layout.home(0).unwrap(), TemporaryHome::Stack(0));
        assert_eq!(layout.home(1).unwrap(), TemporaryHome::Stack(1));
        assert_eq!(layout.home(2).unwrap(), TemporaryHome::R11);
    }

    #[test]
    fn liveness_stores_only_distinct_non_fallthrough_targets() {
        let mut operations = vec![
            Operation::Boolean {
                dst: 0,
                value: false,
            },
            Operation::Branch {
                condition: 0,
                when_true: true,
                target: 2,
            },
            Operation::Branch {
                condition: 0,
                when_true: true,
                target: 515,
            },
            Operation::Branch {
                condition: 0,
                when_true: false,
                target: 515,
            },
        ];
        operations.extend((0..511).map(|_| Operation::Work));
        let ir = straight_line_calls(operations, 0);
        let mut targets = LivenessTargets::new(&ir).unwrap();
        assert_eq!(ir.steps.len(), 515);
        assert_eq!(targets.states.len(), 1);
        assert!(targets.slot[2].is_none());
        let mut terminal = RegisterSet::EMPTY;
        terminal.insert(0);
        targets.save(ir.steps.len(), terminal);
        assert!(targets
            .outgoing(2, &ir.steps[2].kind, RegisterSet::EMPTY)
            .unwrap()
            .contains(0));
        assert!(targets
            .outgoing(1, &ir.steps[1].kind, RegisterSet::EMPTY)
            .unwrap()
            .first_free()
            .is_some_and(|slot| slot == 0));
    }

    #[test]
    fn branch_call_restrictions_include_live_values_at_the_join() {
        let mut ir = straight_line_calls(
            vec![
                Operation::Integer { dst: 0, value: 7 },
                Operation::Boolean {
                    dst: 1,
                    value: true,
                },
                Operation::Branch {
                    condition: 1,
                    when_true: true,
                    target: 5,
                },
                Operation::Integer { dst: 2, value: 3 },
                Operation::Jump { target: 6 },
                Operation::Call {
                    dst: 2,
                    callee: 0,
                    arguments: vec![],
                },
                Operation::Binary {
                    dst: 3,
                    left: 0,
                    right: 2,
                    op: crate::ast::BinaryOperator::Add,
                },
            ],
            3,
        );
        ir.registers[1] = ValueType::Boolean;
        let mut layout = TemporaryLayout::plan_verified(&ir).unwrap();
        let count = layout.count();
        layout.allocate_registers(&ir);
        assert_eq!(layout.count(), count - 1);
        assert!(matches!(layout.home(0).unwrap(), TemporaryHome::Stack(_)));
        assert!(matches!(layout.home(2).unwrap(), TemporaryHome::Stack(_)));
        assert_eq!(layout.home(3).unwrap(), TemporaryHome::R11);
    }

    #[test]
    fn branch_call_does_not_block_a_value_killed_before_the_join() {
        let mut ir = straight_line_calls(
            vec![
                Operation::Integer { dst: 0, value: 7 },
                Operation::Boolean {
                    dst: 1,
                    value: true,
                },
                Operation::Branch {
                    condition: 1,
                    when_true: true,
                    target: 5,
                },
                Operation::Call {
                    dst: 2,
                    callee: 0,
                    arguments: vec![],
                },
                Operation::Jump { target: 6 },
                Operation::Move { dst: 2, src: 0 },
                Operation::Integer { dst: 3, value: 4 },
                Operation::Binary {
                    dst: 4,
                    left: 2,
                    right: 3,
                    op: crate::ast::BinaryOperator::Add,
                },
            ],
            4,
        );
        ir.registers[1] = ValueType::Boolean;
        let mut layout = TemporaryLayout::plan_verified(&ir).unwrap();
        // The source dies when the selected branch copies it. Coalescing
        // may share the source and call-result slot, but any slot holding
        // a call result must stay in memory at the call site.
        assert_eq!(layout.slot(0).unwrap(), layout.slot(2).unwrap());
        let blocked = layout.call_blocked_slots(&ir).unwrap();
        assert!(blocked.contains(layout.slot(2).unwrap()));
        let count = layout.count();
        layout.allocate_registers(&ir);
        assert_eq!(layout.count(), count - 2);
        assert!(matches!(layout.home(0).unwrap(), TemporaryHome::Stack(_)));
        assert!(matches!(layout.home(2).unwrap(), TemporaryHome::Stack(_)));
        assert_eq!(layout.home(4).unwrap(), TemporaryHome::R9);
    }

    // Deliberately use independent set operations and enumerate complete
    // paths rather than repeating the allocator's reverse CFG dataflow.
    fn path_liveness(ir: &ScalarExpressionIr, pc: usize) -> Vec<BTreeSet<usize>> {
        if pc == ir.steps.len() {
            return vec![ir.results().collect()];
        }
        let operation = &ir.steps[pc].kind;
        let (next, alternative) = operation.successors(pc);
        let mut paths = path_liveness(ir, next);
        if let Some(target) = alternative {
            paths.extend(path_liveness(ir, target));
        }
        let (writes, reads, arguments) = operation.register_accesses();
        for path in &mut paths {
            for dst in writes.into_iter().flatten() {
                path.remove(&dst);
            }
            path.extend(reads.into_iter().flatten());
            path.extend(arguments.iter().copied());
        }
        paths
    }

    fn sample(seed: &mut u64, bound: usize) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((*seed >> 32) as usize) % bound
    }

    #[test]
    fn call_blocked_slots_match_independent_path_oracle() {
        let mut seed = 0x7363_6172_705f_6972;
        for case in 0..1024 {
            // Initialize every register so all forward paths have valid
            // operands. The bool register is never used as an integer.
            let mut operations: Vec<_> = (0..5)
                .map(|dst| Operation::Integer {
                    dst,
                    value: dst as i64,
                })
                .collect();
            operations.push(Operation::Boolean {
                dst: 5,
                value: case % 2 == 0,
            });
            let end = operations.len() + 8;
            while operations.len() < end {
                let pc = operations.len();
                let dst = sample(&mut seed, 5);
                let src = sample(&mut seed, 5);
                let choice = sample(&mut seed, 6);
                let target = pc + 1 + sample(&mut seed, end - pc);
                let operation = match choice {
                    0 => Operation::Branch {
                        condition: 5,
                        when_true: true,
                        target,
                    },
                    1 => Operation::Jump { target },
                    2 => Operation::Call {
                        dst,
                        callee: 0,
                        arguments: vec![src],
                    },
                    3 => Operation::Move { dst, src },
                    4 => Operation::Integer {
                        dst,
                        value: case as i64,
                    },
                    _ => Operation::Work,
                };
                operations.push(operation);
            }
            let mut ir = straight_line_calls(operations, 4);
            ir.registers.push(ValueType::Boolean);
            let mut layout = TemporaryLayout::plan_verified(&ir).unwrap();
            let mut expected = BTreeSet::new();
            for (pc, step) in ir.steps.iter().enumerate() {
                if let Operation::Call {
                    dst, ref arguments, ..
                } = step.kind
                {
                    for mut live in path_liveness(&ir, pc + 1) {
                        // Both the destination and all call operands require
                        // stack homes in the current native call emitter.
                        live.insert(dst);
                        live.extend(arguments.iter().copied());
                        expected.extend(live.into_iter().map(|reg| layout.slot(reg).unwrap()));
                    }
                }
            }
            let actual: BTreeSet<_> = layout.call_blocked_slots(&ir).unwrap().members().collect();
            assert_eq!(actual, expected, "case {case}");
            layout.allocate_registers(&ir);
            let mut stack = BTreeSet::new();
            for reg in 0..ir.registers.len() {
                let home = layout.home(reg).unwrap();
                if expected.contains(&layout.slot(reg).unwrap()) {
                    assert!(matches!(home, TemporaryHome::Stack(_)), "case {case}");
                }
                if let TemporaryHome::Stack(slot) = home {
                    stack.insert(slot);
                }
            }
            assert_eq!(
                stack.into_iter().collect::<Vec<_>>(),
                (0..layout.count()).collect::<Vec<_>>(),
                "case {case}",
            );
        }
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
        // The final move consumes source 3. It may therefore reuse the
        // destination's home without changing either execution path.
        assert_eq!(layout.slot(0).unwrap(), layout.slot(3).unwrap());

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
}
