//! Definite scalar-slot initialization across all reachable statement edges.
//!
//! The type/shape verifier checks every operation first. This analysis adds
//! a bounded meet-over-paths check: a load is valid only when every possible
//! predecessor has initialized the slot since its most recent retirement.
//! It never executes user expressions or assumes a branch's runtime value.

use super::{C11OutputArgument, ProgramOp, ScalarProgramIr};
use crate::{
    diagnostics::{Diagnostic, Span},
    scalar_ir::{invalid, Operation, ScalarExpressionIr},
};
use std::collections::VecDeque;

/// At most 256 scalar slots are permitted by the independent shape gate.
/// Four machine words bound memory and avoid source-controlled allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotSet([u64; 4]);

impl SlotSet {
    pub(super) fn empty() -> Self {
        Self([0; 4])
    }

    pub(super) fn contains(self, slot: usize) -> bool {
        self.0
            .get(slot / 64)
            .is_some_and(|word| word & (1_u64 << (slot % 64)) != 0)
    }

    pub(super) fn insert(&mut self, slot: usize) {
        if let Some(word) = self.0.get_mut(slot / 64) {
            *word |= 1_u64 << (slot % 64);
        }
    }

    /// Occupy a contiguous, bounded stack lane interval using whole words.
    pub(super) fn insert_range(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        if end - start == 1 {
            self.insert(start);
            return;
        }
        let first = start / 64;
        let last = (end - 1) / 64;
        for (index, word) in self
            .0
            .iter_mut()
            .enumerate()
            .skip(first)
            .take(last - first + 1)
        {
            let origin = index * 64;
            let lower = start.saturating_sub(origin).min(64);
            let upper = end.saturating_sub(origin).min(64);
            if lower < upper {
                let through_upper = u64::MAX >> (64 - upper);
                *word |= through_upper & (u64::MAX << lower);
            }
        }
    }

    /// Find the first occupied or vacant lane without examining its
    /// preceding lanes one by one. The universe is exactly 256 lanes.
    pub(super) fn next_matching(self, start: usize, occupied: bool) -> Option<usize> {
        self.0
            .iter()
            .enumerate()
            .skip(start / 64)
            .find_map(|(index, &word)| {
                let origin = index * 64;
                let lower = start.saturating_sub(origin);
                let candidates = (if occupied { word } else { !word }) & (u64::MAX << lower);
                (candidates != 0).then(|| origin + candidates.trailing_zeros() as usize)
            })
    }

    fn remove(&mut self, slot: usize) {
        if let Some(word) = self.0.get_mut(slot / 64) {
            *word &= !(1_u64 << (slot % 64));
        }
    }

    fn intersect(self, other: Self) -> Self {
        let mut result = self;
        for (word, next) in result.0.iter_mut().zip(other.0) {
            *word &= next;
        }
        result
    }

    pub(super) fn union(mut self, other: Self) -> Self {
        for (word, next) in self.0.iter_mut().zip(other.0) {
            *word |= next;
        }
        self
    }

    pub(super) fn without(mut self, other: Self) -> Self {
        for (word, next) in self.0.iter_mut().zip(other.0) {
            *word &= !next;
        }
        self
    }

    pub(super) fn members(self) -> impl Iterator<Item = usize> {
        self.0
            .into_iter()
            .enumerate()
            .flat_map(|(index, mut bits)| {
                std::iter::from_fn(move || {
                    if bits == 0 {
                        return None;
                    }
                    let lowest = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    Some(index * 64 + lowest)
                })
            })
    }
}

fn join(
    target: usize,
    incoming: SlotSet,
    states: &mut [Option<SlotSet>],
    queued: &mut [bool],
    work: &mut VecDeque<usize>,
) {
    let combined = match states[target] {
        Some(known) => known.intersect(incoming),
        None => incoming,
    };
    if states[target] != Some(combined) {
        states[target] = Some(combined);
        if !queued[target] {
            work.push_back(target);
            queued[target] = true;
        }
    }
}

fn needs_slot(known: SlotSet, slot: usize, span: Span) -> Result<(), Diagnostic> {
    if known.contains(slot) {
        Ok(())
    } else {
        Err(invalid(span))
    }
}

fn needs_expression(known: SlotSet, expression: &ScalarExpressionIr) -> Result<(), Diagnostic> {
    for instruction in &expression.steps {
        if let Operation::Load { slot, .. } = instruction.kind {
            needs_slot(known, slot, instruction.span)?;
        }
    }
    Ok(())
}

impl ScalarProgramIr {
    /// Verify initializations without evaluating any branch or loop. A
    /// conditional's two successors are both possible; loops reach a fixed
    /// point by intersecting guaranteed slots on every incoming edge.
    ///
    /// A slot can become initialized only after Store/Update/RepeatInit,
    /// and becomes unavailable at Retire/LoopControl retirement. All reads
    /// use the *incoming* state, before the current operation's writes.
    pub(super) fn verify_definite_slots(&self) -> Result<(), Diagnostic> {
        let len = self.steps.len();
        let mut states = vec![None; len + 1];
        let mut queued = vec![false; len + 1];
        let mut pending = VecDeque::new();
        let mut entry = SlotSet::empty();
        for slot in 0..self.parameters() {
            entry.insert(slot);
        }
        states[0] = Some(entry);
        queued[0] = true;
        pending.push_back(0);

        while let Some(pc) = pending.pop_front() {
            queued[pc] = false;
            if pc == len {
                continue;
            }
            let mut next = states[pc].ok_or_else(|| invalid(self.steps[pc].span))?;
            let step = &self.steps[pc].kind;
            match step {
                ProgramOp::Store { slot, value } | ProgramOp::ReturnThrough { slot, value, .. } => {
                    for local in *slot..*slot + value.result_width {
                        next.insert(local);
                    }
                }
                ProgramOp::Destructure { stores, .. } => {
                    for (slot, source) in stores {
                        next.insert_range(*slot, *slot + source.len());
                    }
                }
                ProgramOp::Update { slot, .. } => {
                    next.insert(*slot);
                }
                ProgramOp::RepeatInit {
                    count_slot,
                    index_slot,
                    ..
                } => {
                    next.insert(*count_slot);
                    next.insert(*index_slot);
                }
                ProgramOp::RepeatNext { index_slot } => {
                    next.insert(*index_slot);
                }
                ProgramOp::Retire { slots } | ProgramOp::LoopControl { retire: slots, .. } => {
                    for slot in slots {
                        next.remove(*slot);
                    }
                }
                _ => {}
            }
            for target in step.successors(pc) {
                join(target, next, &mut states, &mut queued, &mut pending);
            }
        }

        if self.is_function() && states[len].is_some() {
            return Err(invalid(Span::default()));
        }

        // Reads are validated after the fixed point, not while states can
        // still shrink due to a backward edge. Unreachable instructions have
        // already passed the independent structural/type verifier.
        for (pc, instruction) in self.steps.iter().enumerate() {
            let Some(known) = states[pc] else {
                continue;
            };
            let span = instruction.span;
            match &instruction.kind {
                ProgramOp::Return { value }
                | ProgramOp::ReturnThrough { value, .. }
                | ProgramOp::Store { value, .. }
                | ProgramOp::Destructure { value, .. }
                | ProgramOp::RepeatInit { count: value, .. }
                | ProgramOp::Assert { condition: value }
                | ProgramOp::Require { condition: value }
                | ProgramOp::Ensure { condition: value }
                | ProgramOp::MatchBoolean { value, .. }
                | ProgramOp::MatchInteger { value, .. }
                | ProgramOp::PrintValue { value }
                | ProgramOp::Evaluate { value } => needs_expression(known, value)?,
                ProgramOp::TupleSet { slot, value, .. } => {
                    for lane in *slot..*slot + self.slot_widths[*slot] {
                        needs_slot(known, lane, span)?;
                    }
                    needs_expression(known, value)?;
                }
                ProgramOp::C11Output { arguments, .. } => {
                    for argument in arguments {
                        if let C11OutputArgument::Scalar(value) = argument {
                            needs_expression(known, value)?;
                        }
                    }
                }
                ProgramOp::Update { slot, value, .. } => {
                    needs_slot(known, *slot, span)?;
                    needs_expression(known, value)?;
                }
                ProgramOp::RepeatGuard {
                    count_slot,
                    index_slot,
                    ..
                } => {
                    needs_slot(known, *count_slot, span)?;
                    needs_slot(known, *index_slot, span)?;
                }
                ProgramOp::RepeatNext { index_slot } => {
                    needs_slot(known, *index_slot, span)?;
                }
                ProgramOp::JumpIfFalse { condition, .. } => {
                    needs_expression(known, condition)?;
                }
                ProgramOp::ReturnResult { slot } => needs_slot(known, *slot, span)?,
                ProgramOp::Jump { .. }
                | ProgramOp::LoopControl { .. }
                | ProgramOp::Retire { .. }
                | ProgramOp::PrintLiteral { .. }
                | ProgramOp::NativeStatement(_) => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compile, diagnostics::DiagnosticKind, native_preflight};

    fn verified(source: &str) -> ScalarProgramIr {
        let program = compile(source).unwrap();
        native_preflight::inspect(&program).unwrap();
        ScalarProgramIr::lower(&program).unwrap()
    }

    fn assert_rejected(ir: &ScalarProgramIr) {
        assert_eq!(
            ir.verify().unwrap_err().kind,
            DiagnosticKind::NativeUnsupported,
        );
    }

    #[test]
    fn mask_handles_all_four_word_boundaries() {
        let mut known = SlotSet::empty();
        for slot in [0, 63, 64, 127, 128, 191, 192, 255] {
            known.insert(slot);
            assert!(known.contains(slot));
        }
        assert!(!known.contains(256));
        known.remove(64);
        known.remove(255);
        assert!(!known.contains(64));
        assert!(!known.contains(255));
        assert!(known.contains(63));
        assert!(known.contains(192));
        let only_63 = SlotSet([1_u64 << 63, 0, 0, 0]);
        assert_eq!(known.intersect(only_63), only_63);
    }

    #[test]
    fn valid_nested_control_flow_preserves_lexical_bindings() {
        for source in [
            "",
            "print(42);",
            "var n=0; while n<4 { n+=1; if n==2 { continue; } print(n); }",
            "var total=0; repeat 5 as i { total+=i; } print(total);",
            "repeat 3 as i { repeat i as j { print(i+j); } }",
            "var x=1; if true { x=2; } else { x=3; } print(x);",
            "repeat 3 as i { if i==1 { break; } print(i); }",
            "var x=1; { bind y=x; print(y); } print(x);",
            "var x=0; while x<2 { { bind y=x; print(y); } x+=1; }",
            "if false { bind skipped=1; print(skipped); } print(9);",
        ] {
            verified(source).verify().unwrap();
        }
    }

    #[test]
    fn skip_initial_store_is_rejected_at_later_read() {
        let mut ir = verified("var x=7; print(x);");
        if let Some(first) = ir.steps.first_mut() {
            first.kind = ProgramOp::Jump { target: 1 };
        }
        assert_rejected(&ir);
    }

    #[test]
    fn skip_initial_store_is_rejected_at_later_c11_output_argument() {
        let source = "var x=7; write(1, \"text\", x);";
        let resolved = compile(source).unwrap();
        native_preflight::inspect_c11(&resolved).unwrap();
        let mut ir = ScalarProgramIr::lower(&resolved).unwrap();
        ir.steps[0].kind = ProgramOp::Jump { target: 1 };
        let error = ir.verify().unwrap_err();
        let load = source.rfind('x').unwrap();
        assert_eq!(error.span, Span::new(load, load + 1));
    }

    #[test]
    fn boolean_match_verifies_both_branch_edges_and_subject_initialization() {
        let source = "var b=true; match on b { case false { print(1); } case true { print(2); } }";
        let resolved = compile(source).unwrap();
        native_preflight::inspect_c11(&resolved).unwrap();
        let mut ir = ScalarProgramIr::lower(&resolved).unwrap();
        let ProgramOp::MatchBoolean {
            on_false, on_true, ..
        } = ir.steps[1].kind
        else {
            panic!("expected boolean dispatch");
        };
        let exits: Vec<_> = ir.steps[1].kind.successors(1).collect();
        assert_eq!(exits, [on_false, on_true]);
        ir.steps[0].kind = ProgramOp::Jump { target: 1 };
        let error = ir.verify().unwrap_err();
        let start = source.find("on b").unwrap() + 3;
        assert_eq!(error.span, Span::new(start, start + 1));
    }

    #[test]
    fn uninitialized_branch_join_is_rejected() {
        let mut ir = verified("var x=0; if true { x=1; } print(x);");
        if let Some(first) = ir.steps.first_mut() {
            first.kind = ProgramOp::Jump { target: 1 };
        }
        // One branch writes x, the other does not.
        assert_rejected(&ir);
    }

    #[test]
    fn retirement_cannot_clear_a_later_read_binding() {
        let mut ir = verified("var x=1; { bind y=x; print(y); } print(x);");
        let slot = ir
            .steps
            .iter()
            .find_map(|step| match step.kind {
                ProgramOp::Store { slot, .. } => Some(slot),
                _ => None,
            })
            .unwrap();
        let retired = ir
            .steps
            .iter_mut()
            .find_map(|step| match &mut step.kind {
                ProgramOp::Retire { slots } => Some(slots),
                _ => None,
            })
            .unwrap();
        retired.push(slot);
        assert_rejected(&ir);
    }

    #[test]
    fn repeat_guard_requires_prior_initialization() {
        let mut ir = verified("repeat 2 as i { print(i); }");
        let initialization = ir
            .steps
            .iter_mut()
            .find(|step| matches!(step.kind, ProgramOp::RepeatInit { .. }))
            .unwrap();
        initialization.kind = ProgramOp::Jump { target: 1 };
        assert_rejected(&ir);
    }

    #[test]
    fn repeat_exit_rejects_reads_of_retired_loop_state() {
        let source = "pure funcra f(n: integer) -> integer {
            repeat n as i { if i == 1 { break; } }
            return n;
        }";
        let resolved = compile(source).unwrap();
        let ir = ScalarProgramIr::lower_bounded_integer_function(&resolved, 16).unwrap();
        let (count_slot, index_slot) = ir
            .steps
            .iter()
            .find_map(|step| match step.kind {
                ProgramOp::RepeatInit {
                    count_slot,
                    index_slot,
                    ..
                } => Some((count_slot, index_slot)),
                _ => None,
            })
            .unwrap();
        for retired in [count_slot, index_slot] {
            let mut malformed = ir.clone();
            let value = malformed
                .steps
                .iter_mut()
                .find_map(|step| match &mut step.kind {
                    ProgramOp::Return { value } => Some(value),
                    _ => None,
                })
                .unwrap();
            let load = value
                .steps
                .iter_mut()
                .find(|step| matches!(step.kind, Operation::Load { .. }))
                .unwrap();
            let Operation::Load { slot, .. } = &mut load.kind else {
                unreachable!()
            };
            *slot = retired;
            let span = load.span;
            let error = malformed.verify().unwrap_err();
            assert_eq!(error.kind, DiagnosticKind::NativeUnsupported);
            assert_eq!(error.span, span);
        }
    }

    #[test]
    fn update_requires_initialized_lhs_even_with_valid_rhs() {
        let mut ir = verified("var x=1; x+=1;");
        ir.steps[0].kind = ProgramOp::Jump { target: 1 };
        assert_rejected(&ir);
    }
}
