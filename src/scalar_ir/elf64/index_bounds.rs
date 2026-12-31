//! Eliminate only bounds checks already proved by successful predecessors.
//!
//! This is an optional must-analysis over verified, forward-only expression
//! IR. It cannot move a check or a work charge, and a join keeps a bound
//! only when every incoming path has established it.
use super::{Operation, ScalarExpressionIr};
use std::collections::HashMap;

const UNKNOWN: u8 = u8::MAX;
const MAX_BOUND: usize = super::super::aggregates::MAX_AGGREGATE_LANES;
const MAX_SNAPSHOT_BYTES: usize = 512 * 1024;
const MAX_FACT_VISITS: usize = 256 * 1024;

fn bound(value: usize) -> Option<u8> {
    let value = u8::try_from(value).ok()?;
    (usize::from(value) <= MAX_BOUND && value < UNKNOWN).then_some(value)
}

fn tighter(old: u8, new: u8) -> u8 {
    old.min(new)
}

// A unique local Load can establish the same fact for later Loads of that
// local, including repeated source indexes lowered to different registers.
// An expression has no local stores. Nevertheless, do not infer this
// equivalence when an address is taken or a platform operation is present:
// such operations may inspect or manipulate memory outside ordinary scalar
// evaluation. Calls similarly disable local facts, while their verified
// preserved virtual-register values remain usable.
fn immutable_sources(expr: &ScalarExpressionIr) -> Vec<Option<usize>> {
    if expr.steps.iter().any(|step| {
        matches!(
            step.kind,
            Operation::AddressOf { .. } | Operation::Native { .. } | Operation::Call { .. }
        )
    }) {
        return vec![None; expr.registers.len()];
    }
    let mut defined = vec![false; expr.registers.len()];
    let mut sources = vec![None; expr.registers.len()];
    for step in &expr.steps {
        for dst in step.kind.register_accesses().0.into_iter().flatten() {
            sources[dst] = match step.kind {
                Operation::Load { slot, .. } if !defined[dst] => Some(slot),
                _ => None,
            };
            defined[dst] = true;
        }
    }
    sources
}

struct Pending {
    facts: HashMap<usize, Vec<u8>>,
    bytes: usize,
    visits: usize,
    byte_limit: usize,
}

impl Pending {
    fn new(byte_limit: usize, visits: usize) -> Self {
        Self {
            facts: HashMap::new(),
            bytes: 0,
            visits,
            byte_limit,
        }
    }

    fn charge(&mut self, len: usize) -> Option<()> {
        self.visits = self.visits.checked_sub(len)?;
        Some(())
    }

    fn add(&mut self, target: usize, incoming: &[u8]) -> Option<()> {
        self.charge(incoming.len())?;
        if let Some(existing) = self.facts.get_mut(&target) {
            // Max is the union of the allowed intervals [0,bound), with
            // UNKNOWN representing lack of any proven bound.
            for (left, &right) in existing.iter_mut().zip(incoming) {
                *left = (*left).max(right);
            }
            return Some(());
        }
        let cost = incoming
            .len()
            .checked_add(std::mem::size_of::<(usize, Vec<u8>)>())?;
        let bytes = self.bytes.checked_add(cost)?;
        if bytes > self.byte_limit {
            return None;
        }
        self.facts.try_reserve(1).ok()?;
        let mut snapshot = Vec::new();
        snapshot.try_reserve_exact(incoming.len()).ok()?;
        snapshot.extend_from_slice(incoming);
        self.facts.insert(target, snapshot);
        self.bytes = bytes;
        Some(())
    }

    fn take(&mut self, target: usize) -> Option<Vec<u8>> {
        let facts = self.facts.remove(&target)?;
        self.bytes -= facts.len() + std::mem::size_of::<(usize, Vec<u8>)>();
        Some(facts)
    }
}

fn plan_with_limits(
    expr: &ScalarExpressionIr,
    snapshot_limit: usize,
    visits: usize,
) -> Option<Vec<bool>> {
    if !expr
        .steps
        .iter()
        .any(|step| matches!(step.kind, Operation::Index { .. }))
    {
        return None;
    }
    // Even register snapshots need not be stable under platform memory
    // operations. Stay with the original checks for such expressions.
    if expr.steps.iter().any(|step| {
        matches!(
            step.kind,
            Operation::AddressOf { .. } | Operation::Native { .. }
        )
    }) {
        return None;
    }
    let registers = expr.registers.len();
    let sources = immutable_sources(expr);
    let width = registers.checked_add(expr.slots.len())?;
    let mut initial = Vec::new();
    initial.try_reserve_exact(width).ok()?;
    initial.resize(width, UNKNOWN);
    let mut state = Some(initial);
    let mut pending = Pending::new(snapshot_limit, visits);
    let mut omit = Vec::new();
    omit.try_reserve_exact(expr.steps.len()).ok()?;
    omit.resize(expr.steps.len(), false);

    for (pc, step) in expr.steps.iter().enumerate() {
        if let Some(incoming) = pending.take(pc) {
            state = Some(match state.take() {
                Some(mut fallthrough) => {
                    pending.charge(width)?;
                    for (left, right) in fallthrough.iter_mut().zip(incoming) {
                        *left = (*left).max(right);
                    }
                    fallthrough
                }
                None => incoming,
            });
        }
        let Some(facts) = state.as_mut() else {
            // Unreachable instructions do not establish facts.
            continue;
        };

        // Compute the result before invalidating definitions, including
        // read/overwrite forms where an input and destination coincide.
        let result = match step.kind {
            Operation::Integer { value, .. } => usize::try_from(value)
                .ok()
                .and_then(|value| value.checked_add(1))
                .and_then(bound),
            Operation::Move { src, .. } => Some(facts[src]),
            Operation::Load { dst, slot } if sources[dst] == Some(slot) => {
                Some(facts[registers + slot])
            }
            Operation::Index {
                index,
                ref elements,
                ..
            } => {
                let limit = bound(elements.len())?;
                let local = sources[index].map(|slot| registers + slot);
                let previous = local
                    .map(|slot| tighter(facts[index], facts[slot]))
                    .unwrap_or(facts[index]);
                omit[pc] = previous <= limit;
                // On the continuation, the check succeeded (or was
                // redundant). It says nothing about the selected lane.
                facts[index] = tighter(previous, limit);
                if let Some(slot) = local {
                    facts[slot] = facts[index];
                }
                None
            }
            _ => None,
        };
        let writes = step.kind.register_accesses().0;
        for dst in writes.into_iter().flatten() {
            facts[dst] = UNKNOWN;
        }
        if let (Some(dst), Some(result)) = (writes[0], result) {
            facts[dst] = result;
        }

        let (next, alternative) = step.kind.successors(pc);
        if let Some(target) = alternative.filter(|&target| target != pc + 1) {
            pending.add(target, facts)?;
        }
        if next != pc + 1 {
            // Only the forward target receives this state. No fallthrough
            // edge, so the textually following instruction inherits nothing.
            pending.add(next, facts)?;
            state = None;
        }
    }
    Some(omit)
}

/// An empty plan is the conservative fallback, not an emitter failure.
/// Compile-time memory and work are independently bounded.
pub(super) fn plan(expr: &ScalarExpressionIr) -> Vec<bool> {
    plan_with_limits(expr, MAX_SNAPSHOT_BYTES, MAX_FACT_VISITS).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{diagnostics::Span, scalar_ir::Instruction, value::ValueType};

    fn op_index(dst: usize, index: usize, len: usize) -> Operation {
        Operation::Index {
            dst,
            index,
            elements: vec![1; len],
        }
    }

    fn verified(mut instructions: Vec<Operation>) -> ScalarExpressionIr {
        // 0=index parameter, 1=aggregate element, 2=condition. Caller
        // controls later definitions, including repeated writes and joins.
        let mut prefix = vec![
            Operation::Load { dst: 0, slot: 0 },
            Operation::Integer { dst: 1, value: 8 },
            Operation::Load { dst: 2, slot: 1 },
        ];
        for instruction in &mut instructions {
            match instruction {
                Operation::Jump { target } | Operation::Branch { target, .. } => *target += 3,
                _ => {}
            }
        }
        prefix.append(&mut instructions);
        let mut registers = vec![ValueType::Integer; 8];
        registers[2] = ValueType::Boolean;
        let expr = ScalarExpressionIr {
            registers,
            slots: vec![ValueType::Integer, ValueType::Boolean],
            root: 1,
            result_width: 1,
            steps: prefix
                .into_iter()
                .map(|kind| Instruction {
                    kind,
                    span: Span::default(),
                })
                .collect(),
        };
        expr.verify().unwrap();
        expr
    }

    fn omissions(expr: &ScalarExpressionIr) -> Vec<bool> {
        let planned = plan(expr);
        expr.steps
            .iter()
            .enumerate()
            .filter_map(|(pc, step)| {
                matches!(step.kind, Operation::Index { .. }).then_some(planned[pc])
            })
            .collect()
    }

    fn branch(target: usize) -> Operation {
        Operation::Branch {
            condition: 2,
            when_true: true,
            target,
        }
    }

    #[test]
    fn tighter_bound_reuses_across_work_and_independent_local_loads() {
        let expr = verified(vec![
            op_index(3, 0, 4),
            Operation::Work,
            Operation::Load { dst: 4, slot: 0 },
            op_index(5, 4, 6),
            op_index(5, 4, 2),
            Operation::Move { dst: 6, src: 4 },
            op_index(7, 6, 3),
        ]);
        assert_eq!(omissions(&expr), [false, true, false, true]);
    }

    #[test]
    fn writing_index_kills_fact_even_when_the_write_is_a_lane_selection() {
        let expr = verified(vec![
            op_index(3, 0, 3),
            Operation::Move { dst: 0, src: 1 },
            op_index(0, 0, 3),
            op_index(4, 0, 3),
        ]);
        assert_eq!(omissions(&expr), [false, false, false]);
    }

    #[test]
    fn branch_join_takes_worst_bound_not_the_last_arm_or_smallest_bound() {
        let expr = verified(vec![
            branch(3),
            op_index(3, 0, 2),
            Operation::Jump { target: 4 },
            op_index(3, 0, 5),
            op_index(4, 0, 3),
            op_index(5, 0, 5),
        ]);
        assert_eq!(omissions(&expr), [false, false, false, true]);
    }

    #[test]
    fn conditional_bypass_does_not_inherit_a_check() {
        let expr = verified(vec![
            branch(2),
            op_index(3, 0, 2),
            Operation::Load { dst: 4, slot: 0 },
            op_index(5, 4, 2),
        ]);
        assert_eq!(omissions(&expr), [false, false]);
    }

    #[test]
    fn both_arms_prove_the_same_or_wider_bound_for_new_load() {
        let expr = verified(vec![
            branch(3),
            op_index(3, 0, 2),
            Operation::Jump { target: 4 },
            op_index(3, 0, 5),
            Operation::Load { dst: 4, slot: 0 },
            op_index(5, 4, 5),
            op_index(6, 4, 4),
        ]);
        assert_eq!(omissions(&expr), [false, false, true, false]);
    }

    #[test]
    fn jump_ends_fallthrough_before_other_arm() {
        let expr = verified(vec![
            branch(3),
            op_index(3, 0, 2),
            Operation::Jump { target: 4 },
            op_index(3, 0, 2),
            op_index(5, 0, 2),
        ]);
        // The first arm cannot donate a bound to the second arm,
        // but both arms establish it by the final join.
        assert_eq!(omissions(&expr), [false, false, true]);
    }

    #[test]
    fn budget_exhaustion_returns_no_partial_plan() {
        let expr = verified(vec![
            branch(3),
            op_index(3, 0, 2),
            Operation::Jump { target: 4 },
            op_index(3, 0, 2),
            op_index(4, 0, 2),
        ]);
        assert!(plan_with_limits(&expr, 0, usize::MAX).is_none());
        assert!(plan_with_limits(&expr, usize::MAX, 0).is_none());
        assert_eq!(omissions(&expr), [false, false, true]);
    }

    #[test]
    fn exhaustive_diamond_ideal_against_path_enumeration() {
        // Independent finite oracle: an omitted check must be valid on
        // every concrete path that reaches it without an earlier fault.
        // Test all triples of arm/check lengths, and both branch outcomes
        // including negative and out-of-range inputs.
        for a in 1..=8 {
            for b in 1..=8 {
                for c in 1..=8 {
                    let expr = verified(vec![
                        branch(3),
                        op_index(3, 0, a),
                        Operation::Jump { target: 4 },
                        op_index(3, 0, b),
                        op_index(4, 0, c),
                    ]);
                    let omit = omissions(&expr)[2];
                    let oracle = [a, b].into_iter().all(|arm| {
                        (-1i64..=9)
                            .all(|index| index < 0 || index >= arm as i64 || index < c as i64)
                    });
                    assert_eq!(omit, oracle, "a={a} b={b} c={c}");
                }
            }
        }
    }

    #[test]
    fn constants_do_not_prove_negative_or_out_of_range_values() {
        for value in [i64::MIN, -1, 0, 1, 2, 3, i64::MAX] {
            let expr = verified(vec![
                Operation::Integer { dst: 3, value },
                op_index(4, 3, 3),
            ]);
            assert_eq!(omissions(&expr), [(0..3).contains(&value)]);
        }
    }
}
