//! Pack verified logical locals into physical stack lanes by CFG liveness.

use super::{definite_slots::SlotSet, ProgramOp, ScalarProgramIr};
use crate::scalar_ir::Operation;
use std::collections::VecDeque;

pub(in crate::scalar_ir) struct LocalStorage {
    pub(in crate::scalar_ir) physical_lanes: Vec<usize>,
    pub(in crate::scalar_ir) lane_count: usize,
}

struct Access {
    reads: SlotSet,
    writes: SlotSet,
    retired: SlotSet,
}

impl Access {
    fn for_step(op: &ProgramOp, group: &[usize]) -> Self {
        let mut reads = SlotSet::empty();
        let mut writes = SlotSet::empty();
        let mut retired = SlotSet::empty();
        if let Some(expression) = op.expression() {
            for instruction in &expression.steps {
                if let Operation::Load { slot, .. } | Operation::AddressOf { slot, .. } =
                    instruction.kind
                {
                    reads.insert(group[slot]);
                }
            }
        }
        match op {
            ProgramOp::Store { slot, .. } => writes.insert(group[*slot]),
            ProgramOp::Destructure { stores, .. } => {
                for (slot, _) in stores {
                    writes.insert(group[*slot]);
                }
            }
            ProgramOp::TupleSet { slot, .. } | ProgramOp::Update { slot, .. } => {
                reads.insert(group[*slot]);
                writes.insert(group[*slot]);
            }
            ProgramOp::RepeatInit {
                count_slot,
                index_slot,
                ..
            } => {
                writes.insert(group[*count_slot]);
                writes.insert(group[*index_slot]);
            }
            ProgramOp::RepeatGuard {
                count_slot,
                index_slot,
                ..
            } => {
                reads.insert(group[*count_slot]);
                reads.insert(group[*index_slot]);
            }
            ProgramOp::RepeatNext { index_slot } => {
                reads.insert(group[*index_slot]);
                writes.insert(group[*index_slot]);
            }
            ProgramOp::Retire { slots } | ProgramOp::LoopControl { retire: slots, .. } => {
                for &slot in slots {
                    retired.insert(group[slot]);
                }
            }
            _ => {}
        }
        Self {
            reads,
            writes,
            retired,
        }
    }
}

impl LocalStorage {
    /// The caller has already verified local widths, initialization and
    /// branch targets. A composite remains one contiguous allocation.
    pub(in crate::scalar_ir) fn plan(program: &ScalarProgramIr) -> Self {
        // A numeric address may outlive its last ordinary source read.
        // Conservatively retain separate physical lanes for all logical
        // bindings in a function with address-taking. Frame budgets still apply.
        if program.steps.iter().any(|step| {
            step.kind.expression().is_some_and(|expression| {
                expression
                    .steps
                    .iter()
                    .any(|instruction| matches!(instruction.kind, Operation::AddressOf { .. }))
            })
        }) {
            return Self {
                physical_lanes: (0..program.slots.len()).collect(),
                lane_count: program.slots.len(),
            };
        }
        let mut groups = Vec::with_capacity(program.slots.len());
        let mut widths = Vec::new();
        for width in program
            .slot_widths
            .iter()
            .copied()
            .filter(|width| *width != 0)
        {
            groups.resize(groups.len() + width, widths.len());
            widths.push(width);
        }
        let conflicts = interference(program, &groups, widths.len());
        let mut bases = Vec::with_capacity(widths.len());
        let mut lane_count = 0;
        for (group, &width) in widths.iter().enumerate() {
            let mut occupied = SlotSet::empty();
            for previous in conflicts[group].members().take_while(|id| *id < group) {
                let base = bases[previous];
                occupied.insert_range(base, base + widths[previous]);
            }
            let base = first_fit(occupied, lane_count, width);
            bases.push(base);
            lane_count = lane_count.max(base + width);
        }
        let physical_lanes = bases
            .into_iter()
            .zip(widths)
            .flat_map(|(base, width)| base..base + width)
            .collect();
        Self {
            physical_lanes,
            lane_count,
        }
    }
}

/// Preserve the old lowest-index first-fit policy, including placements
/// that start in the current frame and extend past its end. There are
/// no occupied bits at or beyond lane_count. No placement below a found
/// blocker can work if the blocker is already inside the earliest
/// reachable candidate's interval.
fn first_fit(occupied: SlotSet, lane_count: usize, width: usize) -> usize {
    debug_assert!(width > 0);
    if width == 1 {
        return occupied
            .next_matching(0, false)
            .unwrap_or(lane_count)
            .min(lane_count);
    }
    let mut cursor = 0;
    while cursor < lane_count {
        let Some(start) = occupied.next_matching(cursor, false) else {
            break;
        };
        if start >= lane_count {
            break;
        }
        match occupied.next_matching(start, true) {
            Some(blocker) if blocker < start + width => cursor = blocker + 1,
            _ => return start,
        }
    }
    lane_count
}

fn interference(program: &ScalarProgramIr, groups: &[usize], count: usize) -> Vec<SlotSet> {
    let len = program.steps.len();
    let mut predecessors = vec![Vec::new(); len + 1];
    let mut access = Vec::with_capacity(len);
    for (pc, step) in program.steps.iter().enumerate() {
        access.push(Access::for_step(&step.kind, groups));
        for target in step.kind.successors(pc) {
            predecessors[target].push(pc);
        }
    }
    let mut live_in = vec![SlotSet::empty(); len + 1];
    let mut pending: VecDeque<_> = (0..len).rev().collect();
    let mut queued = vec![true; len];
    while let Some(pc) = pending.pop_front() {
        queued[pc] = false;
        let access = &access[pc];
        let incoming = live_after(program, &live_in, pc)
            .without(access.writes.union(access.retired))
            .union(access.reads);
        if incoming != live_in[pc] {
            live_in[pc] = incoming;
            for &predecessor in &predecessors[pc] {
                if !queued[predecessor] {
                    pending.push_back(predecessor);
                    queued[predecessor] = true;
                }
            }
        }
    }

    let mut conflicts = vec![SlotSet::empty(); count];
    let mut parameters = SlotSet::empty();
    for &group in &groups[..program.parameters()] {
        parameters.insert(group);
    }
    connect(&mut conflicts, parameters);
    for (pc, access) in access.iter().enumerate() {
        connect(&mut conflicts, live_in[pc]);
        // Even a dead destination still gets written by the encoder. It
        // cannot use a lane that a later instruction will need.
        connect(
            &mut conflicts,
            live_after(program, &live_in, pc).union(access.writes),
        );
    }
    conflicts
}

fn live_after(program: &ScalarProgramIr, live_in: &[SlotSet], pc: usize) -> SlotSet {
    program.steps[pc]
        .kind
        .successors(pc)
        .fold(SlotSet::empty(), |live, target| live.union(live_in[target]))
}

fn connect(conflicts: &mut [SlotSet], simultaneously_used: SlotSet) {
    for member in simultaneously_used.members() {
        conflicts[member] = conflicts[member].union(simultaneously_used);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(source: &str) -> LocalStorage {
        let resolved = crate::compile(source).unwrap();
        let program = ScalarProgramIr::lower_bounded_integer_function(&resolved, 16).unwrap();
        LocalStorage::plan(&program)
    }

    #[test]
    fn interval_marks_match_per_lane_marks_across_all_word_boundaries() {
        for lo in [
            0, 1, 62, 63, 64, 65, 126, 127, 128, 190, 191, 192, 254, 255, 256,
        ] {
            for hi in lo..=256 {
                let mut range = SlotSet::empty();
                range.insert_range(lo, hi);
                let mut scalar = SlotSet::empty();
                for slot in lo..hi {
                    scalar.insert(slot);
                }
                assert_eq!(range, scalar, "{lo}..{hi}");
            }
        }
    }

    #[test]
    fn lane_search_can_extend_an_existing_frame_and_reject_earlier_holes() {
        let mut occupied = SlotSet::empty();
        occupied.insert_range(0, 61);
        occupied.insert_range(64, 67);
        assert_eq!(first_fit(occupied, 69, 3), 61);
        assert_eq!(first_fit(occupied, 69, 4), 67);
        occupied.insert_range(67, 69);
        assert_eq!(first_fit(occupied, 69, 4), 69);
        let mut full = SlotSet::empty();
        full.insert_range(0, 256);
        assert_eq!(first_fit(full, 256, 1), 256);
        assert_eq!(full.next_matching(256, false), None);
    }

    #[test]
    fn first_fit_is_identical_to_scalar_scan_for_varied_masks_and_widths() {
        let mut random = 0x5ada_91e2_200c_f463_u64;
        let mut next = || {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            random
        };
        for count in 0..=256 {
            for density in 0..8 {
                let mut occupied = SlotSet::empty();
                for index in 0..count {
                    if next() % 8 < density {
                        occupied.insert(index);
                    }
                }
                for width in [1, 2, 3, 7, 17, 31, 32, 64, 65, 128, 255, 256] {
                    let oracle = (0..count)
                        .find(|&start| (start..start + width).all(|lane| !occupied.contains(lane)))
                        .unwrap_or(count);
                    assert_eq!(
                        first_fit(occupied, count, width),
                        oracle,
                        "count={count}, width={width}, mask={occupied:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn mutually_exclusive_aggregates_share_contiguous_lanes() {
        let storage = plan(
            "pure funcra pick(index: integer) -> integer {
                if index == 0 {
                    bind left = [array: 10, 20, 30];
                    return left[index];
                }
                bind right = [array: 40, 50, 60];
                return right[index];
            }",
        );
        assert_eq!(storage.physical_lanes[0], 0);
        assert_eq!(&storage.physical_lanes[2..], [1, 2, 3, 1, 2, 3]);
        assert_eq!(storage.lane_count, 4);
    }

    #[test]
    fn loops_keep_live_locals_and_prevent_dead_stores_from_clobbering_them() {
        let storage = plan(
            "pure funcra loop_test(count: integer) -> integer {
                var total = 0;
                repeat count as i {
                    if i == 0 { continue; }
                    bind dead = 100;
                    total += i;
                }
                return total;
            }",
        );
        // The parameter dies when the repeat captures its value. The dead
        // write inside the loop still conflicts with the three loop locals.
        assert_eq!(storage.lane_count, 4);
        let mut active = storage.physical_lanes[1..].to_vec();
        active.sort_unstable();
        active.dedup();
        assert_eq!(active.len(), 4);
    }

    #[test]
    fn overlapping_snapshots_keep_distinct_lanes() {
        let storage = plan(
            "pure funcra snapshot(index: integer) -> integer {
                var values = [array: 1, 2];
                bind saved = values;
                values = [array: 3, 4];
                return saved[index] - values[index];
            }",
        );
        assert_eq!(storage.lane_count, 5);
    }
}
