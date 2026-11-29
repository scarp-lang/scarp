//! Retire owned frame handles on a control-flow edge after the last possible use.
//!
//! The lexical schedule remains authoritative for the native backends and for
//! interpreter frames exceeding the optional pass's work or retention budget.

mod flow;

use self::flow::{for_pattern_slot, Flow, FlowEdge};
use super::{ResolvedOperation, ResolvedProgram};
use crate::value::ValueType;
use std::{collections::VecDeque, ops::Range, sync::Arc};

// Limit optional metadata across an entire program, including specializations.
// These limits select when to use the lexical schedule. They do not reject code.
const MAX_FRAME_OPERATIONS: usize = 16_384;
const MAX_FRAME_WORDS: usize = 131_072;
const MAX_ANALYSIS_WORK: usize = 8_000_000;
const MAX_RETAINED_ITEMS: usize = 131_072;
const WORD_BITS: usize = u64::BITS as usize;
const UNTRACKED: usize = usize::MAX;

#[derive(Debug)]
pub(crate) struct RetirementPlan {
    entry: Box<[usize]>,
    edges: Box<[RetirementEdge]>,
    slots: Box<[usize]>,
}

#[derive(Debug)]
struct RetirementEdge {
    from: usize,
    target: usize,
    slots: Range<usize>,
}

impl RetirementPlan {
    pub(crate) fn on_entry(&self) -> &[usize] {
        &self.entry
    }

    pub(crate) fn on_edge(&self, from: usize, target: usize) -> &[usize] {
        self.edges
            .binary_search_by_key(&(from, target), |edge| (edge.from, edge.target))
            .ok()
            .map_or(&[], |index| &self.slots[self.edges[index].slots.clone()])
    }
}

struct AnalysisBudget {
    work: usize,
    retained: usize,
}

impl AnalysisBudget {
    fn consume(&mut self, units: usize) -> Option<()> {
        let fits = units <= self.work;
        self.work = self.work.saturating_sub(units);
        fits.then_some(())
    }
}

pub(super) fn plan(program: &mut ResolvedProgram) {
    let mut budget = AnalysisBudget {
        work: MAX_ANALYSIS_WORK,
        retained: MAX_RETAINED_ITEMS,
    };
    program.retirement = plan_frame(
        &program.statements,
        program.slot_types.iter().map(|kind| kind.as_primitive()),
        0,
        &[],
        &mut budget,
    );
    for function in &mut program.functions {
        function.retirement = plan_frame(
            &function.statements,
            function.slot_types.iter().map(|kind| kind.primitive()),
            function.defaults.len(),
            &function.contracts,
            &mut budget,
        );
    }
}

fn owns_payload(kind: Option<ValueType>) -> bool {
    // Unconstrained parameters and composite values can carry owned members.
    matches!(
        kind,
        None | Some(
            ValueType::Vector
                | ValueType::Integers
                | ValueType::Tile
                | ValueType::String
                | ValueType::BigInt
        )
    )
}

struct Tracked {
    by_slot: Vec<usize>,
    by_bit: Vec<usize>,
}

impl Tracked {
    fn new(kinds: impl ExactSizeIterator<Item = Option<ValueType>>) -> Self {
        let mut by_slot = Vec::with_capacity(kinds.len());
        let mut by_bit = Vec::new();
        for (slot, kind) in kinds.enumerate() {
            let index = if owns_payload(kind) {
                let index = by_bit.len();
                by_bit.push(slot);
                index
            } else {
                UNTRACKED
            };
            by_slot.push(index);
        }
        Self { by_slot, by_bit }
    }

    fn insert(&self, words: &mut [u64], slot: usize) {
        let bit = self.by_slot[slot];
        if bit != UNTRACKED {
            words[bit / WORD_BITS] |= 1 << (bit % WORD_BITS);
        }
    }

    fn remove(&self, words: &mut [u64], slot: usize) {
        let bit = self.by_slot[slot];
        if bit != UNTRACKED {
            words[bit / WORD_BITS] &= !(1 << (bit % WORD_BITS));
        }
    }

    fn words(&self) -> usize {
        self.by_bit.len().div_ceil(WORD_BITS)
    }

    fn slots_in<'a>(&'a self, words: &'a [u64]) -> impl Iterator<Item = usize> + 'a {
        words
            .iter()
            .copied()
            .enumerate()
            .flat_map(move |(index, mut word)| {
                std::iter::from_fn(move || {
                    if word == 0 {
                        return None;
                    }
                    let bit = word.trailing_zeros() as usize;
                    word &= word - 1;
                    Some(self.by_bit[index * WORD_BITS + bit])
                })
            })
    }
}

fn plan_frame(
    operations: &[ResolvedOperation],
    kinds: impl ExactSizeIterator<Item = Option<ValueType>>,
    parameters: usize,
    contracts: &[super::ResolvedContract],
    budget: &mut AnalysisBudget,
) -> Option<Arc<RetirementPlan>> {
    if operations.len() > MAX_FRAME_OPERATIONS || budget.retained == 0 {
        return None;
    }
    budget.consume(kinds.len())?;
    let tracked = Tracked::new(kinds);
    let words = tracked.words();
    if words == 0 {
        return None;
    }
    let points = operations.len() + 1;
    let matrix_len = points.checked_mul(words)?;
    if matrix_len > MAX_FRAME_WORDS {
        return None;
    }
    budget.consume(matrix_len)?;
    let mut pinned = vec![0; words];
    for contract in contracts.iter().filter(|contract| contract.postcondition) {
        // The result is published into its own slot on completion. Only
        // parameters are read from the pre-return environment by ensures.
        budget.consume(contract.expression.slots.len())?;
        for &slot in contract.expression.slots.iter().flatten() {
            if slot < parameters {
                tracked.insert(&mut pinned, slot);
            }
        }
    }

    let mut live = vec![0; matrix_len];
    row_mut(&mut live, words, operations.len()).copy_from_slice(&pinned);
    let mut flows = Vec::with_capacity(operations.len());
    let mut predecessors = vec![Vec::new(); points];
    for (pc, operation) in operations.iter().enumerate() {
        budget.consume(1)?;
        let kind = &operation.kind;
        let flow = Flow::build(kind, pc, budget)?;
        for edge in &flow.edges {
            predecessors[edge.target].push(pc);
        }
        flows.push(flow);
    }

    let mut pending: VecDeque<_> = (0..operations.len()).rev().collect();
    let mut queued = vec![true; operations.len()];
    let mut previous = vec![0; words];
    let mut incoming = vec![0; words];
    while let Some(pc) = pending.pop_front() {
        queued[pc] = false;
        let flow = &flows[pc];
        budget.consume(words * (flow.edges.len() + 2))?;
        budget.consume(flow.reads.len() + flow.definitions.len() + flow.retired.len())?;
        incoming.fill(0);
        for edge in &flow.edges {
            previous.copy_from_slice(row(&live, words, edge.target));
            budget.consume(edge.payload.len())?;
            for_pattern_slot(edge.payload, |slot| tracked.remove(&mut previous, slot));
            union(&mut incoming, &previous);
        }
        for &slot in flow.definitions.iter().chain(flow.retired) {
            tracked.remove(&mut incoming, slot);
        }
        for &slot in &flow.reads {
            tracked.insert(&mut incoming, slot);
        }
        union(&mut incoming, &pinned);
        let current = row_mut(&mut live, words, pc);
        if *current != incoming {
            current.copy_from_slice(&incoming);
            budget.consume(predecessors[pc].len())?;
            for &parent in &predecessors[pc] {
                if !queued[parent] {
                    queued[parent] = true;
                    pending.push_back(parent);
                }
            }
        }
    }

    let mut plan = PlanBuilder::new(budget.retained);
    incoming.fill(0);
    for slot in 0..parameters {
        tracked.insert(&mut incoming, slot);
    }
    difference(&mut incoming, row(&live, words, 0));
    for slot in tracked.slots_in(&incoming) {
        plan.push_entry(slot)?;
    }
    for (pc, flow) in flows.iter().enumerate() {
        // Each successful edge owns the live incoming handles plus the
        // values produced by the statement and, for a match, its payload.
        if flow.edges.is_empty() {
            continue;
        }
        budget.consume(words * (flow.edges.len() + 2))?;
        previous.copy_from_slice(row(&live, words, pc));
        for &slot in &flow.definitions {
            tracked.insert(&mut previous, slot);
        }
        for &slot in flow.retired {
            tracked.remove(&mut previous, slot);
        }
        // Several cases can jump to the same destination. Dropping the
        // union of their dead slots is safe because their destination has
        // the same live-in set and an empty handle has no ownership.
        let mut exits = flow.edges.clone();
        exits.sort_unstable_by_key(|edge| edge.target);
        let mut remaining = &exits[..];
        while let Some(first) = remaining.first() {
            let same = remaining.partition_point(|edge| edge.target == first.target);
            let target = first.target;
            incoming.copy_from_slice(&previous);
            for FlowEdge { payload, .. } in &remaining[..same] {
                budget.consume(payload.len())?;
                for_pattern_slot(payload, |slot| tracked.insert(&mut incoming, slot));
            }
            difference(&mut incoming, row(&live, words, target));
            plan.push_edge(pc, target, tracked.slots_in(&incoming))?;
            remaining = &remaining[same..];
        }
    }
    let result = plan.finish(budget)?;
    #[cfg(test)]
    {
        let required = tracked.slots_in(&pinned).collect::<Vec<_>>();
        super::retirement_audit::audit_edges(
            operations,
            tracked.by_slot.len(),
            parameters,
            &required,
            Some(&result),
        )
        .unwrap_or_else(|error| panic!("invalid last-use retirement: {error}"));
    }
    Some(Arc::new(result))
}

fn row(matrix: &[u64], width: usize, index: usize) -> &[u64] {
    &matrix[index * width..(index + 1) * width]
}

fn row_mut(matrix: &mut [u64], width: usize, index: usize) -> &mut [u64] {
    &mut matrix[index * width..(index + 1) * width]
}

fn union(destination: &mut [u64], source: &[u64]) {
    for (word, add) in destination.iter_mut().zip(source) {
        *word |= add;
    }
}

fn difference(destination: &mut [u64], source: &[u64]) {
    for (word, remove) in destination.iter_mut().zip(source) {
        *word &= !remove;
    }
}

struct PlanBuilder {
    remaining: usize,
    entry: Vec<usize>,
    edges: Vec<RetirementEdge>,
    slots: Vec<usize>,
}

impl PlanBuilder {
    fn new(remaining: usize) -> Self {
        Self {
            remaining,
            entry: Vec::new(),
            edges: Vec::new(),
            slots: Vec::new(),
        }
    }

    fn spend(&mut self, items: usize) -> Option<()> {
        self.remaining = self.remaining.checked_sub(items)?;
        Some(())
    }

    fn push_entry(&mut self, slot: usize) -> Option<()> {
        self.spend(1)?;
        self.entry.push(slot);
        Some(())
    }

    fn push_edge(
        &mut self,
        from: usize,
        target: usize,
        slots: impl Iterator<Item = usize>,
    ) -> Option<()> {
        let start = self.slots.len();
        for slot in slots {
            self.spend(1)?;
            self.slots.push(slot);
        }
        let end = self.slots.len();
        if start != end {
            self.spend(1)?;
            self.edges.push(RetirementEdge {
                from,
                target,
                slots: start..end,
            });
        }
        Some(())
    }

    fn finish(self, budget: &mut AnalysisBudget) -> Option<RetirementPlan> {
        if self.entry.is_empty() && self.edges.is_empty() {
            return None;
        }
        budget.retained = self.remaining;
        Some(RetirementPlan {
            entry: self.entry.into_boxed_slice(),
            edges: self.edges.into_boxed_slice(),
            slots: self.slots.into_boxed_slice(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::ResolvedStatement;

    #[test]
    fn condition_release_depends_on_the_taken_edge() {
        let program = crate::compile(
            r#"
            funcra read_if(used: string, unused: string, selected: boolean) -> string {
                if selected { assert(text_len(used) > 0); }
                return read_line();
            }"#,
        )
        .unwrap();
        let function = &program.functions[0];
        let plan = function.retirement.as_ref().unwrap();
        assert_eq!(plan.on_entry(), [1]);
        let (condition, target) = function
            .statements
            .iter()
            .enumerate()
            .find_map(|(pc, operation)| match operation.kind {
                ResolvedStatement::JumpIfFalse { target, .. } => Some((pc, target)),
                _ => None,
            })
            .unwrap();
        assert!(plan.on_edge(condition, condition + 1).is_empty());
        assert_eq!(plan.on_edge(condition, target), [0]);
        assert_eq!(plan.on_edge(condition + 1, condition + 2), [0]);
    }

    #[test]
    fn optional_analysis_budgets_fall_back_to_lexical_retirement() {
        let program = crate::compile(r#"bind x = "a"; assert(text_len(x) == 1);"#).unwrap();
        let compile = |budget: &mut AnalysisBudget| {
            plan_frame(
                &program.statements,
                program.slot_types.iter().map(|kind| kind.as_primitive()),
                0,
                &[],
                budget,
            )
        };
        let mut work = AnalysisBudget {
            work: 4,
            retained: 16,
        };
        assert!(compile(&mut work).is_none());
        assert_eq!(work.work, 0);

        let mut space = AnalysisBudget {
            work: MAX_ANALYSIS_WORK,
            retained: 1,
        };
        assert!(compile(&mut space).is_none());
        assert_eq!(space.retained, 1);

        let mut space = AnalysisBudget {
            work: MAX_ANALYSIS_WORK,
            retained: 2,
        };
        let plan = compile(&mut space).unwrap();
        assert_eq!(plan.on_edge(1, 2), [0]);
        assert_eq!(space.retained, 0);
    }

    #[test]
    fn tracked_resource_indices_span_word_boundaries_without_affecting_inline_slots() {
        let mut source = String::new();
        use std::fmt::Write;
        for slot in 0..=128 {
            writeln!(source, "bind v{slot} = \"a\"; bind n{slot} = {slot};").unwrap();
        }
        source.push_str(
            "print(text_len(v0), text_len(v63), text_len(v64), text_len(v127), text_len(v128));",
        );
        let program = crate::compile(&source).unwrap();
        let plan = program.retirement.as_ref().unwrap();
        let pc = program.statements.len() - 1;
        assert_eq!(plan.on_edge(pc, pc + 1), [0, 126, 128, 254, 256]);
    }
}
