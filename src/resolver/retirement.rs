//! Retire owned frame handles on a control-flow edge after the last possible use.
//!
//! The lexical schedule remains authoritative for the native backends and for
//! interpreter frames exceeding the optional pass's work or retention budget.

mod flow;

use self::flow::{for_pattern_slot, Flow, FlowEdge};
use super::{ResolvedExpression, ResolvedOperation, ResolvedProgram};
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
const CONTRACT_KEY_OFFSET: usize = crate::ast::MAX_FUNCTION_PARAMETERS;

#[derive(Debug)]
pub(crate) struct RetirementPlan {
    entry: Box<[usize]>,
    edges: Box<[RetirementEdge]>,
    slots: Box<[usize]>,
    // Sorted (completed phase-step key, parameter slot) pairs.
    after_steps: Box<[(usize, usize)]>,
    // Absolute parameter-slot bits, including inline values used by ensures.
    postcondition_live: Box<[u64]>,
}

#[derive(Debug)]
struct RetirementEdge {
    from: usize,
    target: usize,
    slots: Range<usize>,
}

impl RetirementPlan {
    /// Handles unused after default argument evaluation.
    pub(crate) fn on_entry(&self) -> &[usize] {
        &self.entry
    }

    pub(crate) fn on_edge(&self, from: usize, target: usize) -> &[usize] {
        self.edges
            .binary_search_by_key(&(from, target), |edge| (edge.from, edge.target))
            .ok()
            .map_or(&[], |index| &self.slots[self.edges[index].slots.clone()])
    }

    fn after_step(&self, key: usize) -> &[(usize, usize)] {
        let start = self.after_steps.partition_point(|&(i, _)| i < key);
        let end = self.after_steps.partition_point(|&(i, _)| i <= key);
        &self.after_steps[start..end]
    }

    pub(crate) fn after_defaults(&self, range: Range<usize>) -> impl Iterator<Item = usize> + '_ {
        debug_assert!(range.end <= CONTRACT_KEY_OFFSET);
        // Defaults share packed storage with contracts, but their keys sort
        // first. A run of supplied defaults needs at most one range lookup.
        let steps = if !range.is_empty()
            && self
                .after_steps
                .first()
                .is_some_and(|&(key, _)| key < range.end)
        {
            let start = self
                .after_steps
                .partition_point(|&(key, _)| key < range.start);
            let tail = &self.after_steps[start..];
            &tail[..tail.partition_point(|&(key, _)| key < range.end)]
        } else {
            &[]
        };
        steps.iter().map(|&(_, slot)| slot)
    }

    #[cfg(test)]
    pub(crate) fn after_default(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        self.after_defaults(index..index + 1)
    }

    pub(crate) fn postcondition_live(&self) -> Option<&[u64]> {
        (!self.postcondition_live.is_empty()).then_some(&self.postcondition_live)
    }

    pub(crate) fn after_contract(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        self.after_step(contract_key(index))
            .iter()
            .map(|&(_, slot)| slot)
    }
}

// Default indices are strictly below the function parameter cap; disjoint
// keys let both phases share storage without enlarging any retirement entry.
fn contract_key(index: usize) -> usize {
    CONTRACT_KEY_OFFSET + index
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
        &[],
        &[],
        &mut budget,
    );
    for function in &mut program.functions {
        function.retirement = plan_frame(
            &function.statements,
            function.slot_types.iter().map(|kind| kind.primitive()),
            &function.defaults,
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

    fn contains(&self, words: &[u64], slot: usize) -> bool {
        let bit = self.by_slot[slot];
        bit != UNTRACKED && words[bit / WORD_BITS] & (1 << (bit % WORD_BITS)) != 0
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
    defaults: &[Option<ResolvedExpression>],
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
    let parameters = defaults.len();
    let mut pinned = vec![0; words];
    let mut postcondition_live = Vec::new();
    budget.consume(contracts.len())?;
    let mut last_contract = Vec::new();
    if !contracts.is_empty() && parameters != 0 {
        budget.consume(parameters)?;
        last_contract.resize(parameters, None);
    }
    for (index, contract) in contracts.iter().enumerate() {
        if contract.postcondition && parameters != 0 && postcondition_live.is_empty() {
            let mask_words = parameters.div_ceil(WORD_BITS);
            budget.consume(mask_words)?;
            postcondition_live.resize(mask_words, 0);
        }
        budget.consume(contract.expression.slots.len())?;
        for &slot in contract.expression.slots.iter().flatten() {
            if slot >= parameters {
                continue;
            }
            if contract.postcondition {
                postcondition_live[slot / WORD_BITS] |= 1 << (slot % WORD_BITS);
                tracked.insert(&mut pinned, slot);
            }
            if tracked.by_slot[slot] != UNTRACKED {
                // All needs execute before the body; all ensures execute
                // after it, even when their source clauses are interleaved.
                let use_site = Some((contract.postcondition, index));
                last_contract[slot] = last_contract[slot].max(use_site);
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
        let mut flow = Flow::build(kind, pc, budget)?;
        flow.normalize_edges(budget)?;
        for (target, _) in flow.destinations() {
            predecessors[target].push(pc);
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
            let successor = row(&live, words, edge.target);
            if edge.payload.is_empty() {
                union(&mut incoming, successor);
            } else {
                previous.copy_from_slice(successor);
                budget.consume(edge.payload.len())?;
                for_pattern_slot(edge.payload, |slot| tracked.remove(&mut previous, slot));
                union(&mut incoming, &previous);
            }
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
    let body_entry = row(&live, words, 0);
    difference(&mut incoming, body_entry);
    budget.consume(parameters)?;
    let mut after_steps = Vec::new();
    let mut unused = tracked
        .slots_in(&incoming)
        .filter(|&slot| last_contract.get(slot).copied().flatten().is_none())
        .peekable();
    if unused.peek().is_some() && defaults.iter().any(Option::is_some) {
        budget.consume(parameters)?;
        // An omitted argument does not own its default value until the
        // corresponding slot executes. Its retirement can be no earlier
        // than that step, even when the default is supplied at runtime.
        let mut last_default: Vec<_> = (0..parameters).collect();
        for (index, default) in defaults.iter().enumerate() {
            if let Some(default) = default {
                budget.consume(default.slots.len())?;
                for &slot in default.slots.iter().flatten() {
                    last_default[slot] = index;
                }
            }
        }
        for slot in unused {
            plan.spend(2)?;
            after_steps.push((last_default[slot], slot));
        }
    } else {
        for slot in unused {
            plan.push_entry(slot)?;
        }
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
        for (target, edges) in flow.destinations() {
            incoming.copy_from_slice(&previous);
            for FlowEdge { payload, .. } in edges {
                budget.consume(payload.len())?;
                for_pattern_slot(payload, |slot| tracked.insert(&mut incoming, slot));
            }
            difference(&mut incoming, row(&live, words, target));
            plan.push_edge(pc, target, tracked.slots_in(&incoming))?;
        }
    }
    for (slot, use_site) in last_contract.into_iter().enumerate() {
        if let Some((postcondition, index)) = use_site {
            if postcondition || !tracked.contains(body_entry, slot) {
                plan.spend(2)?;
                after_steps.push((contract_key(index), slot));
            }
        }
    }
    budget.consume(
        after_steps
            .len()
            .saturating_mul(usize::BITS as usize - after_steps.len().leading_zeros() as usize),
    )?;
    after_steps.sort_unstable();
    let result = plan.finish(budget, after_steps, postcondition_live)?;
    #[cfg(test)]
    {
        let required = tracked.slots_in(&pinned).collect::<Vec<_>>();
        super::retirement_audit::audit_edges(
            operations,
            tracked.by_slot.len(),
            parameters,
            &required,
            defaults,
            contracts,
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

    fn finish(
        mut self,
        budget: &mut AnalysisBudget,
        after_steps: Vec<(usize, usize)>,
        postcondition_live: Vec<u64>,
    ) -> Option<RetirementPlan> {
        if self.entry.is_empty()
            && self.edges.is_empty()
            && after_steps.is_empty()
            && postcondition_live.is_empty()
        {
            return None;
        }
        self.spend(postcondition_live.len())?;
        budget.retained = self.remaining;
        Some(RetirementPlan {
            entry: self.entry.into_boxed_slice(),
            edges: self.edges.into_boxed_slice(),
            slots: self.slots.into_boxed_slice(),
            after_steps: after_steps.into_boxed_slice(),
            postcondition_live: postcondition_live.into_boxed_slice(),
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
                &[],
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

    fn synthetic_subject() -> super::super::ResolvedExpression {
        let program =
            crate::compile("pure funcra get(subject: string) -> string { return subject; }")
                .unwrap();
        program.functions[0]
            .statements
            .iter()
            .find_map(|operation| {
                if let ResolvedStatement::Return { value: Some(value) } = &operation.kind {
                    Some(value.clone())
                } else {
                    None
                }
            })
            .unwrap()
    }

    fn op(kind: ResolvedStatement) -> ResolvedOperation {
        ResolvedOperation {
            kind,
            span: crate::diagnostics::Span::default(),
        }
    }

    #[test]
    fn repeated_literal_destinations_fit_a_bounded_lifetime_analysis() {
        use crate::ast::MatchLiteral;
        let subject = synthetic_subject();
        let cases = (0..4096)
            .map(|literal| {
                (
                    MatchLiteral::Integer(literal),
                    if literal < 2048 { 1 } else { 2 },
                )
            })
            .collect();
        let operations = [
            op(ResolvedStatement::MatchLiteral {
                value: subject.clone(),
                cases,
                otherwise: 2,
            }),
            op(ResolvedStatement::Return {
                value: Some(subject),
            }),
            op(ResolvedStatement::Return { value: None }),
        ];
        let mut budget = AnalysisBudget {
            work: 10_000,
            retained: 32,
        };
        let plan = plan_frame(
            &operations,
            (0..130).map(|_| Some(ValueType::String)),
            &[None],
            &[],
            &mut budget,
        )
        .expect("a wide dispatch to only two distinct destinations");
        assert!(plan.on_entry().is_empty());
        assert!(plan.on_edge(0, 1).is_empty());
        assert_eq!(plan.on_edge(0, 2), [0]);
        assert_eq!(plan.edges.len(), 1);
        assert!(budget.work > 1_000);
    }

    #[test]
    fn match_payloads_to_the_same_destination_are_not_collapsed() {
        use crate::resolver::{variants::MatchPayload, DestructureStep, MatchTarget};
        let subject = synthetic_subject();
        let arm = |instruction, slot: Option<usize>| MatchTarget {
            instruction,
            payload: slot.map(|slot| MatchPayload {
                steps: Box::new([DestructureStep::Bind(slot)]),
                span: crate::diagnostics::Span::default(),
            }),
        };
        let operations = [
            op(ResolvedStatement::Match {
                value: subject.clone(),
                dispatch: Box::new([arm(2, Some(2)), arm(1, None), arm(2, Some(1))]),
            }),
            op(ResolvedStatement::Return {
                value: Some(subject),
            }),
            op(ResolvedStatement::Return { value: None }),
        ];
        let mut budget = AnalysisBudget {
            work: 200,
            retained: 32,
        };
        let plan = plan_frame(
            &operations,
            (0..3).map(|_| Some(ValueType::String)),
            &[None],
            &[],
            &mut budget,
        )
        .unwrap();
        assert!(plan.on_edge(0, 1).is_empty());
        assert_eq!(plan.on_edge(0, 2), [0, 1, 2]);
        assert_eq!(plan.edges.len(), 1);
    }

    #[test]
    fn sorting_consumes_optional_analysis_budget_only_when_needed() {
        use crate::ast::MatchLiteral;
        let statement = |targets: &[usize]| ResolvedStatement::MatchLiteral {
            value: synthetic_subject(),
            cases: targets
                .iter()
                .enumerate()
                .map(|(i, &target)| (MatchLiteral::Integer(i as i64), target))
                .collect(),
            otherwise: 2,
        };
        let ordered = statement(&[1, 1, 2]);
        let unordered = statement(&[2, 1, 1]);
        let mut extraction = AnalysisBudget {
            work: 100,
            retained: 0,
        };
        let mut ordered = Flow::build(&ordered, 0, &mut extraction).unwrap();
        let mut unordered = Flow::build(&unordered, 0, &mut extraction).unwrap();
        let mut budget = AnalysisBudget {
            work: 4,
            retained: 0,
        };
        assert_eq!(ordered.normalize_edges(&mut budget), Some(()));
        assert_eq!(budget.work, 0);
        assert_eq!(
            ordered
                .destinations()
                .map(|(target, _)| target)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        let mut budget = AnalysisBudget {
            work: 4,
            retained: 0,
        };
        assert_eq!(unordered.normalize_edges(&mut budget), None);
        assert_eq!(budget.work, 0);
        let mut budget = AnalysisBudget {
            work: 12,
            retained: 0,
        };
        assert_eq!(unordered.normalize_edges(&mut budget), Some(()));
        assert_eq!(budget.work, 0);
        assert_eq!(
            unordered
                .destinations()
                .map(|(target, _)| target)
                .collect::<Vec<_>>(),
            [1, 2]
        );
    }
}
