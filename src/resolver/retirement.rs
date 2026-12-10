//! Retire owned frame handles on a control-flow edge after the last possible use.
//!
//! The lexical schedule remains authoritative for the native backends and for
//! interpreter frames exceeding the optional pass's work or retention budget.

mod defaults;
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
// A short, dense interval of program counters can use a compact row directory.
// Wide sparse schedules and small plans retain the original binary search.
const MIN_INDEXED_EDGES: usize = 32;

#[derive(Debug)]
pub(crate) struct RetirementPlan {
    entry: Box<[usize]>,
    edges: Box<[RetirementEdge]>,
    directory: Option<EdgeDirectory>,
    slots: Box<[usize]>,
    // Sorted (completed contract index, parameter slot) pairs.
    after_ensures: Box<[(usize, usize)]>,
    // Sorted (next precondition index, parameter slot) pairs. Index zero
    // is immediately after all supplied arguments and defaults are available.
    before_needs: Box<[(usize, usize)]>,
    // Sorted (next default index, slot) pairs. The preceding default (if
    // any) has completed or was skipped before this schedule runs.
    before_defaults: Box<[(usize, usize)]>,
}

#[derive(Debug)]
struct RetirementEdge {
    from: usize,
    target: usize,
    slots: Range<usize>,
}

/// For an indexed source row, the adjacent positions delimit all retirement
/// edges dispatched by that instruction. A gap has two identical positions.
#[derive(Debug)]
struct EdgeDirectory {
    first_pc: usize,
    positions: Box<[u32]>,
}

impl EdgeDirectory {
    fn build(edges: &[RetirementEdge], budget: &mut AnalysisBudget) -> Option<Self> {
        if edges.len() < MIN_INDEXED_EDGES {
            return None;
        }
        let first_pc = edges.first()?.from;
        let len = edges.last()?.from.checked_sub(first_pc)?.checked_add(2)?;
        let size = u32::try_from(edges.len()).ok()?;
        let work = len.checked_add(edges.len())?;
        if len > edges.len().saturating_mul(2) || len > budget.retained || work > budget.work {
            return None;
        }

        // This index is optional too. Do not consume any budget on a failed
        // attempt, and account for each stored offset against the frame plan.
        budget.consume(work)?;
        budget.retained -= len;
        let mut positions = vec![size; len];
        let mut filled = 0;
        for (index, edge) in edges.iter().enumerate() {
            let limit = edge.from - first_pc + 1;
            positions[filled..limit].fill(index as u32);
            filled = limit;
        }
        Some(Self {
            first_pc,
            positions: positions.into_boxed_slice(),
        })
    }

    fn row(&self, pc: usize) -> Option<Range<usize>> {
        let offset = pc.checked_sub(self.first_pc)?;
        let [start, end, ..] = self.positions.get(offset..)? else {
            return None;
        };
        Some(*start as usize..*end as usize)
    }
}

impl RetirementPlan {
    pub(crate) fn on_entry(&self) -> &[usize] {
        &self.entry
    }

    pub(crate) fn on_edge(&self, from: usize, target: usize) -> &[usize] {
        let edge = if let Some(directory) = &self.directory {
            directory.row(from).and_then(|row| match &self.edges[row] {
                [] => None,
                [single] => (single.target == target).then_some(single),
                edges => edges
                    .binary_search_by_key(&target, |edge| edge.target)
                    .ok()
                    .map(|offset| &edges[offset]),
            })
        } else {
            self.edges
                .binary_search_by_key(&(from, target), |edge| (edge.from, edge.target))
                .ok()
                .map(|index| &self.edges[index])
        };
        edge.map_or(&[], |edge| &self.slots[edge.slots.clone()])
    }

    pub(crate) fn before_default(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        slots_at(&self.before_defaults, index)
    }

    pub(crate) fn before_need(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        slots_at(&self.before_needs, index)
    }

    pub(crate) fn after_ensure(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        let start = self.after_ensures.partition_point(|&(i, _)| i < index);
        let end = self.after_ensures.partition_point(|&(i, _)| i <= index);
        self.after_ensures[start..end].iter().map(|&(_, slot)| slot)
    }
}

fn slots_at(schedule: &[(usize, usize)], index: usize) -> impl Iterator<Item = usize> + '_ {
    let start = schedule.partition_point(|&(i, _)| i < index);
    schedule[start..]
        .iter()
        .take_while(move |&&(i, _)| i == index)
        .map(|&(_, slot)| slot)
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
    // A directory must never compete with another frame's actual retirement
    // plan. Spend only the optional budget left after planning every frame.
    for plan in std::iter::once(&mut program.retirement)
        .chain(
            program
                .functions
                .iter_mut()
                .map(|function| &mut function.retirement),
        )
        .flatten()
    {
        let plan = Arc::get_mut(plan).expect("new retirement plan has no shared references");
        plan.directory = EdgeDirectory::build(&plan.edges, &mut budget);
    }
    // Optional contract retirement must not displace a body or ensure plan,
    // nor crowd out the independent optional edge directories above.
    for function in &mut program.functions {
        if let Some(plan) = &mut function.retirement {
            let plan = Arc::get_mut(plan).expect("new retirement plan has no shared references");
            plan.before_needs = plan_need_retirement(&plan.entry, &function.contracts, &mut budget)
                .unwrap_or_default();
        }
    }
    // Default schedules cannot displace any already-available body or
    // contract retirement metadata. Plans remain entirely optional.
    for function in &mut program.functions {
        if let Some(plan) = &mut function.retirement {
            let plan = Arc::get_mut(plan).expect("new retirement plan has no shared references");
            plan.before_defaults = defaults::plan(
                &plan.entry,
                &function.defaults,
                &function.contracts,
                &mut budget,
            )
            .unwrap_or_default();
        }
    }
}

fn plan_need_retirement(
    entry: &[usize],
    contracts: &[super::ResolvedContract],
    budget: &mut AnalysisBudget,
) -> Option<Box<[(usize, usize)]>> {
    if entry.is_empty() || contracts.is_empty() || contracts.len() > budget.work {
        return None;
    }
    // Reserve the actual retained cost (two scalar items per entry) before
    // doing work. Slots live at body entry, including all ensure inputs, are
    // ineligible even when their last precondition use is very early.
    let retained = entry.len().checked_mul(2)?;
    if retained > budget.retained {
        return None;
    }
    // Charge the estimating scan even if the remaining work turns out
    // unaffordable. Otherwise unsuccessful attempts could evade the
    // aggregate compiler budget across many specializations.
    budget.consume(contracts.len())?;
    let log = entry.len().ilog2() as usize + 2;
    let mut work = contracts
        .len()
        .checked_add(entry.len().checked_mul(log + 3)?)?;
    if work > budget.work {
        return None;
    }
    let mut has_needs = false;
    for contract in contracts {
        if !contract.postcondition {
            has_needs = true;
            work = work.checked_add(contract.expression.slots.len().checked_mul(log)?)?;
            if work > budget.work {
                return None;
            }
        }
    }
    if !has_needs || work > budget.work {
        return None;
    }
    budget.consume(work)?;
    let mut last = vec![0; entry.len()];
    for (index, contract) in contracts.iter().enumerate() {
        if !contract.postcondition {
            for slot in contract.expression.slots.iter().flatten() {
                if let Ok(position) = entry.binary_search(slot) {
                    last[position] = index + 1;
                }
            }
        }
    }
    // A last use at the final needs clause may still permit recovery before
    // scanning trailing ensures. Everything with no needs use dies at zero.
    let mut retirements = Vec::with_capacity(entry.len());
    for (&slot, next) in entry.iter().zip(last) {
        retirements.push((next, slot));
    }
    retirements.sort_unstable();
    budget.retained -= retained;
    Some(retirements.into_boxed_slice())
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
    budget.consume(contracts.len())?;
    let mut last_ensure = Vec::new();
    for (index, contract) in contracts
        .iter()
        .enumerate()
        .filter(|(_, c)| c.postcondition)
    {
        if last_ensure.is_empty() && parameters != 0 {
            budget.consume(parameters)?;
            last_ensure.resize(parameters, None);
        }
        // The result is published into its own slot on completion. Only
        // parameters are read from the pre-return environment by ensures.
        budget.consume(contract.expression.slots.len())?;
        for &slot in contract.expression.slots.iter().flatten() {
            if slot < parameters && tracked.by_slot[slot] != UNTRACKED {
                tracked.insert(&mut pinned, slot);
                last_ensure[slot] = Some(index);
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
    let mut after_ensures = Vec::new();
    for (slot, index) in last_ensure.into_iter().enumerate() {
        if let Some(index) = index {
            plan.spend(2)?;
            after_ensures.push((index, slot));
        }
    }
    budget.consume(
        after_ensures
            .len()
            .saturating_mul(usize::BITS as usize - after_ensures.len().leading_zeros() as usize),
    )?;
    after_ensures.sort_unstable();
    let result = plan.finish(budget, after_ensures)?;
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

    fn finish(
        self,
        budget: &mut AnalysisBudget,
        after_ensures: Vec<(usize, usize)>,
    ) -> Option<RetirementPlan> {
        if self.entry.is_empty() && self.edges.is_empty() && after_ensures.is_empty() {
            return None;
        }
        budget.retained = self.remaining;
        Some(RetirementPlan {
            entry: self.entry.into_boxed_slice(),
            edges: self.edges.into_boxed_slice(),
            directory: None,
            slots: self.slots.into_boxed_slice(),
            after_ensures: after_ensures.into_boxed_slice(),
            before_needs: Box::default(),
            before_defaults: Box::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::ResolvedStatement;

    fn indexed_fixture(rows: impl IntoIterator<Item = (usize, usize)>) -> RetirementPlan {
        let mut builder = PlanBuilder::new(2048);
        for (ordinal, (pc, target)) in rows.into_iter().enumerate() {
            builder
                .push_edge(pc, target, [ordinal].into_iter())
                .unwrap();
        }
        let mut budget = AnalysisBudget {
            work: 0,
            retained: 2048,
        };
        builder.finish(&mut budget, Vec::new()).unwrap()
    }

    #[test]
    fn optional_precondition_metadata_respects_work_and_retention_budgets() {
        let program = crate::compile(
            r#"pure funcra check(before: string, after: string, keep: string) -> string
                 needs text_len(after) > 0;
                 ensures result == keep;
                 { return keep; }"#,
        )
        .unwrap();
        let function = &program.functions[0];
        let plan = function.retirement.as_deref().unwrap();
        assert_eq!(plan.on_entry(), [0, 1]);
        assert_eq!(plan.before_need(0).collect::<Vec<_>>(), [0]);
        assert_eq!(plan.before_need(1).collect::<Vec<_>>(), [1]);
        assert_eq!(plan.before_need(2).count(), 0);
        let mut capped = AnalysisBudget {
            work: 100,
            retained: 3,
        };
        assert!(plan_need_retirement(plan.on_entry(), &function.contracts, &mut capped).is_none());
        assert_eq!((capped.work, capped.retained), (100, 3));
        capped.retained = 4;
        capped.work = 1;
        assert!(plan_need_retirement(plan.on_entry(), &function.contracts, &mut capped).is_none());
        assert_eq!((capped.work, capped.retained), (1, 4));
        capped.work = 5;
        assert!(plan_need_retirement(plan.on_entry(), &function.contracts, &mut capped).is_none());
        assert_eq!((capped.work, capped.retained), (3, 4));
        capped.work = 100;
        assert_eq!(
            &*plan_need_retirement(plan.on_entry(), &function.contracts, &mut capped).unwrap(),
            &[(0, 0), (1, 1)]
        );
        assert_eq!(capped.retained, 0);
        assert!(capped.work < 100);
    }

    #[test]
    fn indexed_lookup_matches_unindexed_dispatch_for_gaps_and_wide_branches() {
        let rows = (31..67)
            .filter(|pc| pc % 3 != 1)
            .flat_map(|pc| (70..=70 + pc % 8).map(move |target| (pc, target)));
        let mut plan = indexed_fixture(rows);
        let mut budget = AnalysisBudget {
            work: 2048,
            retained: 128,
        };
        let directory = EdgeDirectory::build(&plan.edges, &mut budget).unwrap();
        let directory_words = directory.positions.len();
        let directory_work = directory_words + plan.edges.len();
        assert_eq!(budget.retained, 128 - directory_words);
        assert_eq!(budget.work, 2048 - directory_work);
        assert_eq!(directory.row(31), None);
        assert_eq!(directory.row(34).unwrap().len(), 0);
        assert!(directory.row(usize::MAX).is_none());

        let mut queries = Vec::new();
        for pc in 0..=100 {
            for target in 0..=100 {
                queries.push((pc, target, plan.on_edge(pc, target).first().copied()));
            }
        }
        plan.directory = Some(directory);
        for (pc, target, expected) in queries {
            assert_eq!(plan.on_edge(pc, target).first().copied(), expected);
        }
        assert!(plan.on_edge(usize::MAX, usize::MAX).is_empty());
    }

    #[test]
    fn sparse_and_budget_limited_directories_keep_the_existing_plan() {
        let assert_fallback = |plan: &RetirementPlan, work, retained| {
            let mut budget = AnalysisBudget { work, retained };
            assert!(EdgeDirectory::build(&plan.edges, &mut budget).is_none());
            assert_eq!((budget.work, budget.retained), (work, retained));
            let edge = &plan.edges[0];
            assert_eq!(plan.on_edge(edge.from, edge.target), [0]);
        };

        let tiny = indexed_fixture((0..MIN_INDEXED_EDGES - 1).map(|i| (i, i + 1)));
        let sparse = indexed_fixture((0..64).map(|i| (100 * i, i + 1)));
        assert_fallback(&tiny, 2048, 2048);
        assert_fallback(&sparse, 2048, 2048);
        let dense = indexed_fixture((16..48).map(|i| (i, i + 1)));
        assert_fallback(&dense, 2048, 32);
        assert_fallback(&dense, 64, 2048);
        let mut exact = AnalysisBudget {
            work: 65,
            retained: 33,
        };
        assert!(EdgeDirectory::build(&dense.edges, &mut exact).is_some());
        assert_eq!((exact.work, exact.retained), (0, 0));
    }

    #[test]
    fn compiler_uses_an_index_for_dense_frame_edges() {
        use std::fmt::Write;
        let mut source = String::from("funcra process() -> integer { var total = 0; ");
        for slot in 0..72 {
            writeln!(
                &mut source,
                "bind text{slot} = \"data\"; total += text_len(text{slot});"
            )
            .unwrap();
        }
        source.push_str("return total; } print(process());");
        let program = crate::compile(&source).unwrap();
        let plan = program.functions[0].retirement.as_ref().unwrap();
        assert!(plan.directory.is_some());
        let mut output = Vec::new();
        crate::run(&source, &mut output).unwrap();
        assert_eq!(output, b"288\n");
    }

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
            1,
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
            1,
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
