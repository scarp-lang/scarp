//! Resumable expressions and isolated call frames; no host recursion.

use std::collections::VecDeque;

mod literal_dispatch;
mod storage_pool;

use super::{OutputEvent, PrintValue};
use crate::{
    ast::{BinaryOperator, MatchLiteral, OutputTarget, MAX_FUNCTION_PARAMETERS},
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    evaluator::{self, Evaluation, LiteralCache, Workspace},
    input::{InputState, IoBuiltin},
    limits::{Budget, ExecutionOptions, ExecutionUsage},
    resolver::{
        retirement::RetirementPlan, DestructureStep, MatchTarget, PropagationPlan,
        ResolvedArgument, ResolvedCall, ResolvedExpression, ResolvedOperation, ResolvedProgram,
        ResolvedStatement,
    },
    value::{TupleValue, Value},
};
use literal_dispatch::{comparison_cost, LiteralDispatch};
use storage_pool::{resize_tail_buffers, FrameStoragePool, MAX_SPARE_BUFFER_ITEMS};

enum Stage {
    Defaults(usize),
    Needs(usize),
    Body,
    Ensures(usize),
    Done,
}
enum Completion<'a> {
    Store(usize),
    TupleSet(usize, usize, Span),
    Propagate(usize, &'a PropagationPlan),
    Destructure(&'a [DestructureStep], Span),
    Match(&'a [MatchTarget]),
    LiteralMatch(&'a [(MatchLiteral, usize)], usize, Span),
    RepeatCount(usize, usize, Span),
    Update(usize, BinaryOperator, Value, Span),
    Guard(usize, Span),
    Assert(Span, Option<&'a str>),
    Discard,
    Return,
    ReturnReleased { postconditions: bool },
    Contract(bool, Span),
    Output,
}

enum PatternChildren<'a> {
    Sequence(std::slice::Iter<'a, Value>),
    Fields(&'a [Value], std::slice::Iter<'a, usize>),
}

impl<'a> PatternChildren<'a> {
    fn next(&mut self) -> Option<&'a Value> {
        match self {
            Self::Sequence(values) => values.next(),
            Self::Fields(fields, offsets) => offsets.next().map(|&offset| &fields[offset]),
        }
    }
}

/// A cursor whose siblings are already exhausted needn't be suspended.
impl PatternChildren<'_> {
    fn has_next(&self) -> bool {
        match self {
            Self::Sequence(values) => values.len() != 0,
            Self::Fields(_, offsets) => offsets.len() != 0,
        }
    }
}

const INLINE_PATTERN_PARENTS: usize = 4;

/// Cursor-only storage: neither the inline path nor an unusual deep spill
/// takes ownership of visited payloads.
#[derive(Default)]
struct PatternParents<'a> {
    inline: [Option<PatternChildren<'a>>; INLINE_PATTERN_PARENTS],
    used: usize,
    spill: Vec<PatternChildren<'a>>,
}

impl<'a> PatternParents<'a> {
    fn push(&mut self, parent: PatternChildren<'a>) {
        if let Some(slot) = self.inline.get_mut(self.used) {
            *slot = Some(parent);
            self.used += 1;
        } else {
            self.spill.push(parent);
        }
    }

    fn pop(&mut self) -> Option<PatternChildren<'a>> {
        if let Some(parent) = self.spill.pop() {
            return Some(parent);
        }
        self.used = self.used.checked_sub(1)?;
        self.inline[self.used].take()
    }
}

fn destructure(
    value: &Value,
    steps: &[DestructureStep],
    environment: &mut [Value],
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    let (root, members) = steps.split_first().expect("compiled pattern has a root");
    // Preserve the outer-pattern work charge and charge nested visits before
    // publishing bindings. Flat patterns need no heap stack.
    budget.charge(members.len() as u64, span)?;
    let mut elements = match root {
        DestructureStep::Bind(slot) => {
            environment[*slot] = value.clone();
            return Ok(());
        }
        DestructureStep::Discard => return Ok(()),
        _ => destructure_children(value, root, span)?,
    };
    let mut parents = PatternParents::default();
    for step in members {
        let element = loop {
            if let Some(element) = elements.next() {
                break element;
            }
            elements = parents
                .pop()
                .expect("compiled pattern has matching arities");
        };
        match step {
            DestructureStep::Bind(slot) => environment[*slot] = element.clone(),
            DestructureStep::Discard => {}
            _ => {
                if elements.has_next() {
                    parents.push(elements);
                }
                elements = destructure_children(element, step, span)?;
            }
        }
    }
    Ok(())
}

fn destructure_children<'a>(
    value: &'a Value,
    step: &'a DestructureStep,
    span: Span,
) -> Result<PatternChildren<'a>, Diagnostic> {
    let (children, arity) = match step {
        DestructureStep::Tuple(arity) => (value.as_tuple().map(|tuple| tuple.elements()), *arity),
        DestructureStep::Array(arity) => (value.as_array().map(|array| array.elements()), *arity),
        DestructureStep::Record(offsets) => {
            if let Value::Record(record) = value {
                let fields = record.fields();
                debug_assert!(offsets.iter().all(|&offset| offset < fields.len()));
                return Ok(PatternChildren::Fields(fields, offsets.iter()));
            }
            (None, 0)
        }
        _ => unreachable!("only groups have children"),
    };
    children
        .filter(|children| children.len() == arity)
        .map(|children| PatternChildren::Sequence(children.iter()))
        .ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::TypeMismatch,
                span,
                "destructuring source shape changed after resolution",
            )
        })
}

const MAX_SPARE_OUTPUT_VALUES: usize = 32;

/// Delay outer print events until its arguments finish evaluating. An argument
/// may start another function that writes or flushes first. Most output
/// statements have at most one argument and need no temporary allocation.
#[derive(Default)]
enum OutputValues<'a> {
    #[default]
    Empty,
    One(PrintValue<'a>),
    Several(Vec<PrintValue<'a>>),
}

impl<'a> OutputValues<'a> {
    fn push(&mut self, value: PrintValue<'a>, spare: &mut Vec<PrintValue<'a>>) {
        if let Self::Several(values) = self {
            values.push(value);
        } else {
            *self = match std::mem::take(self) {
                Self::Empty => Self::One(value),
                Self::One(first) => {
                    // Match the usual first buffer growth so three- and
                    // four-argument output does not allocate twice.
                    let mut values = if spare.capacity() >= 4 {
                        std::mem::take(spare)
                    } else {
                        Vec::with_capacity(4)
                    };
                    debug_assert!(values.is_empty());
                    values.extend([first, value]);
                    Self::Several(values)
                }
                Self::Several(_) => unreachable!("handled above"),
            };
        }
    }

    fn finish(
        self,
        target: OutputTarget,
        newline: bool,
        events: &mut QueuedOutput<'a>,
        spare: &mut Vec<PrintValue<'a>>,
    ) {
        let (first, mut rest) = match self {
            Self::Empty => (None, Vec::new()),
            Self::One(value) => (Some(value), Vec::new()),
            Self::Several(values) => (None, values),
        };
        let length = usize::from(first.is_some()) + rest.len();
        for (index, value) in first.into_iter().chain(rest.drain(..)).enumerate() {
            events.push(OutputEvent {
                target,
                value,
                leading_space: index > 0,
                newline: newline && index + 1 == length,
            });
        }
        // Retain just one empty, bounded buffer for this execution. Nested
        // prints cannot borrow a pending caller's buffer; its values have not
        // yet been atomically ordered into the event stream.
        if rest.capacity() > spare.capacity() && rest.capacity() <= MAX_SPARE_OUTPUT_VALUES {
            *spare = rest;
        }
    }
}

/// Stream-local counts certify when a flush can consume just a suffix of
/// the global ordered queue. No per-event index or allocation is needed.
#[derive(Default)]
struct StreamSummary {
    // Spacers can share a physical event but still contribute work.
    logical: usize,
    physical: usize,
    first: usize,
}

#[derive(Default)]
struct QueuedOutput<'a> {
    entries: Vec<OutputEvent<'a>>,
    streams: [StreamSummary; 2],
}

impl<'a> QueuedOutput<'a> {
    fn stream_index(target: OutputTarget) -> usize {
        match target {
            OutputTarget::Stdout => 0,
            OutputTarget::Stderr => 1,
        }
    }

    fn push(&mut self, event: OutputEvent<'a>) {
        let stream = &mut self.streams[Self::stream_index(event.target)];
        if stream.physical == 0 {
            stream.first = self.entries.len();
        }
        stream.physical += 1;
        stream.logical += event.logical_count();
        self.entries.push(event);
    }

    fn len(&self) -> usize {
        self.streams[0].logical + self.streams[1].logical
    }

    fn suffix_start(&self, stream: usize) -> Option<usize> {
        let summary = &self.streams[stream];
        // There are exactly physical selected events at or after first.
        // Equality means that region contains no opposite-stream event.
        (summary.physical != 0 && self.entries.len() - summary.first == summary.physical)
            .then_some(summary.first)
    }

    fn flush_selected(
        &mut self,
        target: OutputTarget,
        writer: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        let stream = Self::stream_index(target);
        if self.streams[stream].physical == 0 {
            return writer.flush();
        }
        let kept = if let Some(start) = self.suffix_start(stream) {
            // The opposite-stream prefix is already in its final order. Do
            // not read/move it, even under repeated small selected flushes.
            for event in &self.entries[start..] {
                debug_assert_eq!(event.target, target);
                event.write_to(writer)?;
            }
            start
        } else {
            let mut kept = 0;
            for index in 0..self.entries.len() {
                if self.entries[index].target == target {
                    self.entries[index].write_to(writer)?;
                } else {
                    self.entries.swap(kept, index);
                    kept += 1;
                }
            }
            kept
        };
        writer.flush()?;
        self.entries.truncate(kept);
        self.streams[stream] = StreamSummary::default();
        // All retained entries are now from the other stream.
        self.streams[1 - stream].first = 0;
        Ok(())
    }
}

#[cfg(test)]
mod output_suffix_tests {
    use super::*;

    fn append<'a>(queue: &mut QueuedOutput<'a>, target: OutputTarget, text: &'a str, spacer: bool) {
        queue.push(OutputEvent {
            target,
            value: PrintValue::String(text),
            leading_space: spacer,
            newline: false,
        });
    }

    #[test]
    fn suffix_certificate_matches_all_short_stream_sequences_and_reuses_after_flush() {
        const STREAMS: [OutputTarget; 2] = [OutputTarget::Stdout, OutputTarget::Stderr];
        for count in 0..=8 {
            for flags in 0usize..(1 << count) {
                for (selected, target) in STREAMS.into_iter().enumerate() {
                    let mut queue = QueuedOutput::default();
                    let mut stream_at = Vec::new();
                    for ordinal in 0..count {
                        let stream = (flags >> ordinal) & 1;
                        stream_at.push(stream);
                        append(&mut queue, STREAMS[stream], "X", ordinal % 2 == 1);
                    }
                    let independent = stream_at
                        .iter()
                        .position(|&stream| stream == selected)
                        .filter(|&first| {
                            stream_at[first..].iter().all(|&stream| stream == selected)
                        });
                    assert_eq!(queue.suffix_start(selected), independent);
                    assert_eq!(queue.len(), count + count / 2);

                    let expected = |stream: usize| {
                        let mut bytes = Vec::new();
                        for (index, &entry) in stream_at.iter().enumerate() {
                            if entry == stream {
                                if index % 2 == 1 {
                                    bytes.push(b' ');
                                }
                                bytes.push(b'X');
                            }
                        }
                        bytes
                    };
                    let mut actual = Vec::new();
                    queue.flush_selected(target, &mut actual).unwrap();
                    assert_eq!(actual, expected(selected));
                    assert_eq!(queue.len(), expected(1 - selected).len());
                    append(&mut queue, target, "tail", true);
                    assert_eq!(queue.suffix_start(selected), Some(queue.entries.len() - 1));
                    actual.clear();
                    queue.flush_selected(target, &mut actual).unwrap();
                    assert_eq!(actual, b" tail");
                    actual.clear();
                    queue
                        .flush_selected(STREAMS[1 - selected], &mut actual)
                        .unwrap();
                    assert_eq!(actual, expected(1 - selected));
                    assert_eq!(queue.len(), 0);
                }
            }
        }
    }
}

struct PendingOutput<'a> {
    arguments: &'a [ResolvedArgument],
    target: OutputTarget,
    newline: bool,
    span: Span,
    index: usize,
    values: OutputValues<'a>,
}

const SLOTS_PER_MASK_WORD: usize = u64::BITS as usize;
const POSTCONDITION_MASK_WORDS: usize = MAX_FUNCTION_PARAMETERS.div_ceil(SLOTS_PER_MASK_WORD);

/// Return-time release uses an allocation-free mask covering every legal
/// signature. Keep the conservative behavior when the contract scan is large.
fn preserved_postcondition_slots(
    contracts: &[crate::resolver::ResolvedContract],
    parameters: usize,
) -> Option<[u64; POSTCONDITION_MASK_WORDS]> {
    const MAX_SCAN_ITEMS: usize = 256;
    if parameters > MAX_FUNCTION_PARAMETERS || contracts.len() > MAX_SCAN_ITEMS {
        return None;
    }
    let mut remaining = MAX_SCAN_ITEMS - contracts.len();
    let mut live = [0; POSTCONDITION_MASK_WORDS];
    for contract in contracts.iter().filter(|contract| contract.postcondition) {
        remaining = remaining.checked_sub(contract.expression.slots.len())?;
        for &slot in contract.expression.slots.iter().flatten() {
            if slot < parameters {
                live[slot / SLOTS_PER_MASK_WORD] |= 1u64 << (slot % SLOTS_PER_MASK_WORD);
            }
        }
    }
    Some(live)
}

const MAX_CALL_TRACE_SITES: usize = 16;

/// A tail transfer retains diagnostic locations without retaining frames.
/// A ring overwrites the oldest location without moving the surviving ones.
#[derive(Default)]
struct TailSites(VecDeque<Span>);

impl TailSites {
    fn remember(&mut self, span: Span) {
        // The active call site is not stored here.
        if self.0.len() == MAX_CALL_TRACE_SITES - 1 {
            let _ = self.0.pop_front();
        }
        self.0.push_back(span);
    }

    fn newest_first(&self) -> impl Iterator<Item = Span> + '_ {
        self.0.iter().rev().copied()
    }
}

struct Frame<'a> {
    function: Option<usize>,
    call_span: Span,
    /// Up to 15 earlier call sites from terminal self-transfers. The active
    /// call site is stored separately to keep total diagnostics bounded.
    tail_sites: TailSites,
    operations: &'a [ResolvedOperation],
    retirement: Option<&'a RetirementPlan>,
    previous_operation: Option<usize>,
    environment: Vec<Value>,
    supplied: Vec<bool>,
    pc: usize,
    stage: Stage,
    expression: Option<&'a ResolvedExpression>,
    completion: Completion<'a>,
    workspace: Workspace,
    output: Option<PendingOutput<'a>>,
    result: Value,
}

type FrameStorage = (Vec<Value>, Vec<bool>, Workspace);

impl<'a> Frame<'a> {
    fn take_storage(&mut self) -> FrameStorage {
        // Outgoing arguments already own their values. Release every old
        // binding/temporary before starting the next invocation's defaults.
        self.environment.fill(Value::Unit);
        self.supplied.fill(false);
        (
            std::mem::take(&mut self.environment),
            std::mem::take(&mut self.supplied),
            std::mem::take(&mut self.workspace),
        )
    }

    fn take_spare_storage(&mut self) -> Option<FrameStorage> {
        if self.environment.capacity().max(self.supplied.capacity()) > MAX_SPARE_BUFFER_ITEMS {
            return None;
        }
        self.workspace.retire_for_reuse(MAX_SPARE_BUFFER_ITEMS);
        Some(self.take_storage())
    }
    fn start(&mut self, expression: &'a ResolvedExpression, completion: Completion<'a>) {
        self.workspace.start(expression);
        self.expression = Some(expression);
        self.completion = completion;
    }
    fn enter_needs(&mut self) {
        self.stage = Stage::Needs(0);
        if let Some(plan) = self.retirement {
            self.retire(plan.on_entry());
        }
    }

    fn retire_previous_operation(&mut self) {
        if let (Some(plan), Some(origin)) = (self.retirement, self.previous_operation.take()) {
            self.retire(plan.on_edge(origin, self.pc));
        }
    }

    fn retire(&mut self, slots: &[usize]) {
        for &slot in slots {
            self.environment[slot] = Value::Unit;
        }
    }

    fn next_missing_default(&mut self, cursor: usize) -> Option<usize> {
        let missing = self.supplied[cursor..]
            .iter()
            .position(|&supplied| !supplied)
            .map(|index| cursor + index);
        let stop = missing.unwrap_or(self.supplied.len());
        if let Some(plan) = self.retirement {
            // The preceding cursor slot has just completed evaluation on a
            // resumed frame. Everything up to the next omission was supplied.
            // No evaluation or budget charge can occur within that run.
            for slot in plan.after_defaults(cursor.saturating_sub(1)..stop) {
                self.environment[slot] = Value::Unit;
            }
        }
        missing
    }

    fn retire_after_contract(&mut self) {
        // A nested call may suspend the active condition. Its stage
        // already points at the next contract, but retirement waits for
        // the current condition to complete successfully.
        if let (Stage::Needs(next) | Stage::Ensures(next), Some(plan)) =
            (&self.stage, self.retirement)
        {
            debug_assert!(*next > 0);
            for slot in plan.after_contract(*next - 1) {
                self.environment[slot] = Value::Unit;
            }
        }
    }

    /// The returning expression has handed off all remaining work, so its
    /// outgoing arguments/IO values now own the handles they still need.
    /// Keep the caller frame and its accounting, but not its dead payloads.
    fn release_suspended_return(&mut self, program: &ResolvedProgram) {
        debug_assert!(matches!(self.completion, Completion::Return));
        let postconditions = self.release_return_body(program);
        self.completion = Completion::ReturnReleased { postconditions };
    }

    fn release_return_body(&mut self, program: &ResolvedProgram) -> bool {
        let Some(id) = self.function else {
            return false;
        };
        let function = &program.functions[id];
        let postconditions = function
            .contracts
            .iter()
            .any(|contract| contract.postcondition);
        let preserved_parameters = if postconditions {
            program.function_metadata(id).parameters.len()
        } else {
            0
        };
        // Use the compiler's complete postcondition read mask when planning
        // succeeded. It includes inline parameters and remains exact even for
        // contracts above the interpreter's small fallback scan limit.
        if preserved_parameters != 0 {
            let compiled = self.retirement.and_then(RetirementPlan::postcondition_live);
            let scanned = if compiled.is_none() {
                preserved_postcondition_slots(&function.contracts, preserved_parameters)
            } else {
                None
            };
            // An explicit return never follows a normal retirement edge,
            // so release body-only arguments here before running ensures.
            if let Some(live) = compiled.or(scanned.as_ref().map(|mask| &mask[..])) {
                for (slot, value) in self.environment[..preserved_parameters]
                    .iter_mut()
                    .enumerate()
                {
                    if live[slot / SLOTS_PER_MASK_WORD] & (1u64 << (slot % SLOTS_PER_MASK_WORD))
                        == 0
                    {
                        *value = Value::Unit;
                    }
                }
            }
        }
        // Release locals, including those bypassed by an early return.
        for slot in &mut self.environment[preserved_parameters..] {
            *slot = Value::Unit;
        }
        postconditions
    }

    fn finish(&mut self, program: &ResolvedProgram, value: Value) {
        let postconditions = self.release_return_body(program);
        self.publish_return(program, value, postconditions);
    }

    fn publish_return(&mut self, program: &ResolvedProgram, value: Value, postconditions: bool) {
        self.previous_operation = None;
        let Some(id) = self.function else {
            self.result = value;
            self.stage = Stage::Done;
            return;
        };
        let function = &program.functions[id];
        if let Some(slot) = function.result_slot {
            self.environment[slot] = value;
        } else {
            self.result = value;
        }
        self.stage = if postconditions {
            Stage::Ensures(0)
        } else {
            Stage::Done
        };
    }

    fn take_result(&mut self, program: &ResolvedProgram) -> Value {
        let result = self
            .function
            .and_then(|id| program.functions[id].result_slot)
            .map_or(&mut self.result, |slot| &mut self.environment[slot]);
        std::mem::replace(result, Value::Unit)
    }
}

pub(super) fn prepare<'a>(
    program: &'a ResolvedProgram,
    capture: bool,
    options: ExecutionOptions,
    input: &mut InputState<'_>,
) -> Result<Vec<OutputEvent<'a>>, Diagnostic> {
    let mut unused = ExecutionUsage::default();
    run_plan(program, None, capture, options, input, &mut unused).map(|(_, events)| events)
}

/// Enter the same resumable frame machine from a checked Rust host reference.
/// The supplied arguments were validated by NamedCallableRef; no separate
/// expression evaluator, contract engine or function-dispatch path is added.
pub(super) fn prepare_named_call<'a>(
    program: &'a ResolvedProgram,
    function: usize,
    arguments: Vec<Option<Value>>,
    capture: bool,
    options: ExecutionOptions,
    input: &mut InputState<'_>,
) -> Result<(Value, Vec<OutputEvent<'a>>), Diagnostic> {
    let mut unused = ExecutionUsage::default();
    prepare_named_call_with_usage(
        program,
        function,
        arguments,
        capture,
        options,
        input,
        &mut unused,
    )
}

/// Measure successful budget charges even on the evaluator's failure path.
pub(super) fn prepare_named_call_with_usage<'a>(
    program: &'a ResolvedProgram,
    function: usize,
    arguments: Vec<Option<Value>>,
    capture: bool,
    options: ExecutionOptions,
    input: &mut InputState<'_>,
    usage: &mut ExecutionUsage,
) -> Result<(Value, Vec<OutputEvent<'a>>), Diagnostic> {
    run_plan(
        program,
        Some((function, arguments)),
        capture,
        options,
        input,
        usage,
    )
}

fn run_plan<'a>(
    program: &'a ResolvedProgram,
    entry: Option<(usize, Vec<Option<Value>>)>,
    capture: bool,
    options: ExecutionOptions,
    input: &mut InputState<'_>,
    usage: &mut ExecutionUsage,
) -> Result<(Value, Vec<OutputEvent<'a>>), Diagnostic> {
    *usage = ExecutionUsage::default();
    let is_host_call = entry.is_some();
    let mut budget = Budget::new(options.limits.max_steps)
        .with_vector_bytes(options.max_vector_bytes)
        .with_text_bytes(options.max_text_bytes)
        .with_tuple_bytes(options.max_tuple_bytes)
        .with_array_bytes(options.max_array_bytes)
        .with_bigint_limits(options.max_bigint_digits, options.max_bigint_bytes);
    let initial = if let Some((id, arguments)) = entry {
        let function = program.functions.get(id).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::UnknownFunction,
                Span::default(),
                "host callable target is missing from its compiled snapshot",
            )
        })?;
        let span = program.function_metadata(id).span;
        if arguments.len() > function.defaults.len()
            || function
                .defaults
                .iter()
                .enumerate()
                .any(|(index, default)| {
                    default.is_none() && arguments.get(index).and_then(Option::as_ref).is_none()
                })
        {
            return Err(Diagnostic::new(
                DiagnosticKind::CallArguments,
                span,
                "host invocation has missing or excessive positional arguments",
            ));
        }
        if options.max_call_depth == 0 {
            return Err(limit(
                span,
                "function call depth",
                options.max_call_depth,
                "max_call_depth",
            ));
        }
        if options.max_calls == 0 {
            return Err(limit(
                span,
                "total function call",
                options.max_calls,
                "max_calls",
            ));
        }
        if function.slots > options.max_live_slots {
            return Err(limit(
                span,
                "live binding slot",
                options.max_live_slots,
                "max_live_slots",
            ));
        }
        // Match the normal direct-call initialization charge. Host-owned
        // argument payloads already exist; creating them is not billed here.
        budget.charge(1 + function.slots as u64, span)?;
        let mut environment = vec![Value::Unit; function.slots];
        let mut supplied = vec![false; function.defaults.len()];
        for (index, argument) in arguments.into_iter().enumerate() {
            if let Some(argument) = argument {
                environment[index] = argument;
                supplied[index] = true;
            }
        }
        Frame {
            function: Some(id),
            call_span: span,
            tail_sites: Default::default(),
            operations: &function.statements,
            retirement: function.retirement.as_deref(),
            previous_operation: None,
            environment,
            supplied,
            pc: 0,
            stage: Stage::Defaults(0),
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        }
    } else {
        if program.binding_count() > options.max_live_slots {
            return Err(limit(
                Span::default(),
                "live binding slot",
                options.max_live_slots,
                "max_live_slots",
            ));
        }
        Frame {
            function: None,
            call_span: Span::default(),
            tail_sites: Default::default(),
            operations: &program.statements,
            retirement: program.retirement.as_deref(),
            previous_operation: None,
            environment: vec![Value::Unit; program.binding_count()],
            supplied: Vec::new(),
            pc: 0,
            stage: Stage::Body,
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        }
    };
    let mut live_slots = initial.environment.len();
    let mut frames = vec![initial];
    let mut spares = FrameStoragePool::default();
    let mut literal_dispatch = LiteralDispatch::default();
    let mut events = QueuedOutput::default();
    let mut output_spare = Vec::new();
    let mut literals = LiteralCache::default();
    let mut calls = u64::from(is_host_call);
    let mut prints = 0;
    let mut captured = 0_usize;
    let mut final_result = Value::Unit;
    let outcome = (|| -> Result<(), Diagnostic> {
        while !frames.is_empty() {
            // A host-initiated call logically has a file-frame parent for
            // the existing max_call_depth comparison, but allocates no file slots.
            let depth = frames.len() + usize::from(is_host_call);
            let frame = frames.last_mut().unwrap();
            if let Some(expression) = frame.expression {
                match frame.workspace.resume(
                    expression,
                    &frame.environment,
                    &mut budget,
                    Some(&mut literals),
                )? {
                    Evaluation::Io {
                        builtin,
                        prompt,
                        fallback,
                        span,
                    } => {
                        if matches!(frame.completion, Completion::Return)
                            && frame.workspace.can_forward_call(0)
                        {
                            // IO removed its prompt/fallback from the value
                            // stack. They independently own any aliased values.
                            frame.release_suspended_return(program);
                        }
                        if let Some(target) = builtin.output_target() {
                            prints = charge_print(prints, options, span)?;
                            charge_capture_bytes(0, &mut captured, options, span)?;
                            if let Some(writer) = input.output_writer(target) {
                                // Publish only this stream. Earlier output on the
                                // other stream stays buffered until its own flush
                                // or successful completion.
                                let failure = |_| {
                                    Diagnostic::new(
                                        DiagnosticKind::StreamFlush,
                                        span,
                                        "could not flush the selected program output stream",
                                    )
                                    .with_help("check the selected host writer and its destination")
                                };
                                // Charge the same ordered queue work even
                                // when presence metadata makes the scan unnecessary.
                                budget.charge(events.len() as u64, span)?;
                                events.flush_selected(target, writer).map_err(failure)?;
                            } else if capture {
                                events.push(OutputEvent::flush(target));
                            }
                            frame.workspace.accept(Value::Unit);
                            continue;
                        }
                        let read = if let Some(prompt) = prompt {
                            input.ask(prompt.as_str().expect("typed prompt"), &mut budget, span)
                        } else {
                            input.read_line(&mut budget, span)
                        }?;
                        if builtin == IoBuiltin::TryReadLine {
                            let present = read.is_some();
                            let line = read.unwrap_or_else(|| Value::from(""));
                            frame
                                .workspace
                                .accept_input_tuple(present, line, &mut budget, span)?;
                            continue;
                        }
                        let value = read
                            .or(fallback)
                            .ok_or_else(|| crate::input::end_of_input(span))?;
                        frame
                            .workspace
                            .accept(builtin.convert(value, &mut budget, span)?);
                    }
                    Evaluation::Call {
                        node,
                        argument_count,
                        span,
                    } => {
                        let call = expression.calls[node]
                            .as_ref()
                            .expect("resolved call identity");
                        let ResolvedCall::User {
                            function: id,
                            parameters,
                        } = call
                        else {
                            unreachable!("native kernels complete in the expression workspace")
                        };
                        let function = &program.functions[*id];
                        // Preserve ordinary cross-function depth unless this
                        // edge joins members of the same recursive group.
                        // No caller postcondition may be left behind.
                        let forward_result = matches!(frame.completion, Completion::Return)
                            && frame.workspace.can_forward_call(argument_count);
                        let terminal = forward_result
                            && frame.function.is_some_and(|current| {
                                let caller = &program.functions[current];
                                (current == *id
                                    || (caller.mutual_tail_group.is_some()
                                        && caller.mutual_tail_group == function.mutual_tail_group))
                                    && !caller.contracts.iter().any(|c| c.postcondition)
                            });
                        if !terminal && depth > options.max_call_depth {
                            return Err(limit(
                                span,
                                "function call depth",
                                options.max_call_depth,
                                "max_call_depth",
                            ));
                        }
                        if calls >= options.max_calls {
                            return Err(limit(
                                span,
                                "total function call",
                                options.max_calls,
                                "max_calls",
                            ));
                        }
                        let remaining_slots =
                            live_slots - if terminal { frame.environment.len() } else { 0 };
                        if function.slots > options.max_live_slots.saturating_sub(remaining_slots) {
                            return Err(limit(
                                span,
                                "live binding slot",
                                options.max_live_slots,
                                "max_live_slots",
                            ));
                        }
                        // Charge frame initialization before allocating its storage.
                        budget.charge(1 + function.slots as u64, span)?;
                        calls += 1;
                        live_slots = remaining_slots + function.slots;
                        if forward_result && !terminal {
                            frame.release_suspended_return(program);
                        }
                        let mut trim_tail_scratch = false;
                        let (mut environment, mut supplied, mut workspace) = if terminal {
                            // Outgoing values are owned by the workspace. Clear
                            // the old frame, then resize both slot arrays to the
                            // callee's declared layout before placing arguments.
                            let (mut environment, mut supplied, workspace) = frame.take_storage();
                            trim_tail_scratch = resize_tail_buffers(
                                &mut environment,
                                &mut supplied,
                                function.slots,
                                function.defaults.len(),
                            );
                            (environment, supplied, workspace)
                        } else if let Some((mut environment, mut supplied, workspace)) =
                            spares.take(function.slots, function.defaults.len())
                        {
                            environment.resize(function.slots, Value::Unit);
                            supplied.resize(function.defaults.len(), false);
                            (environment, supplied, workspace)
                        } else {
                            (
                                vec![Value::Unit; function.slots],
                                vec![false; function.defaults.len()],
                                Workspace::default(),
                            )
                        };
                        let caller = if terminal {
                            &mut workspace
                        } else {
                            &mut frame.workspace
                        };
                        caller.transfer_call_arguments(
                            argument_count,
                            parameters,
                            &mut environment,
                            &mut supplied,
                        );
                        if trim_tail_scratch {
                            // Only after moving outgoing values, trim scratch
                            // left by the much wider predecessor.
                            workspace.retire_for_reuse(MAX_SPARE_BUFFER_ITEMS.max(function.slots));
                        } else if terminal {
                            workspace.clear();
                        }
                        let mut tail_sites = TailSites::default();
                        if terminal {
                            // Keep a bounded source trace of the logical
                            // invocations, without retaining their storage.
                            tail_sites = std::mem::take(&mut frame.tail_sites);
                            tail_sites.remember(frame.call_span);
                        }
                        let new_frame = Frame {
                            function: Some(*id),
                            call_span: span,
                            tail_sites,
                            operations: &function.statements,
                            retirement: function.retirement.as_deref(),
                            previous_operation: None,
                            environment,
                            supplied,
                            pc: 0,
                            stage: Stage::Defaults(0),
                            expression: None,
                            completion: Completion::Discard,
                            workspace,
                            output: None,
                            result: Value::Unit,
                        };
                        if terminal {
                            *frame = new_frame;
                        } else {
                            frames.push(new_frame);
                        }
                    }
                    Evaluation::Complete(value) => {
                        frame.expression = None;
                        match std::mem::replace(&mut frame.completion, Completion::Discard) {
                            Completion::Store(slot) => frame.environment[slot] = value,
                            Completion::TupleSet(slot, index, span) => {
                                let original = frame.environment[slot]
                                    .as_tuple()
                                    .expect("tuple assignment was type checked");
                                let members = original.elements();
                                // Charge the full new payload before constructing a replacement.
                                budget.charge(members.len() as u64, span)?;
                                let bytes =
                                    TupleValue::allocation_bytes(members).ok_or_else(|| {
                                        Diagnostic::new(
                                            DiagnosticKind::TupleAllocation,
                                            span,
                                            "tuple replacement allocation size overflow",
                                        )
                                    })?;
                                budget.charge_tuple_allocation(bytes, span)?;
                                let mut replacement = Vec::new();
                                replacement.try_reserve_exact(members.len()).map_err(|_| {
                                    Diagnostic::new(
                                        DiagnosticKind::TupleAllocation,
                                        span,
                                        "could not reserve tuple replacement storage",
                                    )
                                })?;
                                if index >= members.len() {
                                    return Err(Diagnostic::new(
                                        DiagnosticKind::TupleIndex,
                                        span,
                                        "resolved tuple assignment index is out of bounds",
                                    ));
                                }
                                let updated = original
                                    .replace_checked(index, value, replacement)
                                    .ok_or_else(|| {
                                    Diagnostic::new(
                                        DiagnosticKind::TupleLimit,
                                        span,
                                        "tuple replacement violates its structural type limits",
                                    )
                                })?;
                                frame.environment[slot] = Value::Tuple(updated);
                            }
                            Completion::Propagate(slot, plan) => {
                                let Value::Variant(value) = value else {
                                    unreachable!("propagation operand has checked variant type");
                                };
                                if value.tag() == plan.success_tag {
                                    frame.environment[slot] = value
                                        .payload()
                                        .expect("success case has a payload")
                                        .clone();
                                } else {
                                    debug_assert_eq!(value.tag(), plan.failure_tag);
                                    let forwarded = value.retype_checked(plan.outer.clone());
                                    frame.finish(program, Value::Variant(forwarded));
                                }
                            }
                            Completion::Match(dispatch) => {
                                let (tag, payload) = match &value {
                                    Value::Variant(variant) => {
                                        (usize::from(variant.tag()), variant.payload())
                                    }
                                    Value::Boolean(boolean) => (usize::from(*boolean), None),
                                    _ => unreachable!("match subject has a checked match type"),
                                };
                                let target = &dispatch[tag];
                                if let Some(pattern) = &target.payload {
                                    destructure(
                                        payload.expect("matched case declares a payload"),
                                        &pattern.steps,
                                        &mut frame.environment,
                                        &mut budget,
                                        pattern.span,
                                    )?;
                                }
                                frame.pc = target.instruction;
                            }
                            Completion::LiteralMatch(cases, otherwise, span) => {
                                if let Some((ordinal, work)) =
                                    literal_dispatch.lookup(cases, &value, budget.remaining_steps())
                                {
                                    budget.charge(work, span)?;
                                    frame.pc =
                                        cases.get(ordinal).map_or(otherwise, |(_, target)| *target);
                                    continue;
                                }
                                let mut target = otherwise;
                                for (case, instruction) in cases {
                                    // The number of cases is statically bounded and
                                    // text comparisons pay for the full candidate bytes
                                    // before performing the comparison.
                                    let cost = comparison_cost(case);
                                    budget.charge(cost, span)?;
                                    let matched = match (case, &value) {
                                        (MatchLiteral::Integer(want), Value::Integer(actual)) => {
                                            want == actual
                                        }
                                        (MatchLiteral::Text(want), Value::String(actual)) => {
                                            want.as_str() == actual.as_ref()
                                        }
                                        _ => unreachable!("scalar literal subject is checked"),
                                    };
                                    if matched {
                                        target = *instruction;
                                        break;
                                    }
                                }
                                frame.pc = target;
                            }
                            Completion::Destructure(steps, span) => {
                                destructure(
                                    &value,
                                    steps,
                                    &mut frame.environment,
                                    &mut budget,
                                    span,
                                )?;
                            }
                            Completion::RepeatCount(count_slot, index_slot, span) => {
                                let count = value.require_integer(span)?;
                                if count < 0 {
                                    return Err(Diagnostic::new(
                                        DiagnosticKind::RepeatCount,
                                        span,
                                        "repeat count must be nonnegative",
                                    )
                                    .with_help(
                                        "use zero to skip the loop or a positive integer count",
                                    ));
                                }
                                frame.environment[count_slot] = Value::Integer(count);
                                frame.environment[index_slot] = Value::Integer(0);
                            }
                            Completion::Update(slot, operator, previous, span) => {
                                frame.environment[slot] = evaluator::apply_binary_with_budget(
                                    operator,
                                    &previous,
                                    &value,
                                    &mut budget,
                                    span,
                                )?;
                            }
                            Completion::Guard(target, span) => {
                                if !value.require_boolean(span)? {
                                    frame.pc = target;
                                }
                            }
                            Completion::Discard => {}
                            Completion::Return => frame.finish(program, value),
                            Completion::ReturnReleased { postconditions } => {
                                frame.publish_return(program, value, postconditions);
                            }
                            Completion::Assert(span, message) => {
                                if !value.require_boolean(span)? {
                                    let description = match message {
                                        Some(message) => format!("assertion failed: {message:?}"),
                                        None => "assertion failed".into(),
                                    };
                                    return Err(Diagnostic::new(
                                        DiagnosticKind::AssertionFailure,
                                        span,
                                        description,
                                    )
                                    .with_help("review the tested condition and its inputs"));
                                }
                            }
                            Completion::Contract(post, span) => {
                                if !value.require_boolean(span)? {
                                    let name =
                                        &program.function_metadata(frame.function.unwrap()).name;
                                    return Err(Diagnostic::new(
                                        DiagnosticKind::ContractViolation,
                                        span,
                                        format!(
                                            "{} contract failed in funcra {}",
                                            if post { "ensures" } else { "needs" },
                                            bounded_name(name)
                                        ),
                                    ));
                                }
                                frame.retire_after_contract();
                            }
                            Completion::Output => {
                                if let Some(number) = value.as_bigint() {
                                    budget.charge(
                                        number.decimal_digits() as u64,
                                        frame.output.as_ref().unwrap().span,
                                    )?;
                                }
                                if let Some(work) = value.composite_work() {
                                    budget.charge(work, frame.output.as_ref().unwrap().span)?;
                                }
                                if let Some(tile) = value.as_tile() {
                                    // Formatting visits cells and row delimiters,
                                    // including rows of a zero-width tile.
                                    budget.charge(
                                        (tile.len() + tile.height()) as u64,
                                        frame.output.as_ref().unwrap().span,
                                    )?;
                                }
                                if let Some(vector) = value.as_vector() {
                                    budget.charge(
                                        vector.len() as u64,
                                        frame.output.as_ref().unwrap().span,
                                    )?;
                                }
                                if let Some(array) = value.as_integers() {
                                    budget.charge(
                                        array.len() as u64,
                                        frame.output.as_ref().unwrap().span,
                                    )?;
                                }
                                let output = frame.output.as_mut().unwrap();
                                let value = PrintValue::Value(value);
                                charge_capture(&value, &mut captured, options, output.span)?;
                                if capture {
                                    output.values.push(value, &mut output_spare);
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if let Some(output) = &mut frame.output {
                if let Some(argument) = output.arguments.get(output.index) {
                    if output.index > 0 {
                        budget.charge(1, output.span)?;
                        charge_capture(
                            &PrintValue::String(" "),
                            &mut captured,
                            options,
                            output.span,
                        )?;
                    }
                    output.index += 1;
                    match argument {
                        ResolvedArgument::String(text) => {
                            let value = PrintValue::String(text);
                            charge_capture(&value, &mut captured, options, output.span)?;
                            if capture {
                                output.values.push(value, &mut output_spare);
                            }
                        }
                        ResolvedArgument::Expression(expression) => {
                            frame.start(expression, Completion::Output)
                        }
                    }
                } else {
                    let output = frame.output.take().unwrap();
                    if output.newline && output.arguments.is_empty() {
                        charge_capture(
                            &PrintValue::String(""),
                            &mut captured,
                            options,
                            output.span,
                        )?;
                        if capture {
                            events.push(OutputEvent {
                                target: output.target,
                                value: PrintValue::String(""),
                                leading_space: false,
                                newline: true,
                            });
                        }
                    }
                    output.values.finish(
                        output.target,
                        output.newline,
                        &mut events,
                        &mut output_spare,
                    );
                }
                continue;
            }
            match frame.stage {
                Stage::Defaults(cursor) => {
                    let Some(index) = frame.next_missing_default(cursor) else {
                        frame.enter_needs();
                        continue;
                    };
                    let function = &program.functions[frame.function.unwrap()];
                    let default = function.defaults[index]
                        .as_ref()
                        .expect("checked missing arguments");
                    frame.stage = Stage::Defaults(index + 1);
                    budget.charge(1, default.syntax.nodes()[default.syntax.root()].span)?;
                    frame.start(default, Completion::Store(index));
                }
                Stage::Needs(index) | Stage::Ensures(index) => {
                    let post = matches!(frame.stage, Stage::Ensures(_));
                    if let Some(id) = frame.function {
                        let contracts = &program.functions[id].contracts;
                        if let Some(contract) = contracts.get(index) {
                            frame.stage = if post {
                                Stage::Ensures(index + 1)
                            } else {
                                Stage::Needs(index + 1)
                            };
                            if contract.postcondition == post {
                                budget.charge(1, contract.span)?;
                                frame.start(
                                    &contract.expression,
                                    Completion::Contract(post, contract.span),
                                );
                            }
                            continue;
                        }
                    }
                    if post {
                        frame.stage = Stage::Done;
                    } else {
                        frame.stage = Stage::Body;
                    }
                }
                Stage::Body => loop {
                    // Synchronous operations leave this frame runnable. Keep
                    // dispatching until a new expression/output or stage change.
                    // Always retire the edge to the actual PC before charging
                    // the next operation, including when taking an inner backedge.
                    frame.retire_previous_operation();
                    let Some(operation) = frame.operations.get(frame.pc) else {
                        frame.finish(program, Value::Unit);
                        break;
                    };
                    // Retire is storage bookkeeping, not a source statement.
                    // It leaves existing instruction/step budgets unchanged.
                    if !matches!(&operation.kind, ResolvedStatement::Retire { .. }) {
                        budget.charge(1, operation.span)?;
                    }
                    if frame.retirement.is_some() {
                        frame.previous_operation = Some(frame.pc);
                    }
                    frame.pc += 1;
                    match &operation.kind {
                        ResolvedStatement::RepeatInit {
                            count,
                            count_slot,
                            index_slot,
                        } => {
                            frame.start(
                                count,
                                Completion::RepeatCount(*count_slot, *index_slot, operation.span),
                            );
                        }
                        ResolvedStatement::RepeatGuard {
                            count_slot,
                            index_slot,
                            target,
                        } => {
                            if frame.environment[*index_slot].require_integer(operation.span)?
                                >= frame.environment[*count_slot].require_integer(operation.span)?
                            {
                                frame.pc = *target;
                            }
                            continue;
                        }
                        ResolvedStatement::RepeatNext { index_slot } => {
                            let next = frame.environment[*index_slot]
                                .require_integer(operation.span)?
                                .checked_add(1)
                                .ok_or_else(|| {
                                    Diagnostic::new(
                                        DiagnosticKind::ArithmeticOverflow,
                                        operation.span,
                                        "repeat index overflow",
                                    )
                                })?;
                            frame.environment[*index_slot] = Value::Integer(next);
                            continue;
                        }
                        ResolvedStatement::Jump { target } => {
                            frame.pc = *target;
                            continue;
                        }
                        ResolvedStatement::LoopControl { target, retire } => {
                            frame.retire(retire);
                            frame.pc = *target;
                            continue;
                        }
                        ResolvedStatement::Retire { slots } => {
                            frame.retire(slots);
                            continue;
                        }
                        ResolvedStatement::JumpIfFalse { condition, target } => {
                            frame.start(
                                condition,
                                Completion::Guard(
                                    *target,
                                    condition.syntax.nodes()[condition.syntax.root()].span,
                                ),
                            );
                        }
                        ResolvedStatement::Store { slot, value } => {
                            frame.start(value, Completion::Store(*slot))
                        }
                        ResolvedStatement::TupleSet {
                            slot,
                            index,
                            value,
                            index_span,
                        } => frame.start(value, Completion::TupleSet(*slot, *index, *index_span)),
                        ResolvedStatement::Propagate { slot, value, plan } => {
                            frame.start(value, Completion::Propagate(*slot, plan))
                        }
                        ResolvedStatement::Match { value, dispatch } => {
                            frame.start(value, Completion::Match(dispatch));
                        }
                        ResolvedStatement::MatchLiteral {
                            value,
                            cases,
                            otherwise,
                        } => {
                            frame.start(
                                value,
                                Completion::LiteralMatch(cases, *otherwise, operation.span),
                            );
                        }
                        ResolvedStatement::Destructure { steps, value } => {
                            frame.start(value, Completion::Destructure(steps, operation.span))
                        }
                        ResolvedStatement::Update {
                            slot,
                            operator,
                            value,
                            operator_span,
                        } => {
                            frame.start(
                                value,
                                Completion::Update(
                                    *slot,
                                    *operator,
                                    frame.environment[*slot].clone(),
                                    *operator_span,
                                ),
                            );
                        }
                        ResolvedStatement::Call { expression } => {
                            frame.start(expression, Completion::Discard)
                        }
                        ResolvedStatement::Assert { condition, message } => {
                            frame.start(
                                condition,
                                Completion::Assert(operation.span, message.as_deref()),
                            );
                        }
                        ResolvedStatement::Return { value: Some(value) } => {
                            frame.start(value, Completion::Return)
                        }
                        ResolvedStatement::Return { value: None } => {
                            frame.finish(program, Value::Unit)
                        }
                        ResolvedStatement::Output {
                            arguments,
                            target,
                            newline,
                        } => {
                            prints = charge_print(prints, options, operation.span)?;
                            frame.output = Some(PendingOutput {
                                arguments,
                                target: *target,
                                newline: *newline,
                                span: operation.span,
                                index: 0,
                                values: OutputValues::default(),
                            });
                        }
                    }
                    break;
                },
                Stage::Done => {
                    let mut finished = frames.pop().unwrap();
                    live_slots -= finished.environment.len();
                    let result = finished.take_result(program);
                    if let Some(caller) = frames.last_mut() {
                        if let Some(storage) = finished.take_spare_storage() {
                            spares.insert(storage);
                        }
                        caller.workspace.accept(result);
                    } else {
                        final_result = result;
                    }
                }
            }
        }
        Ok(())
    })();
    // Meter actual spent work before attaching traces. Failed calls cannot
    // reset a host's cumulative accounting; unspent quotas are not charged.
    *usage = budget.usage();
    usage.calls = calls;
    usage.prints = prints;
    usage.capture_bytes = captured;
    (usage.input_reads, usage.input_bytes) = input.usage();
    outcome.map_err(|mut error| {
        let mut remaining = MAX_CALL_TRACE_SITES;
        for frame in frames.iter().rev().filter(|f| f.function.is_some()) {
            let name = &program.function_metadata(frame.function.unwrap()).name;
            for span in std::iter::once(frame.call_span).chain(frame.tail_sites.newest_first()) {
                if remaining == 0 {
                    break;
                }
                error =
                    error.with_related(span, format!("called funcra {} here", bounded_name(name)));
                remaining -= 1;
            }
            if remaining == 0 {
                break;
            }
        }
        error
    })?;
    Ok((final_result, events.entries))
}

fn limit(
    span: Span,
    resource: &str,
    configured: impl std::fmt::Display,
    field: &str,
) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::CallLimit,
        span,
        format!("{resource} limit of {configured} exceeded"),
    )
    .with_help(format!(
        "check recursion and frame size, or raise --{} / ExecutionOptions.{field}",
        field.replace('_', "-")
    ))
}

fn bounded_name(name: &str) -> String {
    name.chars().take(80).collect()
}

fn charge_capture(
    value: &PrintValue<'_>,
    used: &mut usize,
    options: ExecutionOptions,
    span: Span,
) -> Result<(), Diagnostic> {
    // Charge each snapshot's logical storage even when Arc shares the payload.
    // Validation applies the same limit without formatting or retaining values.
    let payload = match value {
        PrintValue::String(text) => text.len(),
        PrintValue::Value(Value::Tuple(tuple)) => tuple.capture_bytes(),
        PrintValue::Value(Value::Array(array)) => array.capture_bytes(),
        PrintValue::Value(Value::List(list)) => list.capture_bytes(),
        PrintValue::Value(Value::Map(map)) => map.capture_bytes(),
        PrintValue::Value(Value::Record(record)) => record.capture_bytes(),
        PrintValue::Value(Value::Variant(variant)) => variant.capture_bytes(),
        PrintValue::Value(Value::BigInt(number)) => number
            .payload_bytes()
            .max(number.decimal_digits() + usize::from(number.is_negative())),
        PrintValue::Value(Value::Decimal(_)) => 48,
        PrintValue::Value(Value::String(text)) => text.len(),
        PrintValue::Value(Value::Vector(vector)) => vector.len().saturating_mul(8),
        PrintValue::Value(Value::Integers(vector)) => vector.len().saturating_mul(8),
        PrintValue::Value(Value::Tensor(tensor)) => tensor.capture_bytes(),
        PrintValue::Value(Value::Tile(tile)) => tile.len().saturating_mul(8).saturating_add(16),
        _ => 8,
    };
    charge_capture_bytes(payload, used, options, span)
}

fn charge_print(count: usize, options: ExecutionOptions, span: Span) -> Result<usize, Diagnostic> {
    if count < options.limits.max_prints {
        return Ok(count + 1);
    }
    Err(Diagnostic::new(
        DiagnosticKind::OutputLimit,
        span,
        format!(
            "print count limit of {} exceeded",
            options.limits.max_prints
        ),
    )
    .with_help("reduce output calls or raise --max-prints / ExecutionLimits.max_prints"))
}

fn charge_capture_bytes(
    payload: usize,
    used: &mut usize,
    options: ExecutionOptions,
    span: Span,
) -> Result<(), Diagnostic> {
    let available = options.max_capture_bytes.saturating_sub(*used);
    let Some(amount) = payload
        .checked_add(64)
        .filter(|&amount| amount <= available)
    else {
        return Err(Diagnostic::new(
            DiagnosticKind::CaptureLimit,
            span,
            format!("output snapshot storage limit of {} exceeded", options.max_capture_bytes),
        )
        .with_help("reduce selected output or raise --max-capture-bytes / ExecutionOptions.max_capture_bytes"));
    };
    *used += amount;
    Ok(())
}

#[cfg(test)]
mod retirement_runtime_tests {
    use super::{Completion, Frame, Stage, Workspace};
    use crate::{diagnostics::Span, value::Value};
    use std::sync::Arc;

    #[test]
    fn tail_history_retains_only_the_latest_alias_free_spans_after_wraparound() {
        use super::{TailSites, MAX_CALL_TRACE_SITES};
        let mut history = TailSites::default();
        for start in 0..100 {
            history.remember(Span {
                start,
                end: start + 1,
            });
        }
        let retained: Vec<_> = history.newest_first().collect();
        assert_eq!(retained.len(), MAX_CALL_TRACE_SITES - 1);
        for (i, span) in retained.iter().enumerate() {
            assert_eq!(
                *span,
                Span {
                    start: 99 - i,
                    end: 100 - i
                }
            );
        }
    }

    #[test]
    fn output_spare_is_empty_reused_and_bounded() {
        use super::{
            OutputTarget, OutputValues, PrintValue, QueuedOutput, MAX_SPARE_OUTPUT_VALUES,
        };

        let mut spare = Vec::new();
        let mut events = QueuedOutput::default();
        let text: Arc<str> = Arc::from("capture belongs to the output, not the spare");
        let weak = Arc::downgrade(&text);
        let mut first = OutputValues::default();
        first.push(PrintValue::Value(Value::String(text)), &mut spare);
        first.push(PrintValue::String("another"), &mut spare);
        first.finish(OutputTarget::Stdout, true, &mut events, &mut spare);
        assert!(spare.is_empty() && spare.capacity() >= 4);
        assert!(weak.upgrade().is_some());
        events = QueuedOutput::default();
        assert!(weak.upgrade().is_none());

        let mut second = OutputValues::default();
        for _ in 0..=MAX_SPARE_OUTPUT_VALUES {
            second.push(PrintValue::String("x"), &mut spare);
        }
        assert!(spare.is_empty() && spare.capacity() == 0);
        second.finish(OutputTarget::Stdout, false, &mut events, &mut spare);
        assert_eq!(spare.capacity(), 0, "oversized scratch was not retained");
        assert_eq!(events.len(), 2 * (MAX_SPARE_OUTPUT_VALUES + 1) - 1);
        assert_eq!(events.entries.len(), MAX_SPARE_OUTPUT_VALUES + 1);

        events = QueuedOutput::default();
        let mut third = OutputValues::default();
        third.push(PrintValue::String("a"), &mut spare);
        third.push(PrintValue::String("b"), &mut spare);
        third.finish(OutputTarget::Stdout, false, &mut events, &mut spare);
        let buffer = spare.as_ptr();
        let mut fourth = OutputValues::default();
        fourth.push(PrintValue::String("c"), &mut spare);
        fourth.push(PrintValue::String("d"), &mut spare);
        let OutputValues::Several(values) = fourth else {
            panic!("two arguments must use the scratch buffer");
        };
        assert_eq!(values.as_ptr(), buffer);
    }

    #[test]
    fn pooled_storage_drops_nested_payloads_and_preserves_only_buffers() {
        use crate::value::TupleValue;
        let owned: Arc<str> = Arc::from("only owned by a nested parameter");
        let weak = Arc::downgrade(&owned);
        let tuple = TupleValue::new(vec![Value::String(owned)]).unwrap();
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Default::default(),
            operations: &[],
            retirement: None,
            previous_operation: None,
            environment: vec![Value::Tuple(tuple)],
            supplied: vec![true],
            pc: 0,
            stage: Stage::Done,
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Integer(42),
        };
        let allocation = frame.environment.as_ptr();
        assert!(weak.upgrade().is_some());
        let (storage, supplied, _) = frame.take_spare_storage().unwrap();
        assert_eq!(storage.as_ptr(), allocation);
        assert_eq!(storage, [Value::Unit]);
        assert_eq!(supplied, [false]);
        assert!(weak.upgrade().is_none());
        assert_eq!(frame.result, Value::Integer(42));

        frame.environment = vec![Value::Unit; super::MAX_SPARE_BUFFER_ITEMS + 1];
        assert!(frame.take_spare_storage().is_none());
    }

    #[test]
    fn function_completion_releases_payloads_but_preserves_contract_inputs() {
        let program = crate::compile(
            "funcra example(s: string) -> string ensures result == s; { bind temporary = \"local\"; return s; }",
        )
        .unwrap();
        let function = &program.functions[0];
        let owned_local: Arc<str> = Arc::from("retired value");
        let mut environment = vec![Value::Unit; function.slots];
        environment[0] = Value::from("parameter");
        environment[2] = Value::String(owned_local.clone());
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Default::default(),
            operations: &function.statements,
            retirement: function.retirement.as_deref(),
            previous_operation: None,
            environment,
            supplied: vec![true],
            pc: 0,
            stage: Stage::Body,
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        };
        assert_eq!(Arc::strong_count(&owned_local), 2);
        let returned: Arc<str> = Arc::from("parameter");
        frame.finish(&program, Value::String(returned.clone()));
        assert_eq!(Arc::strong_count(&owned_local), 1);
        // Only the contract result slot owns the returned payload in the frame.
        assert_eq!(Arc::strong_count(&returned), 2);
        assert_eq!(frame.environment[0].as_str(), Some("parameter"));
        assert_eq!(frame.environment[1].as_str(), Some("parameter"));
        assert_eq!(frame.environment[2], Value::Unit);
        assert!(matches!(frame.stage, Stage::Ensures(0)));
        let result = frame.take_result(&program);
        assert_eq!(result.as_str(), Some("parameter"));
        assert_eq!(frame.environment[1], Value::Unit);
        assert_eq!(Arc::strong_count(&returned), 2);
        let slots_pointer = frame.environment.as_ptr();
        let supplied_pointer = frame.supplied.as_ptr();
        let (environment, supplied, _) = frame.take_storage();
        assert_eq!(environment.as_ptr(), slots_pointer);
        assert_eq!(supplied.as_ptr(), supplied_pointer);
        assert!(environment.iter().all(|value| *value == Value::Unit));
        assert!(supplied.iter().all(|&supplied| !supplied));
        assert_eq!(result.as_str(), Some("parameter"));
    }

    #[test]
    fn return_releases_unread_parameters_before_running_ensures() {
        let program = crate::compile(
            r#"
            pure funcra example(consumed: string, needed: string) -> string
                needs text_len(consumed) > 0;
                ensures text_len(result) > 0;
                ensures text_len(needed) > 0;
                { return text_concat(consumed, needed); }
            "#,
        )
        .unwrap();
        let function = &program.functions[0];
        let consumed: Arc<str> = Arc::from("owned argument spent computing the return");
        let needed: Arc<str> = Arc::from("still readable by a later postcondition");
        let (consumed_ref, needed_ref) = (Arc::downgrade(&consumed), Arc::downgrade(&needed));
        let mut environment = vec![Value::Unit; function.slots];
        environment[0] = Value::String(consumed);
        environment[1] = Value::String(needed);
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Default::default(),
            operations: &function.statements,
            retirement: function.retirement.as_deref(),
            previous_operation: Some(0),
            environment,
            supplied: vec![true, true],
            pc: 1,
            stage: Stage::Body,
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        };

        frame.finish(&program, Value::from("return"));
        assert!(consumed_ref.upgrade().is_none());
        assert!(needed_ref.upgrade().is_some());
        assert_eq!(frame.environment[0], Value::Unit);
        assert_eq!(
            frame.environment[1].as_str(),
            Some("still readable by a later postcondition")
        );
        assert_eq!(frame.environment[2].as_str(), Some("return"));
    }

    #[test]
    fn wide_signatures_release_unread_arguments_at_the_ensure_boundary() {
        // The first high slot and the final legal slot exercise two separate
        // word boundaries; a read in a needs clause is no longer live here.
        let count = crate::ast::MAX_FUNCTION_PARAMETERS;
        let declarations = (0..count)
            .map(|slot| format!("p{slot}: string"))
            .collect::<Vec<_>>()
            .join(",");
        let last = count - 1;
        let source = format!(
            "pure funcra f({declarations}) -> string
             needs text_len(p0) > 0;
             ensures text_len(p63) > 0;
             ensures text_len(p64) > 0;
             ensures text_len(p{last}) > 0;
             ensures text_len(result) > 0;
             {{ return text_concat(p0, \" suffix\"); }}"
        );
        let program = crate::compile(&source).unwrap();
        let function = &program.functions[0];
        let mut environment = vec![Value::Unit; function.slots];
        let arguments: Vec<_> = environment[..count]
            .iter_mut()
            .enumerate()
            .map(|(slot, destination)| {
                let text: Arc<str> = Arc::from(format!("argument {slot}"));
                let weak = Arc::downgrade(&text);
                *destination = Value::String(text);
                weak
            })
            .collect();
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Default::default(),
            operations: &function.statements,
            retirement: function.retirement.as_deref(),
            previous_operation: Some(0),
            environment,
            supplied: vec![true; count],
            pc: 1,
            stage: Stage::Body,
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        };

        frame.finish(&program, Value::from("argument 0 suffix"));
        assert!(matches!(frame.stage, Stage::Ensures(0)));
        for (slot, weak) in arguments.iter().enumerate() {
            let kept = [63, 64, last].contains(&slot);
            assert_eq!(weak.upgrade().is_some(), kept, "argument slot {slot}");
            assert_eq!(frame.environment[slot] != Value::Unit, kept);
        }
        assert_eq!(frame.environment[count].as_str(), Some("argument 0 suffix"));
    }

    #[test]
    fn out_of_bounds_or_expensive_postconditions_use_conservative_retention() {
        use super::preserved_postcondition_slots;

        let expression = std::iter::repeat("text_len(parameter) > 0")
            .take(100)
            .collect::<Vec<_>>()
            .join("; ensures ");
        let source = format!(
            "pure funcra large(parameter: string) -> string ensures {expression}; {{ return parameter; }}"
        );
        let program = crate::compile(&source).unwrap();
        let contracts = &program.functions[0].contracts;
        assert_eq!(preserved_postcondition_slots(contracts, 1), None);
        assert_eq!(
            preserved_postcondition_slots(&[], crate::ast::MAX_FUNCTION_PARAMETERS + 1),
            None
        );
    }

    #[test]
    fn compiled_large_ensures_release_body_only_handles_and_keep_scalar_inputs() {
        let clauses = std::iter::repeat("text_len(needed) > threshold")
            .take(100)
            .collect::<Vec<_>>()
            .join("; ensures ");
        let source = format!(
            r#"pure funcra large(body: string, needed: string, threshold: integer) -> string
               ensures {clauses}; {{ return body + "!"; }}"#
        );
        let program = crate::compile(&source).unwrap();
        let function = &program.functions[0];
        assert!(super::preserved_postcondition_slots(&function.contracts, 3).is_none());

        let body: Arc<str> = Arc::from("last use was the return expression");
        let needed: Arc<str> = Arc::from("needed by every ensure");
        let body_ref = Arc::downgrade(&body);
        let needed_ref = Arc::downgrade(&needed);
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Default::default(),
            operations: &function.statements,
            retirement: function.retirement.as_deref(),
            previous_operation: None,
            environment: vec![
                Value::String(body),
                Value::String(needed),
                Value::Integer(3),
                Value::Unit,
            ],
            supplied: vec![true; 3],
            pc: 0,
            stage: Stage::Body,
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        };
        frame.finish(&program, Value::from("result"));
        assert!(body_ref.upgrade().is_none());
        assert!(needed_ref.upgrade().is_some());
        assert_eq!(frame.environment[2], Value::Integer(3));
        assert_eq!(frame.environment[3].as_str(), Some("result"));
    }

    #[test]
    fn no_postconditions_release_parameters_before_reuse() {
        let program = crate::compile("funcra f(s: string) -> string { return s; }").unwrap();
        let function = &program.functions[0];
        let returned: Arc<str> = Arc::from("returned through an immutable alias");
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Default::default(),
            operations: &function.statements,
            retirement: function.retirement.as_deref(),
            previous_operation: None,
            environment: vec![Value::String(returned.clone()), Value::Unit],
            supplied: vec![true],
            pc: 0,
            stage: Stage::Body,
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        };
        frame.finish(&program, Value::String(returned.clone()));
        assert!(matches!(frame.stage, Stage::Done));
        assert_eq!(frame.environment[0], Value::Unit);
        assert_eq!(Arc::strong_count(&returned), 2);
        let result = frame.take_result(&program);
        let (slots, _, _) = frame.take_spare_storage().unwrap();
        assert_eq!(slots, [Value::Unit, Value::Unit]);
        assert_eq!(result.as_str(), Some(returned.as_ref()));
    }

    #[test]
    fn default_only_payloads_retire_after_computed_and_supplied_steps() {
        let program = crate::compile(
            r#"pure funcra f(original: string, transient: string = original,
                            provided: string = transient, body: string = "body") -> string
                needs text_len(provided) > 0;
                { return body; }"#,
        )
        .unwrap();
        let function = &program.functions[0];
        let original: Arc<str> = Arc::from("original");
        let original_weak = Arc::downgrade(&original);
        let provided: Arc<str> = Arc::from("provided");
        let provided_weak = Arc::downgrade(&provided);
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Default::default(),
            operations: &function.statements,
            retirement: function.retirement.as_deref(),
            previous_operation: None,
            environment: vec![
                Value::String(original),
                Value::Unit,
                Value::String(provided),
                Value::Unit,
                Value::Unit,
            ],
            supplied: vec![true, false, true, false],
            pc: 0,
            stage: Stage::Defaults(0),
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        };

        assert_eq!(frame.next_missing_default(0), Some(1));
        assert!(original_weak.upgrade().is_some());
        // Completion of the computed default publishes its independent alias
        // before advancing the slot-retirement schedule.
        frame.environment[1] = frame.environment[0].clone();
        // Completion of the computed default and the following supplied
        // slot are retired together before evaluating the next omission.
        assert_eq!(frame.next_missing_default(2), Some(3));
        assert_eq!(frame.environment[0], Value::Unit);
        assert_eq!(frame.environment[1], Value::Unit);
        assert!(original_weak.upgrade().is_none());
        assert!(provided_weak.upgrade().is_some());
        frame.environment[3] = Value::from("body");
        assert_eq!(frame.next_missing_default(4), None);

        frame.enter_needs();
        frame.stage = Stage::Needs(1);
        frame.retire_after_contract();
        assert!(provided_weak.upgrade().is_none());
    }

    #[test]
    fn needs_retire_owned_handles_at_their_last_successful_clause() {
        let program = crate::compile(
            r#"pure funcra f(unused: string, first: string, repeated: string,
                            body: string, post: string) -> string
                ensures post == result;
                needs text_len(first) + text_len(repeated) > 0;
                needs text_len(repeated) + text_len(post) > 0;
                { return body; }"#,
        )
        .unwrap();
        let function = &program.functions[0];
        let owned: Vec<Arc<str>> = ["unused", "first", "repeated", "body", "body"]
            .into_iter()
            .map(Arc::from)
            .collect();
        let watched: Vec<_> = owned.iter().map(Arc::downgrade).collect();
        let mut environment: Vec<_> = owned.into_iter().map(Value::String).collect();
        environment.resize(function.slots, Value::Unit);
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Default::default(),
            operations: &function.statements,
            retirement: function.retirement.as_deref(),
            previous_operation: None,
            environment,
            supplied: vec![true; 5],
            pc: 0,
            stage: Stage::Defaults(5),
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        };
        let alive = || {
            watched
                .iter()
                .map(|reference| reference.upgrade().is_some())
                .collect::<Vec<_>>()
        };
        frame.enter_needs();
        assert_eq!(alive(), [false, true, true, true, true]);

        // The earlier textual ensure is skipped during the needs phase.
        frame.stage = Stage::Needs(2);
        frame.retire_after_contract();
        assert_eq!(alive(), [false, false, true, true, true]);
        frame.stage = Stage::Needs(3);
        frame.retire_after_contract();
        assert_eq!(alive(), [false, false, false, true, true]);

        let result = frame.environment[3].clone();
        frame.finish(&program, result);
        frame.stage = Stage::Ensures(1);
        frame.retire_after_contract();
        assert_eq!(alive(), [false, false, false, true, false]);
        assert_eq!(frame.take_result(&program).as_str(), Some("body"));
        assert_eq!(alive(), [false; 5]);
    }

    #[test]
    fn ensure_retirement_releases_only_parameters_with_no_later_read() {
        let program = crate::compile(
            r#"pure funcra f(a: string, b: string, c: string) -> string
                needs text_len(a) > 0;
                ensures text_len(a) + text_len(c) > 0;
                ensures text_len(b) > 0;
                ensures result == c;
                { return c; }"#,
        )
        .unwrap();
        let function = &program.functions[0];
        let make = |text: &str| {
            let owned: Arc<str> = Arc::from(text);
            (Arc::downgrade(&owned), Value::String(owned))
        };
        let (a, a_owned) = make("a");
        let (b, b_owned) = make("b");
        let (c, c_owned) = make("c");
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Default::default(),
            operations: &function.statements,
            retirement: function.retirement.as_deref(),
            previous_operation: None,
            environment: vec![a_owned, b_owned, c_owned.clone(), Value::Unit],
            supplied: vec![true; 3],
            pc: 0,
            stage: Stage::Body,
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        };
        frame.finish(&program, c_owned);
        assert!(a.upgrade().is_some() && b.upgrade().is_some());
        frame.stage = Stage::Ensures(2);
        frame.retire_after_contract();
        assert!(a.upgrade().is_none());
        assert!(b.upgrade().is_some() && c.upgrade().is_some());
        frame.stage = Stage::Ensures(3);
        frame.retire_after_contract();
        assert!(b.upgrade().is_none());
        assert!(c.upgrade().is_some());
        frame.stage = Stage::Ensures(4);
        frame.retire_after_contract();
        assert!(c.upgrade().is_some(), "the result retains its alias");
        assert_eq!(
            frame.environment[..3],
            [Value::Unit, Value::Unit, Value::Unit]
        );
        assert_eq!(frame.take_result(&program).as_str(), Some("c"));
        assert!(c.upgrade().is_none());
    }
}

#[cfg(test)]
mod last_use_runtime_tests {
    use super::*;
    use crate::InputLimits;
    use std::{
        io::{self, BufRead, Cursor, Read},
        sync::{Arc, Weak},
    };

    struct Observer {
        reader: Cursor<&'static [u8]>,
        watched: Vec<Weak<str>>,
        seen: Option<Vec<bool>>,
    }

    impl Read for Observer {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            let bytes = self.fill_buf()?;
            let length = output.len().min(bytes.len());
            output[..length].copy_from_slice(&bytes[..length]);
            self.consume(length);
            Ok(length)
        }
    }

    impl BufRead for Observer {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            if self.seen.is_none() {
                self.seen = Some(
                    self.watched
                        .iter()
                        .map(|value| value.upgrade().is_some())
                        .collect(),
                );
            }
            self.reader.fill_buf()
        }
        fn consume(&mut self, amount: usize) {
            self.reader.consume(amount);
        }
    }

    fn without_plan(program: &ResolvedProgram) -> ResolvedProgram {
        let mut program = program.clone();
        program.retirement = None;
        for function in &mut program.functions {
            function.retirement = None;
        }
        program
    }

    #[test]
    fn actual_buffers_are_released_before_a_nested_input_call_on_either_path() {
        let source = r#"
            funcra input() -> string { return read_line(); }
            funcra f(payload: string, archived: string, selected: boolean) -> string
                needs text_len(archived) > 0;
                ensures result == archived;
            {
                if selected { assert(text_len(payload) > 0); }
                return input() + "";
            }
        "#;
        let program = crate::compile(source).unwrap();
        let lexical = without_plan(&program);
        for selected in [true, false] {
            for (candidate, expected) in [(&program, false), (&lexical, true)] {
                let payload: Arc<str> = Arc::from("owned by the frame");
                let archived: Arc<str> = Arc::from("yes");
                let mut reader = Observer {
                    reader: Cursor::new(b"yes\n"),
                    watched: vec![Arc::downgrade(&payload), Arc::downgrade(&archived)],
                    seen: None,
                };
                let (value, events) = prepare_named_call(
                    candidate,
                    1,
                    vec![
                        Some(Value::String(payload)),
                        Some(Value::String(archived)),
                        Some(Value::Boolean(selected)),
                    ],
                    true,
                    ExecutionOptions::default(),
                    &mut InputState::new(Some(&mut reader), InputLimits::default()),
                )
                .unwrap();
                assert_eq!(reader.seen.as_deref(), Some([expected, true].as_slice()));
                assert_eq!(value.as_str(), Some("yes"));
                assert!(events.is_empty());
                assert!(reader.watched.iter().all(|value| value.upgrade().is_none()));
            }
        }
    }

    #[test]
    fn suspended_return_releases_dead_values_before_entering_callee() {
        let program = crate::compile(
            r#"
            funcra child(alias: string) -> string {
                return text_concat(read_line(), alias);
            }
            funcra caller(dead: string, outgoing: string, archived: string) -> string
                ensures result == archived;
            {
                return if text_len(dead) > 0 { ((child(alias: outgoing))) } else { "" };
            }
            "#,
        )
        .unwrap();
        for candidate in [&program, &without_plan(&program)] {
            let dead: Arc<str> = Arc::from("used by return condition");
            let outgoing: Arc<str> = Arc::from("end");
            let archived: Arc<str> = Arc::from("startend");
            let mut reader = Observer {
                reader: Cursor::new(b"start\n"),
                watched: vec![
                    Arc::downgrade(&dead),
                    Arc::downgrade(&outgoing),
                    Arc::downgrade(&archived),
                ],
                seen: None,
            };
            let arguments = vec![
                Some(Value::String(dead)),
                Some(Value::String(outgoing)),
                Some(Value::String(archived)),
            ];
            let options = ExecutionOptions {
                max_call_depth: 2,
                max_calls: 2,
                ..ExecutionOptions::default()
            };
            let (result, events) = prepare_named_call(
                candidate,
                1,
                arguments,
                true,
                options,
                &mut InputState::new(Some(&mut reader), InputLimits::default()),
            )
            .unwrap();
            assert_eq!(reader.seen.as_deref(), Some([false, true, true].as_slice()));
            assert_eq!(result.as_str(), Some("startend"));
            assert!(events.is_empty());
            assert!(reader.watched.iter().all(|value| value.upgrade().is_none()));
        }
    }

    #[test]
    fn terminal_input_owns_fallback_and_preserves_caller_ensures_at_eof() {
        let program = crate::compile(
            r#"
            funcra f(dead: string, fallback: string, archived: string) -> string
                ensures result == archived;
            {
                return if text_len(dead) > 0 { read_line_or(fallback) } else { "" };
            }
            "#,
        )
        .unwrap();
        let dead: Arc<str> = Arc::from("used by input condition");
        let fallback: Arc<str> = Arc::from("fallback");
        let archived: Arc<str> = Arc::from("fallback");
        let mut reader = Observer {
            reader: Cursor::new(b""),
            watched: vec![
                Arc::downgrade(&dead),
                Arc::downgrade(&fallback),
                Arc::downgrade(&archived),
            ],
            seen: None,
        };
        let (result, _) = prepare_named_call(
            &program,
            0,
            vec![
                Some(Value::String(dead)),
                Some(Value::String(fallback)),
                Some(Value::String(archived)),
            ],
            true,
            ExecutionOptions::default(),
            &mut InputState::new(Some(&mut reader), InputLimits::default()),
        )
        .unwrap();
        assert_eq!(reader.seen.as_deref(), Some([false, true, true].as_slice()));
        assert_eq!(result.as_str(), Some("fallback"));
        assert!(reader.watched[0].upgrade().is_none());
        assert!(reader.watched[1].upgrade().is_some());
        assert!(reader.watched[2].upgrade().is_none());
        drop(result);
        assert!(reader.watched[1].upgrade().is_none());
    }

    #[test]
    fn input_with_pending_return_reads_keeps_the_caller_environment() {
        let program =
            crate::compile("funcra f(tail: string) -> string { return read_line() + tail; }")
                .unwrap();
        let tail: Arc<str> = Arc::from("tail");
        let mut reader = Observer {
            reader: Cursor::new(b"head\n"),
            watched: vec![Arc::downgrade(&tail)],
            seen: None,
        };
        let (result, _) = prepare_named_call(
            &program,
            0,
            vec![Some(Value::String(tail))],
            true,
            ExecutionOptions::default(),
            &mut InputState::new(Some(&mut reader), InputLimits::default()),
        )
        .unwrap();
        assert_eq!(reader.seen.as_deref(), Some([true].as_slice()));
        assert_eq!(result.as_str(), Some("headtail"));
        assert!(reader.watched[0].upgrade().is_none());
    }

    #[test]
    fn captured_output_keeps_an_independent_reference_to_a_retired_value() {
        let program = crate::compile(
            "funcra f(payload: string) -> string { print(payload); return read_line(); }",
        )
        .unwrap();
        for capture in [false, true] {
            let payload: Arc<str> = Arc::from("retained in the event");
            let weak = Arc::downgrade(&payload);
            let mut reader = Observer {
                reader: Cursor::new(b"result\n"),
                watched: vec![weak.clone()],
                seen: None,
            };
            let (result, events) = prepare_named_call(
                &program,
                0,
                vec![Some(Value::String(payload))],
                capture,
                ExecutionOptions::default(),
                &mut InputState::new(Some(&mut reader), InputLimits::default()),
            )
            .unwrap();
            assert_eq!(reader.seen.as_deref(), Some([capture].as_slice()));
            assert_eq!(result.as_str(), Some("result"));
            if capture {
                let mut saved = Vec::new();
                events[0].write_to(&mut saved).unwrap();
                assert_eq!(saved, b"retained in the event\n");
                assert!(weak.upgrade().is_some());
            }
            drop(events);
            assert!(weak.upgrade().is_none());
        }
    }

    #[test]
    fn last_use_and_lexical_execution_have_identical_usage_and_diagnostics() {
        let source = r#"
            pure funcra guarded(kind: option<string>, reference: string) -> option<string>
                ensures text_len(reference) > 0;
            {
                bind keep = kind?;
                return new option<string>::Some(keep);
            }
            pure funcra take<T>(value: T) -> T { return value; }
            pure funcra again(count: integer, label: string, fallback: string = label) -> string {
                if count == 0 { return fallback; }
                return again(count - 1, label);
            }
            var runs = 0;
            var pair = ("before", "second");
            repeat 3 as i {
                bind index = i;
                if i == 1 { continue; }
                pair[0] = "passed";
                runs += index;
            }
            bind snapshot = take(pair);
            bind sample = guarded(new option<string>::Some(snapshot[0]), snapshot[1]);
            match on sample {
                case Some(value) {
                    match on value {
                        case "passed" { print(runs, again(2, value)); }
                        case _ { assert(false); }
                    }
                }
                case None { assert(false); }
            }
            match on guarded(new option<string>::None(), "keep") {
                case None { print("none"); }
                case Some(unused) { assert(false); }
            }
        "#;
        let optimized = crate::compile(source).unwrap();
        let lexical = without_plan(&optimized);
        let execute = |program: &ResolvedProgram, max_steps| {
            let options = ExecutionOptions {
                limits: crate::ExecutionLimits {
                    max_steps,
                    ..crate::ExecutionLimits::default()
                },
                ..ExecutionOptions::default()
            };
            let mut usage = ExecutionUsage::default();
            let result = run_plan(
                program,
                None,
                true,
                options,
                &mut InputState::new(None, InputLimits::default()),
                &mut usage,
            )
            .map(|(_, events)| {
                let mut output = Vec::new();
                for event in events {
                    event.write_to(&mut output).unwrap();
                }
                output
            });
            (result, usage)
        };
        let (expected, full) = execute(&lexical, u64::MAX);
        assert_eq!(expected.unwrap(), b"2 passed\nnone\n");
        for limit in 0..=full.steps + 1 {
            assert_eq!(
                execute(&optimized, limit),
                execute(&lexical, limit),
                "work limit {limit}"
            );
        }
    }
}
