//! Resumable expressions and isolated call frames; no host recursion.

mod storage_pool;

use super::{OutputEvent, PrintValue};
use crate::{
    ast::{compare_match_integers, BinaryOperator, MatchLiteral, OutputTarget},
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    evaluator::{self, Evaluation, Workspace},
    input::{InputState, IoBuiltin},
    limits::{Budget, ExecutionOptions, ExecutionUsage},
    resolver::{
        retirement::RetirementPlan, DestructureStep, MatchTarget, PropagationPlan,
        ResolvedArgument, ResolvedCall, ResolvedExpression, ResolvedOperation, ResolvedProgram,
        ResolvedStatement,
    },
    value::{TupleValue, Value},
};
use storage_pool::{FrameStoragePool, MAX_SPARE_BUFFER_ITEMS};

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
    ArraySetIndex {
        slot: usize,
        replacement: &'a ResolvedExpression,
        index_span: Span,
        assignment_span: Span,
    },
    ArraySetValue(usize, usize, Span),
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

// Most structured patterns only pause one or two parents. Keep these
// borrowed cursors local and spill only the excess depth of a deep pattern.
// Neither the inline storage nor the spill owns any source value.
const INLINE_PATTERN_PARENTS: usize = 4;

struct PatternParents<'a> {
    depth: usize,
    inline: [Option<PatternChildren<'a>>; INLINE_PATTERN_PARENTS],
    spill: Vec<PatternChildren<'a>>,
}

impl<'a> PatternParents<'a> {
    fn new() -> Self {
        Self {
            depth: 0,
            inline: std::array::from_fn(|_| None),
            spill: Vec::new(),
        }
    }

    fn push(&mut self, cursor: PatternChildren<'a>) {
        if let Some(slot) = self.inline.get_mut(self.depth) {
            *slot = Some(cursor);
        } else {
            self.spill.push(cursor);
        }
        self.depth += 1;
    }

    fn pop(&mut self) -> Option<PatternChildren<'a>> {
        self.depth = self.depth.checked_sub(1)?;
        if let Some(slot) = self.inline.get_mut(self.depth) {
            slot.take()
        } else {
            self.spill.pop()
        }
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
    let mut parents = PatternParents::new();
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
                parents.push(elements);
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

fn release_parameters_before_ensures(parameters: &mut [Value], reads: &[u64]) {
    let word_bits = u64::BITS as usize;
    debug_assert_eq!(parameters.len().div_ceil(word_bits), reads.len());
    for (values, &live) in parameters.chunks_mut(word_bits).zip(reads) {
        if live == 0 {
            values.fill(Value::Unit);
            continue;
        }
        let active_bits = u64::MAX >> (word_bits - values.len());
        let mut dead = !live & active_bits;
        while dead != 0 {
            let offset = dead.trailing_zeros() as usize;
            values[offset] = Value::Unit;
            dead &= dead - 1;
        }
    }
}

struct PendingOutput<'a> {
    arguments: &'a [ResolvedArgument],
    target: OutputTarget,
    newline: bool,
    span: Span,
    index: usize,
    values: Vec<PrintValue<'a>>,
}

impl<'a> PendingOutput<'a> {
    fn record_argument(&mut self, value: PrintValue<'a>, events: &mut Vec<OutputEvent<'a>>) {
        if self.arguments.len() == 1 {
            // This is already the completed statement: the capture charge
            // succeeded, and there is no later argument that can fail or
            // emit output. Append the exact final event without a scratch Vec.
            debug_assert_eq!(self.index, 1);
            debug_assert!(self.values.is_empty());
            events.push(OutputEvent {
                target: self.target,
                value,
                newline: self.newline,
            });
        } else {
            // Keep multi-argument statements private until every argument has
            // completed; a later evaluation may print or flush independently.
            self.values.push(value);
        }
    }
}

struct Frame<'a> {
    function: Option<usize>,
    call_span: Span,
    /// Up to 15 earlier call sites from terminal self-transfers. The active
    /// call site is stored separately to keep total diagnostics bounded.
    tail_sites: Vec<Span>,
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

fn transfer_arguments(
    environment: &mut [Value],
    supplied: &mut [bool],
    parameters: &[usize],
    arguments: impl Iterator<Item = Value>,
) {
    for (&parameter, value) in parameters.iter().zip(arguments) {
        environment[parameter] = value;
        supplied[parameter] = true;
    }
}

impl<'a> Frame<'a> {
    fn take_storage(&mut self) -> FrameStorage {
        (
            std::mem::take(&mut self.environment),
            std::mem::take(&mut self.supplied),
            std::mem::take(&mut self.workspace),
        )
    }

    fn reset_bindings(&mut self) {
        self.environment.fill(Value::Unit);
        self.supplied.fill(false);
    }

    fn recycle_storage(&mut self, parameters: &[usize], argument_count: usize) -> FrameStorage {
        // A terminal transfer reuses the frame. The outgoing values are still
        // owned by the evaluator, so retiring the old bindings cannot drop a
        // live outgoing alias. Transfer arguments before clearing the workspace.
        self.reset_bindings();
        transfer_arguments(
            &mut self.environment,
            &mut self.supplied,
            parameters,
            self.workspace.take_call_arguments(argument_count),
        );
        self.workspace.clear();
        self.take_storage()
    }

    fn take_spare_storage(&mut self) -> Option<FrameStorage> {
        if self.environment.capacity().max(self.supplied.capacity()) > MAX_SPARE_BUFFER_ITEMS {
            return None;
        }
        self.workspace.retire_for_reuse(MAX_SPARE_BUFFER_ITEMS);
        self.reset_bindings();
        Some(self.take_storage())
    }
    fn start(&mut self, expression: &'a ResolvedExpression, completion: Completion<'a>) {
        self.workspace.start(expression);
        self.expression = Some(expression);
        self.completion = completion;
    }
    fn enter_body(&mut self) {
        self.stage = Stage::Body;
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

    fn retire_before_default(&mut self, next: usize) {
        if let Some(plan) = self.retirement {
            for slot in plan.before_default(next) {
                self.environment[slot] = Value::Unit;
            }
        }
    }

    fn retire_before_need(&mut self, next: usize) {
        if let Some(plan) = self.retirement {
            for slot in plan.before_need(next) {
                self.environment[slot] = Value::Unit;
            }
        }
    }

    fn retire_after_ensure(&mut self) {
        // A nested call may suspend the active condition. Its stage
        // already points at the next contract, but retirement waits for
        // the current condition to complete successfully.
        if let (Stage::Ensures(next), Some(plan)) = (&self.stage, self.retirement) {
            debug_assert!(*next > 0);
            for slot in plan.after_ensure(*next - 1) {
                self.environment[slot] = Value::Unit;
            }
        }
    }

    fn finish(&mut self, program: &ResolvedProgram, value: Value) {
        self.previous_operation = None;
        let Some(id) = self.function else {
            self.result = value;
            self.stage = Stage::Done;
            return;
        };
        let function = &program.functions[id];
        let postcondition_reads = function.postcondition_parameter_reads.as_deref();
        let preserved_parameters = if let Some(reads) = postcondition_reads {
            let count = function.defaults.len();
            // A return expression has no successor edge in the ordinary body
            // plan. Drop its dead parameters now, even with lexical fallback.
            release_parameters_before_ensures(&mut self.environment[..count], reads);
            count
        } else {
            0
        };
        // Contracts can inspect only parameters and the result. Release locals
        // even if an early return bypassed their lexical retirement.
        for slot in &mut self.environment[preserved_parameters..] {
            *slot = Value::Unit;
        }
        if let Some(slot) = function.result_slot {
            self.environment[slot] = value;
        } else {
            self.result = value;
        }
        self.stage = if postcondition_reads.is_some() {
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
            tail_sites: Vec::new(),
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
            tail_sites: Vec::new(),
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
    let mut events: Vec<OutputEvent> = Vec::new();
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
                match frame
                    .workspace
                    .resume(expression, &frame.environment, &mut budget)?
                {
                    Evaluation::Io {
                        builtin,
                        prompt,
                        fallback,
                        span,
                    } => {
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
                                budget.charge(events.len() as u64, span)?;
                                let mut kept = 0;
                                for index in 0..events.len() {
                                    if events[index].target == target {
                                        events[index].write_to(writer).map_err(failure)?;
                                    } else {
                                        events.swap(kept, index);
                                        kept += 1;
                                    }
                                }
                                writer.flush().map_err(failure)?;
                                events.truncate(kept);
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
                        };
                        if builtin == IoBuiltin::TryReadLine {
                            let (present, line) = match read {
                                Ok(line) => (true, line),
                                Err(error) if error.kind == DiagnosticKind::InputEof => {
                                    (false, Value::from(""))
                                }
                                Err(error) => return Err(error),
                            };
                            frame
                                .workspace
                                .accept_input_tuple(present, line, &mut budget, span)?;
                            continue;
                        }
                        let value = match (read, fallback) {
                            (Err(error), Some(fallback))
                                if error.kind == DiagnosticKind::InputEof =>
                            {
                                fallback
                            }
                            (result, _) => result?,
                        };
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
                        // A direct self-call in the returned expression is
                        // terminal only when the suspended frame has no
                        // postconditions left to evaluate. Needs/defaults on
                        // the next invocation still execute normally.
                        let terminal = frame.function == Some(*id)
                            && matches!(frame.completion, Completion::Return)
                            && expression.syntax.root() == node
                            && function.postcondition_parameter_reads.is_none();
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
                        if !terminal
                            && function.slots > options.max_live_slots.saturating_sub(live_slots)
                        {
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
                        if !terminal {
                            live_slots += function.slots;
                        }
                        debug_assert_eq!(parameters.len(), argument_count);
                        let (environment, supplied, workspace) = if terminal {
                            frame.recycle_storage(parameters, argument_count)
                        } else {
                            let (mut environment, mut supplied, workspace) =
                                if let Some((mut environment, mut supplied, workspace)) =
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
                            transfer_arguments(
                                &mut environment,
                                &mut supplied,
                                parameters,
                                frame.workspace.take_call_arguments(argument_count),
                            );
                            (environment, supplied, workspace)
                        };
                        let mut tail_sites = Vec::new();
                        if terminal {
                            // Keep a bounded source trace of the logical
                            // invocations, without retaining their storage.
                            tail_sites = std::mem::take(&mut frame.tail_sites);
                            if tail_sites.len() == 15 {
                                tail_sites.remove(0);
                            }
                            tail_sites.push(frame.call_span);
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
                                let Value::Tuple(owned) = &mut frame.environment[slot] else {
                                    unreachable!("tuple assignment was type checked");
                                };
                                let value = match owned.try_replace_primitive(index, value) {
                                    Ok(()) => continue,
                                    Err(value) => value,
                                };
                                let members = owned.elements();
                                let mut replacement = Vec::new();
                                replacement.try_reserve_exact(members.len()).map_err(|_| {
                                    Diagnostic::new(
                                        DiagnosticKind::TupleAllocation,
                                        span,
                                        "could not reserve tuple replacement storage",
                                    )
                                })?;
                                replacement.extend(members.iter().cloned());
                                let member = replacement.get_mut(index).ok_or_else(|| {
                                    Diagnostic::new(
                                        DiagnosticKind::TupleIndex,
                                        span,
                                        "resolved tuple assignment index is out of bounds",
                                    )
                                })?;
                                *member = value;
                                let updated = TupleValue::new(replacement).ok_or_else(|| {
                                    Diagnostic::new(
                                        DiagnosticKind::TupleLimit,
                                        span,
                                        "tuple replacement violates its structural type limits",
                                    )
                                })?;
                                frame.environment[slot] = Value::Tuple(updated);
                            }
                            Completion::ArraySetIndex {
                                slot,
                                replacement,
                                index_span,
                                assignment_span,
                            } => {
                                let original = frame.environment[slot]
                                    .as_array()
                                    .expect("array assignment was type checked");
                                let position = value.require_integer(index_span)?;
                                let index = usize::try_from(position)
                                    .ok()
                                    .filter(|&index| index < original.len())
                                    .ok_or_else(|| {
                                        Diagnostic::new(
                                            DiagnosticKind::ArrayIndex,
                                            index_span,
                                            format!(
                                                "index {position} is outside fixed array length {}",
                                                original.len()
                                            ),
                                        )
                                    })?;
                                // A bad index must not evaluate a potentially effectful RHS.
                                frame.start(
                                    replacement,
                                    Completion::ArraySetValue(slot, index, assignment_span),
                                );
                            }
                            Completion::ArraySetValue(slot, index, span) => {
                                let updated = crate::evaluator::replace_array_item(
                                    &mut frame.environment[slot],
                                    index,
                                    value,
                                    &mut budget,
                                    span,
                                )?;
                                frame.environment[slot] = updated;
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
                                let mut target = otherwise;
                                for (case, instruction) in cases {
                                    // The number of cases is statically bounded and
                                    // text comparisons pay for the full candidate bytes
                                    // before performing the comparison.
                                    let cost = match case {
                                        MatchLiteral::Integer(_)
                                        | MatchLiteral::WideInteger { .. }
                                        | MatchLiteral::Decimal(_) => 1,
                                        MatchLiteral::IntegerRange(_)
                                        | MatchLiteral::DecimalRange(_) => 2,
                                        MatchLiteral::Text(text) => 1_u64.saturating_add(
                                            (text.len() as u64).saturating_add(63) / 64,
                                        ),
                                    };
                                    budget.charge(cost, span)?;
                                    let matched = match (case, &value) {
                                        (MatchLiteral::IntegerRange(range), value) => {
                                            let point = if let Value::Integer(integer) = value {
                                                (
                                                    integer.is_negative(),
                                                    u128::from(integer.unsigned_abs()),
                                                )
                                            } else {
                                                crate::value::fixed_integer::match_integer_parts(
                                                    value,
                                                )
                                                .expect("range subject is a checked fixed integer")
                                            };
                                            !compare_match_integers(point, range.lower.parts())
                                                .is_lt()
                                                && !compare_match_integers(
                                                    point,
                                                    range.upper.parts(),
                                                )
                                                .is_gt()
                                        }
                                        (MatchLiteral::Integer(want), Value::Integer(actual)) => {
                                            want == actual
                                        }
                                        (
                                            case,
                                            value @ (Value::FixedInteger(_)
                                            | Value::WideFixedInteger(_)),
                                        ) => {
                                            let (negative, magnitude) = case
                                                .integer_parts()
                                                .expect("fixed integer literal was checked");
                                            crate::value::fixed_integer::matches_literal(
                                                value, negative, magnitude,
                                            )
                                        }
                                        (MatchLiteral::Decimal(want), Value::Decimal(actual)) => {
                                            want == actual
                                        }
                                        (
                                            MatchLiteral::DecimalRange(range),
                                            Value::Decimal(actual),
                                        ) => *actual >= range.lower.0 && *actual <= range.upper.0,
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
                                if post {
                                    frame.retire_after_ensure();
                                } else if let Stage::Needs(next) = frame.stage {
                                    // Only a successful, fully evaluated clause
                                    // can release its last-read parameters.
                                    frame.retire_before_need(next);
                                }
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
                                    output.record_argument(value, &mut events);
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
                                output.record_argument(value, &mut events);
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
                                newline: true,
                            });
                        }
                    }
                    let length = output.values.len();
                    for (index, value) in output.values.into_iter().enumerate() {
                        if index > 0 {
                            events.push(OutputEvent {
                                target: output.target,
                                value: PrintValue::String(" "),
                                newline: false,
                            });
                        }
                        events.push(OutputEvent {
                            target: output.target,
                            value,
                            newline: output.newline && index + 1 == length,
                        });
                    }
                }
                continue;
            }
            match frame.stage {
                Stage::Defaults(index) => {
                    // Expression completion above publishes the prior default
                    // before reaching this stage, including nested calls.
                    frame.retire_before_default(index);
                    let function = &program.functions[frame.function.unwrap()];
                    if index == function.defaults.len() {
                        // Defaults can read earlier parameters even when no
                        // needs clause or body operation will ever read them.
                        frame.retire_before_need(0);
                        frame.stage = Stage::Needs(0);
                        continue;
                    }
                    frame.stage = Stage::Defaults(index + 1);
                    if !frame.supplied[index] {
                        let default = function.defaults[index]
                            .as_ref()
                            .expect("checked missing arguments");
                        budget.charge(1, default.syntax.nodes()[default.syntax.root()].span)?;
                        frame.start(default, Completion::Store(index));
                    }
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
                        frame.enter_body();
                    }
                }
                Stage::Body => {
                    // This is reached only after a suspended expression or
                    // pending output finished. A branch has set its actual PC.
                    frame.retire_previous_operation();
                    let Some(operation) = frame.operations.get(frame.pc) else {
                        frame.finish(program, Value::Unit);
                        continue;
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
                        }
                        ResolvedStatement::Jump { target } => frame.pc = *target,
                        ResolvedStatement::LoopControl { target, retire } => {
                            frame.retire(retire);
                            frame.pc = *target;
                        }
                        ResolvedStatement::Retire { slots } => {
                            frame.retire(slots);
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
                        ResolvedStatement::ArraySet {
                            slot,
                            index,
                            value,
                            index_span,
                        } => {
                            frame.start(
                                index,
                                Completion::ArraySetIndex {
                                    slot: *slot,
                                    replacement: value,
                                    index_span: *index_span,
                                    assignment_span: operation.span,
                                },
                            );
                        }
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
                                values: Vec::new(),
                            });
                        }
                    }
                }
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
        let mut remaining = 16;
        for frame in frames.iter().rev().filter(|f| f.function.is_some()) {
            let name = &program.function_metadata(frame.function.unwrap()).name;
            for span in
                std::iter::once(frame.call_span).chain(frame.tail_sites.iter().rev().copied())
            {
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
    Ok((final_result, events))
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
mod pattern_parent_tests {
    use super::*;

    #[test]
    fn bounded_parent_stack_switches_storage_and_unwinds_in_order() {
        let values: Vec<_> = (0..12).map(Value::Integer).collect();
        let mut stack = PatternParents::new();
        assert!(stack.pop().is_none());
        for (index, value) in values.iter().enumerate() {
            stack.push(PatternChildren::Sequence(
                std::slice::from_ref(value).iter(),
            ));
            if index < INLINE_PATTERN_PARENTS {
                assert_eq!(stack.spill.capacity(), 0);
            }
        }
        assert_eq!(stack.spill.len(), values.len() - INLINE_PATTERN_PARENTS);
        for value in values.iter().rev() {
            let mut cursor = stack.pop().unwrap();
            assert_eq!(cursor.next(), Some(value));
            assert!(cursor.next().is_none());
        }
        assert!(stack.pop().is_none());
        assert!(stack.inline.iter().all(Option::is_none));
        assert!(stack.spill.is_empty());
        // A popped inline slot remains reusable even after spilling.
        stack.push(PatternChildren::Sequence(values.iter()));
        assert_eq!(stack.pop().unwrap().next(), Some(&values[0]));
    }
}

#[cfg(test)]
mod retirement_runtime_tests {
    use super::{Completion, Frame, Stage, Workspace};
    use crate::{diagnostics::Span, value::Value};
    use std::sync::Arc;

    #[test]
    fn pooled_storage_drops_nested_payloads_and_preserves_only_buffers() {
        use crate::value::TupleValue;
        let owned: Arc<str> = Arc::from("only owned by a nested parameter");
        let weak = Arc::downgrade(&owned);
        let tuple = TupleValue::new(vec![Value::String(owned)]).unwrap();
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Vec::new(),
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
            tail_sites: Vec::new(),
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
        let (environment, supplied, _) = frame.recycle_storage(&[], 0);
        assert_eq!(environment.as_ptr(), slots_pointer);
        assert_eq!(supplied.as_ptr(), supplied_pointer);
        assert!(environment.iter().all(|value| *value == Value::Unit));
        assert!(supplied.iter().all(|&supplied| !supplied));
        assert_eq!(result.as_str(), Some("parameter"));
    }

    #[test]
    fn return_only_parameter_is_released_before_the_first_postcondition() {
        let program = crate::compile(
            r#"pure funcra check(s: string) -> boolean { return text_len(s) == 1; }
               pure funcra evaluate(dead: string, needed: string) -> integer
                   ensures check(needed);
                   { return text_len(dead); }"#,
        )
        .unwrap();
        let function = &program.functions[1];
        for retirement in [None, function.retirement.as_deref()] {
            let unused: Arc<str> = Arc::from("released after return evaluation");
            let required: Arc<str> = Arc::from("a");
            let unused_ref = Arc::downgrade(&unused);
            let required_ref = Arc::downgrade(&required);
            let length = unused.len() as i64;
            let mut frame = Frame {
                function: Some(1),
                call_span: Span::default(),
                tail_sites: Vec::new(),
                operations: &function.statements,
                retirement,
                previous_operation: None,
                environment: vec![Value::String(unused), Value::String(required), Value::Unit],
                supplied: vec![true; 2],
                pc: 0,
                stage: Stage::Body,
                expression: None,
                completion: Completion::Discard,
                workspace: Workspace::default(),
                output: None,
                result: Value::Unit,
            };
            frame.finish(&program, Value::Integer(length));
            assert!(matches!(frame.stage, Stage::Ensures(0)));
            assert!(
                unused_ref.upgrade().is_none(),
                "return-only parameter still owned at ensure entry"
            );
            assert!(
                required_ref.upgrade().is_some(),
                "contract input must stay available"
            );
            assert_eq!(frame.take_result(&program), Value::Integer(length));
        }
    }

    #[test]
    fn return_retirement_tracks_parameter_words_without_treating_result_as_a_parameter() {
        let parameters = (0..130)
            .map(|i| format!("v{i}: string"))
            .collect::<Vec<_>>()
            .join(", ");
        let source = format!(
            r#"pure funcra pair({parameters}) -> string
                needs text_len(v20) == 1;
                ensures text_len(v0) + text_len(v63) == 2;
                ensures text_len(v64) + text_len(v129) == 2 and text_len(result) == 1;
                {{ return v128; }}"#
        );
        let program = crate::compile(&source).unwrap();
        let function = &program.functions[0];
        let live = function.postcondition_parameter_reads.as_deref().unwrap();
        assert_eq!(live, [1 | (1_u64 << 63), 1, 2]);
        let mut weak_values = Vec::new();
        let mut environment: Vec<_> = (0..130)
            .map(|_| {
                let text: Arc<str> = Arc::from("x");
                weak_values.push(Arc::downgrade(&text));
                Value::String(text)
            })
            .collect();
        let returned = environment[128].clone();
        environment.push(Value::from("old result"));
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Vec::new(),
            operations: &function.statements,
            retirement: None,
            previous_operation: None,
            environment,
            supplied: vec![true; 130],
            pc: 0,
            stage: Stage::Body,
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        };
        frame.finish(&program, returned);
        for (slot, value) in frame.environment[..130].iter().enumerate() {
            let required = [0, 63, 64, 129].contains(&slot);
            assert_eq!(value.as_str().is_some(), required, "frame slot {slot}");
            assert_eq!(
                weak_values[slot].strong_count(),
                usize::from(required || slot == 128),
                "heap ownership at {slot}",
            );
        }
        assert_eq!(frame.take_result(&program).as_str(), Some("x"));
        assert!(weak_values[128].upgrade().is_none());
        let calls = std::iter::repeat("\"x\"")
            .take(130)
            .collect::<Vec<_>>()
            .join(", ");
        let mut out = Vec::new();
        crate::run(&format!("{source} print(pair({calls}));"), &mut out).unwrap();
        assert_eq!(out, b"x\n");
    }

    #[test]
    fn parameterless_postcondition_is_not_an_uncontracted_terminal_call() {
        let source = "pure funcra fail() -> integer ensures false; { return 17; }
                      print(99); print(fail());";
        let program = crate::compile(source).unwrap();
        let function = &program.functions[0];
        assert_eq!(
            function.postcondition_parameter_reads.as_deref(),
            Some(&[][..])
        );
        let mut out = Vec::new();
        let crate::RunError::Diagnostic(failed) = crate::run(source, &mut out).unwrap_err() else {
            panic!("expected an atomic runtime diagnostic");
        };
        assert_eq!(
            failed.kind,
            crate::diagnostics::DiagnosticKind::ContractViolation
        );
        assert!(out.is_empty());

        let recursive = "pure funcra recur() -> integer ensures true; { return recur(); }
                         print(recur());";
        let options = crate::ExecutionOptions {
            max_call_depth: 2,
            max_calls: 100,
            ..crate::ExecutionOptions::default()
        };
        let crate::RunError::Diagnostic(failed) =
            crate::run_with_options(recursive, &mut out, options).unwrap_err()
        else {
            panic!("postconditions cannot allow terminal frame reuse");
        };
        assert_eq!(failed.kind, crate::diagnostics::DiagnosticKind::CallLimit);
        assert!(failed.message.contains("function call depth"));
        assert!(out.is_empty());
    }

    #[test]
    fn no_postconditions_release_parameters_before_reuse() {
        let program = crate::compile("funcra f(s: string) -> string { return s; }").unwrap();
        let function = &program.functions[0];
        let returned: Arc<str> = Arc::from("returned through an immutable alias");
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Vec::new(),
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
    fn precondition_retirement_releases_only_dead_frame_owned_handles() {
        let program = crate::compile(
            r#"pure funcra f(unused: string, first: string, shared: string,
                    body: string, post: string, alias: string = unused) -> string
                needs text_len(first) > 0;
                ensures result == post;
                needs text_len(shared) + text_len(alias) > 0;
                needs text_len(shared) > 0;
                { return body; }"#,
        )
        .unwrap();
        let function = &program.functions[0];
        let owned: Vec<Arc<str>> = ["alias", "first", "shared", "body", "post"]
            .into_iter()
            .map(Arc::from)
            .collect();
        let watched: Vec<_> = owned.iter().map(Arc::downgrade).collect();
        let alias = Arc::clone(&owned[0]);
        let mut environment: Vec<_> = owned.into_iter().map(Value::String).collect();
        environment.extend([Value::String(alias), Value::Unit]);
        let mut frame = Frame {
            function: Some(0),
            call_span: Span::default(),
            tail_sites: Vec::new(),
            operations: &function.statements,
            retirement: function.retirement.as_deref(),
            previous_operation: None,
            environment,
            supplied: vec![true; 6],
            pc: 0,
            stage: Stage::Needs(0),
            expression: None,
            completion: Completion::Discard,
            workspace: Workspace::default(),
            output: None,
            result: Value::Unit,
        };

        frame.retire_before_need(0);
        assert_eq!(frame.environment[0], Value::Unit);
        assert!(watched[0].upgrade().is_some(), "default owns its alias");
        frame.retire_before_need(1);
        assert!(watched[1].upgrade().is_none());
        assert!(watched[2].upgrade().is_some());
        frame.retire_before_need(2); // Skipped ensure, not a needs completion.
        assert!(watched[0].upgrade().is_some());
        frame.retire_before_need(3);
        assert!(watched[0].upgrade().is_none());
        assert!(watched[2].upgrade().is_some(), "a later needs reads shared");
        frame.retire_before_need(4);
        assert!(watched[2].upgrade().is_none());
        assert!(watched[3..].iter().all(|value| value.upgrade().is_some()));
        frame.enter_body();
        assert!(watched[3..].iter().all(|value| value.upgrade().is_some()));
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
            tail_sites: Vec::new(),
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
        frame.retire_after_ensure();
        assert!(a.upgrade().is_none());
        assert!(b.upgrade().is_some() && c.upgrade().is_some());
        frame.stage = Stage::Ensures(3);
        frame.retire_after_ensure();
        assert!(b.upgrade().is_none());
        assert!(c.upgrade().is_some());
        frame.stage = Stage::Ensures(4);
        frame.retire_after_ensure();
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
                return input();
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
