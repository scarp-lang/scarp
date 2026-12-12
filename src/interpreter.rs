//! Execute a resolved program with fresh variable storage for every call.

use std::io::{self, Write};

use crate::{
    ast::OutputTarget,
    diagnostics::Diagnostic,
    input::{InputLimits, InputState},
    limits::{ExecutionLimits, ExecutionOptions, ExecutionUsage},
    resolver::ResolvedProgram,
    value::Value,
    RunError,
};

enum PrintValue<'a> {
    String(&'a str),
    Value(Value),
    Flush,
}

struct OutputEvent<'a> {
    target: OutputTarget,
    value: PrintValue<'a>,
    newline: bool,
}

impl OutputEvent<'_> {
    fn flush(target: OutputTarget) -> Self {
        Self {
            target,
            value: PrintValue::Flush,
            newline: false,
        }
    }

    fn is_flush(&self) -> bool {
        matches!(self.value, PrintValue::Flush)
    }

    fn has_text(&self) -> bool {
        match &self.value {
            PrintValue::Flush => false,
            PrintValue::String(value) => !value.is_empty(),
            PrintValue::Value(value) => value.as_str().map_or(true, |text| !text.is_empty()),
        }
    }

    fn has_effect(&self) -> bool {
        self.is_flush() || self.newline || self.has_text()
    }

    fn write_to(&self, output: &mut dyn Write) -> io::Result<()> {
        if self.is_flush() {
            return output.flush();
        }
        if self.has_text() {
            match &self.value {
                PrintValue::Flush => unreachable!("handled separately"),
                PrintValue::String(value) => output.write_all(value.as_bytes())?,
                PrintValue::Value(value) => write!(output, "{value}")?,
            }
        }
        if self.newline {
            output.write_all(b"\n")?;
        }
        Ok(())
    }
}

mod machine;

fn prepare(
    program: &ResolvedProgram,
    capture: bool,
    options: ExecutionOptions,
) -> Result<Vec<OutputEvent<'_>>, Diagnostic> {
    machine::prepare(
        program,
        capture,
        options,
        &mut InputState::new(None, InputLimits::default()),
    )
}

/// Resolve and evaluate through `compile` first. Arithmetic failures never write
/// program output; completed writes cannot be rolled back on an I/O failure.
pub fn execute(program: &ResolvedProgram, output: &mut impl Write) -> Result<(), RunError> {
    execute_with_limits(program, output, ExecutionLimits::default())
}

pub fn execute_with_limits(
    program: &ResolvedProgram,
    output: &mut impl Write,
    limits: ExecutionLimits,
) -> Result<(), RunError> {
    execute_with_options(program, output, limits.into())
}

/// Execute with explicit work, call, frame-storage, and output-snapshot budgets.
pub fn execute_with_options(
    program: &ResolvedProgram,
    output: &mut impl Write,
    options: ExecutionOptions,
) -> Result<(), RunError> {
    let events = prepare(program, true, options).map_err(RunError::Diagnostic)?;
    if events
        .iter()
        .any(|event| event.target == OutputTarget::Stderr && event.has_effect())
    {
        return Err(RunError::Output(io::Error::new(
            io::ErrorKind::Unsupported,
            "program requires a stderr destination; use execute_with_io or run_with_io",
        )));
    }
    for event in events {
        event.write_to(output).map_err(RunError::Output)?;
    }
    Ok(())
}

/// Execute with two explicit destinations. Source/evaluation errors write neither.
/// Stream switches flush the previous writer; callers own final flushing.
pub fn execute_with_io(
    program: &ResolvedProgram,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<(), RunError> {
    execute_with_io_and_limits(program, stdout, stderr, ExecutionLimits::default())
}

pub fn execute_with_io_and_limits(
    program: &ResolvedProgram,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
    limits: ExecutionLimits,
) -> Result<(), RunError> {
    execute_with_io_and_options(program, stdout, stderr, limits.into())
}

/// Dual-stream execution with all interpreter resource options.
pub fn execute_with_io_and_options(
    program: &ResolvedProgram,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
    options: ExecutionOptions,
) -> Result<(), RunError> {
    let events = prepare(program, true, options).map_err(RunError::Diagnostic)?;
    replay(events, stdout, stderr)
}

/// Execute using an explicit input reader. Output remains buffered; input
/// consumption is not reversible. The host owns reader readiness and deadlines.
pub fn execute_with_input(
    program: &ResolvedProgram,
    input: &mut impl io::BufRead,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<(), RunError> {
    execute_with_input_and_options(
        program,
        input,
        stdout,
        stderr,
        ExecutionOptions::default(),
        InputLimits::default(),
    )
}

/// Input-capable execution with separate input quotas and unchanged runtime options.
pub fn execute_with_input_and_options(
    program: &ResolvedProgram,
    input: &mut impl io::BufRead,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
    options: ExecutionOptions,
    input_limits: InputLimits,
) -> Result<(), RunError> {
    let events = machine::prepare(
        program,
        true,
        options,
        &mut InputState::new(Some(input), input_limits),
    )
    .map_err(RunError::Diagnostic)?;
    replay(events, stdout, stderr)
}

/// Execute a previously checked named-callable target through the ordinary
/// frame machine, returning its owned value and transactionally replaying
/// any program output. This is an internal entry point for Rust embeddings.
pub(crate) fn invoke_named_with_io_and_options(
    program: &ResolvedProgram,
    function: usize,
    arguments: Vec<Option<Value>>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
    options: ExecutionOptions,
) -> Result<Value, RunError> {
    let (value, events) = machine::prepare_named_call(
        program,
        function,
        arguments,
        true,
        options,
        &mut InputState::new(None, InputLimits::default()),
    )
    .map_err(RunError::Diagnostic)?;
    replay(events, stdout, stderr)?;
    Ok(value)
}

/// Reader-enabled variant of the checked Rust host callable entry point.
/// Input consumption is irreversible, but ordinary print events remain atomic.
pub(crate) fn invoke_named_with_input_and_options(
    program: &ResolvedProgram,
    function: usize,
    arguments: Vec<Option<Value>>,
    input: &mut impl io::BufRead,
    writers: (&mut impl Write, &mut impl Write),
    options: ExecutionOptions,
    input_limits: InputLimits,
) -> Result<Value, RunError> {
    let (value, events) = machine::prepare_named_call(
        program,
        function,
        arguments,
        true,
        options,
        &mut InputState::new(Some(input), input_limits),
    )
    .map_err(RunError::Diagnostic)?;
    replay(events, writers.0, writers.1)?;
    Ok(value)
}

/// Checked named host dispatch with exact interpreter usage even on failure.
/// A subsequent host writer failure does not erase the completed evaluation.
pub(crate) fn invoke_named_with_usage_and_options(
    program: &ResolvedProgram,
    function: usize,
    arguments: Vec<Option<Value>>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
    options: ExecutionOptions,
    usage: &mut ExecutionUsage,
) -> Result<Value, RunError> {
    let (value, events) = machine::prepare_named_call_with_usage(
        program,
        function,
        arguments,
        true,
        options,
        &mut InputState::new(None, InputLimits::default()),
        usage,
    )
    .map_err(RunError::Diagnostic)?;
    replay(events, stdout, stderr)?;
    Ok(value)
}

/// Input-enabled host dispatch with measured read attempts and raw bytes.
pub(crate) fn invoke_named_with_input_and_usage_and_options(
    program: &ResolvedProgram,
    function: usize,
    arguments: Vec<Option<Value>>,
    input: &mut impl io::BufRead,
    writers: (&mut impl Write, &mut impl Write),
    options: ExecutionOptions,
    metering: (InputLimits, &mut ExecutionUsage),
) -> Result<Value, RunError> {
    let (value, events) = machine::prepare_named_call_with_usage(
        program,
        function,
        arguments,
        true,
        options,
        &mut InputState::new(Some(input), metering.0),
        metering.1,
    )
    .map_err(RunError::Diagnostic)?;
    replay(events, writers.0, writers.1)?;
    Ok(value)
}

/// Explicit interactive capability. Prompts are written and flushed to stdout
/// during evaluation, while ordinary print/eprint events remain transactional.
/// An explicit flush publishes queued output for its stream immediately.
/// Prompts and explicitly flushed bytes remain visible if evaluation fails later.
pub fn execute_with_interactive_input_and_options(
    program: &ResolvedProgram,
    input: &mut impl io::BufRead,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
    options: ExecutionOptions,
    input_limits: InputLimits,
) -> Result<(), RunError> {
    let events = {
        let mut state =
            InputState::interactive(input, stdout, input_limits).with_error_writer(stderr);
        machine::prepare(program, true, options, &mut state).map_err(RunError::Diagnostic)?
    };
    replay(events, stdout, stderr)
}

/// Execute once with explicit irreversible output. No process streams are
/// acquired here. Plain line input can use a separate reader. With no
/// separate reader, an opted-in sink can supply dedicated interactive I/O;
/// visible prompts never enter managed program output.
pub fn execute_managed<'a>(
    program: &ResolvedProgram,
    reader: Option<&'a mut dyn io::BufRead>,
    sink: &'a mut dyn crate::managed_output::OutputSink,
    options: ExecutionOptions,
    input_limits: InputLimits,
) -> Result<(), RunError> {
    let mut state = InputState::managed(reader, sink, input_limits);
    let result = machine::prepare(program, true, options, &mut state);
    match state.take_sink_error() {
        Some(error) => Err(RunError::Output(error)),
        None => result.map(|_| ()).map_err(RunError::Diagnostic),
    }
}

fn replay(
    events: Vec<OutputEvent<'_>>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<(), RunError> {
    let mut previous = None;
    for event in events.iter().filter(|event| event.has_effect()) {
        if let Some(previous) = previous.filter(|previous| *previous != event.target) {
            match previous {
                OutputTarget::Stdout => stdout.flush(),
                OutputTarget::Stderr => stderr.flush(),
            }
            .map_err(RunError::Output)?;
        }
        let writer: &mut dyn Write = match event.target {
            OutputTarget::Stdout => stdout,
            OutputTarget::Stderr => stderr,
        };
        event.write_to(writer).map_err(RunError::Output)?;
        previous = (!event.is_flush()).then_some(event.target);
    }
    Ok(())
}

/// Evaluate a resolved program without formatting or writing program output.
/// All variables are local to this validation, just as in `execute`.
pub fn validate(program: &ResolvedProgram) -> Result<(), Diagnostic> {
    validate_with_limits(program, ExecutionLimits::default())
}

pub fn validate_with_limits(
    program: &ResolvedProgram,
    limits: ExecutionLimits,
) -> Result<(), Diagnostic> {
    validate_with_options(program, limits.into())
}

/// Execute all selected paths without retaining or replaying output.
pub fn validate_with_options(
    program: &ResolvedProgram,
    options: ExecutionOptions,
) -> Result<(), Diagnostic> {
    prepare(program, false, options).map(|_| ())
}
