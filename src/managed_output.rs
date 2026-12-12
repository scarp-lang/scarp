//! Explicit nontransactional output delivery for host-managed execution.
use std::io::{self, Write};

use crate::ast::OutputTarget;

/// A sink for complete, valid UTF-8 output statements in evaluation order.
/// The sink borrows statement text only for the duration of the call. An error,
/// including cancellation, stops evaluation without replaying accepted text.
pub trait OutputSink {
    fn statement(&mut self, channel: OutputTarget, text: &str) -> io::Result<()>;

    /// A cooperative safe point between interpreter dispatches, including
    /// dispatches that produce no output. Blocking I/O and single evaluator
    /// operations are not interrupted. The default never cancels.
    fn checkpoint(&mut self) -> io::Result<()> {
        Ok(())
    }

    /// An optional dedicated interactive reader and out-of-band prompt writer.
    /// Return the same reader across calls. Prompts are not statements.
    fn interactive_io(&mut self) -> Option<(&mut dyn io::BufRead, &mut dyn Write)> {
        None
    }

    /// Flush already-delivered console data before a prompt, without releasing
    /// an undecided prefix or publishing a staged output file.
    fn prepare_prompt(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn flush(&mut self, _channel: OutputTarget) -> io::Result<()> {
        Ok(())
    }
}

/// Combined byte count and sum of logical lines over the two channels.
/// LF ends a line; a nonempty unfinished line counts once. CR is ordinary data.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OutputCount {
    bytes: u64,
    lines: u64,
    open: [bool; 2],
}

impl OutputCount {
    pub fn bytes(self) -> u64 {
        self.bytes
    }

    pub fn lines(self) -> u64 {
        self.lines
    }

    /// Classify a complete statement without changing the counters on overflow.
    pub fn with_statement(self, target: OutputTarget, text: &str) -> Option<Self> {
        let mut next = self;
        if text.is_empty() {
            return Some(next);
        }
        let channel = match target {
            OutputTarget::Stdout => 0,
            OutputTarget::Stderr => 1,
        };
        next.bytes = self.bytes.checked_add(u64::try_from(text.len()).ok()?)?;
        let unfinished = !text.ends_with('\n');
        let lines = u64::try_from(text.bytes().filter(|&b| b == b'\n').count()).ok()?;
        next.lines = self
            .lines
            .checked_sub(u64::from(self.open[channel]))?
            .checked_add(lines)?
            .checked_add(u64::from(unfinished))?;
        next.open[channel] = unfinished;
        Some(next)
    }
}

/// Return exact output counts on normal completion for straight-line literal
/// statements only. Does not run user code or predict resource-limit success.
/// Any control flow, mutation, unknown formatter, call or input is unavailable.
pub fn estimate_literals(program: &crate::ResolvedProgram) -> Option<OutputCount> {
    use crate::{
        ast::ExpressionKind,
        resolver::{ResolvedArgument, ResolvedStatement},
    };
    let mut count = OutputCount::default();
    for operation in &program.statements {
        let ResolvedStatement::Output {
            arguments,
            target,
            newline,
        } = &operation.kind
        else {
            return None;
        };
        for (index, argument) in arguments.iter().enumerate() {
            if index != 0 {
                count = count.with_statement(*target, " ")?;
            }
            count = match argument {
                ResolvedArgument::String(text) => count.with_statement(*target, text)?,
                ResolvedArgument::Expression(expression) => {
                    match &expression.syntax.nodes()[expression.syntax.root()].kind {
                        ExpressionKind::String(text) => count.with_statement(*target, text)?,
                        ExpressionKind::Integer(number) => {
                            count.with_statement(*target, &number.to_string())?
                        }
                        ExpressionKind::Boolean(value) => {
                            count.with_statement(*target, if *value { "true" } else { "false" })?
                        }
                        _ => return None,
                    }
                }
            };
        }
        if *newline {
            count = count.with_statement(*target, "\n")?;
        }
    }
    Some(count)
}

/// Compute a proof-backed output count, never a decision to execute or limit
/// a program. Fall back to unavailable for any unsupported control flow.
pub fn estimate(program: &crate::ResolvedProgram) -> Option<OutputCount> {
    estimate_literals(program).or_else(|| estimate_positive_counter(program))
}

fn estimate_positive_counter(program: &crate::ResolvedProgram) -> Option<OutputCount> {
    use crate::{
        ast::{BinaryOperator, ExpressionKind},
        resolver::{ResolvedArgument, ResolvedExpression, ResolvedStatement},
    };
    fn integer(expression: &ResolvedExpression) -> Option<i64> {
        let [node] = expression.syntax.nodes() else {
            return None;
        };
        match node.kind {
            ExpressionKind::Integer(number) => Some(number),
            _ => None,
        }
    }
    fn name_matches(expression: &ResolvedExpression, node: usize, slot: usize) -> bool {
        matches!(
            &expression.syntax.nodes()[node].kind,
            ExpressionKind::Name(_)
        ) && expression.slots.get(node) == Some(&Some(slot))
    }
    // Accept no hidden extra instruction, call, branch, retirement or alias.
    // A file-scope scalar lifetime does not need an explicit retirement op.
    let [init, guard, print, step, jump] = program.statements.as_slice() else {
        return None;
    };
    if !program.functions.is_empty() || program.binding_count() != 1 {
        return None;
    }
    let ResolvedStatement::Store {
        slot,
        value: initial,
    } = &init.kind
    else {
        return None;
    };
    if program.binding_types().get(*slot)
        != Some(&crate::types::SourceType::Primitive(
            crate::types::PrimitiveType::Integer,
        ))
    {
        return None;
    }

    let ResolvedStatement::JumpIfFalse {
        condition,
        target: 5,
    } = &guard.kind
    else {
        return None;
    };
    let ResolvedStatement::Output {
        arguments,
        target: OutputTarget::Stdout,
        newline: true,
    } = &print.kind
    else {
        return None;
    };
    let ResolvedStatement::Update {
        slot: updated,
        operator: BinaryOperator::Add,
        value: increment,
        ..
    } = &step.kind
    else {
        return None;
    };
    if updated != slot
        || integer(increment)? != 1
        || !matches!(jump.kind, ResolvedStatement::Jump { target: 1 })
    {
        return None;
    }
    let [ResolvedArgument::Expression(value)] = arguments.as_slice() else {
        return None;
    };
    if value.syntax.nodes().len() != 1
        || !name_matches(value, value.syntax.root(), *slot)
        || condition.syntax.nodes().len() != 3
    {
        return None;
    }
    let ExpressionKind::Binary {
        operator: BinaryOperator::LessEqual,
        left,
        right,
        ..
    } = &condition.syntax.nodes()[condition.syntax.root()].kind
    else {
        return None;
    };
    if !name_matches(condition, *left, *slot) {
        return None;
    }
    let ExpressionKind::Integer(end) = condition.syntax.nodes()[*right].kind else {
        return None;
    };
    let start = integer(initial)?;
    if start <= 0 || end <= 0 {
        return None;
    }
    if start > end {
        return Some(OutputCount::default());
    }
    // The last iteration also updates the counter, before the next guard.
    end.checked_add(1)?;
    let (mut start, end) = (start as u128, end as u128);
    let lines = end - start + 1;
    let mut bytes = 0;
    let mut digits = 1;
    let mut power_of_ten = 10;
    while start <= end {
        if start >= power_of_ten {
            power_of_ten *= 10;
            digits += 1;
            continue;
        }
        let last = end.min(power_of_ten - 1);
        // Decimal scalar formatting contributes digits, then one canonical LF.
        bytes += (last - start + 1) * (digits + 1);
        start = last + 1;
    }
    // The largest accepted i64 range multiplied by its at-most-20 byte
    // lines fits u128, but it need not fit the public u64 byte certificate.
    Some(OutputCount {
        bytes: u64::try_from(bytes).ok()?,
        lines: u64::try_from(lines).ok()?,
        open: [false; 2],
    })
}

/// Atomic no-overwrite TXT publication to a staging directory on the same volume.
/// Failed/cancelled runs never install the destination; successful bytes already
/// displayed on a console are not transactional.
pub struct OutputFile {
    file: std::io::BufWriter<std::fs::File>,
    stage: crate::output_stage::OutputStage,
    remaining: u64,
}

impl OutputFile {
    pub fn create(path: &std::path::Path, max_bytes: u64) -> io::Result<Self> {
        Self::create_with_preflight(path, max_bytes, None)
    }

    /// Require an advisory observation of at least this many bytes available
    /// before starting a staged export. This does not reserve disk space.
    pub fn create_with_preflight(
        path: &std::path::Path,
        max_bytes: u64,
        min_available: Option<u64>,
    ) -> io::Result<Self> {
        match std::fs::symlink_metadata(path) {
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "output already exists",
                ))
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
        let stage = crate::output_stage::OutputStage::create(path, "output")?;
        let file = std::io::BufWriter::new(stage.open_output()?);
        if let Some(required) = min_available {
            stage.require_available(required)?;
        }
        stage.probe_publish_support()?;
        Ok(Self {
            file,
            stage,
            remaining: max_bytes,
        })
    }

    pub fn write_statement(&mut self, text: &str) -> io::Result<()> {
        let bytes = u64::try_from(text.len()).unwrap_or(u64::MAX);
        let remaining = self.remaining.checked_sub(bytes).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "output file byte quota exceeded",
            )
        })?;
        self.file.write_all(text.as_bytes())?;
        self.remaining = remaining;
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }

    pub fn finish(self) -> io::Result<()> {
        self.finish_with_pre_publish_check(|| Ok(()))
    }

    /// A final cooperative check after sync and before the atomic publication.
    /// A cancellation racing with the publication operation may be too late.
    pub fn finish_with_pre_publish_check(
        self,
        check: impl FnOnce() -> io::Result<()>,
    ) -> io::Result<()> {
        let Self { file, stage, .. } = self;
        let file = file.into_inner().map_err(|err| err.into_error())?;
        file.sync_all()?;
        drop(file);
        check()?;
        stage.publish()
    }
}
