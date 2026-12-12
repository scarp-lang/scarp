//! Explicit, bounded program input. No library API accesses process stdin.

use std::io::{self, BufRead, Write};

use crate::{
    ast::OutputTarget,
    diagnostics::{Diagnostic, DiagnosticKind as Kind, Span},
    limits::Budget,
    managed_output::OutputSink,
    numeric::{self, Builtin},
    types::SourceType,
    value::{Value, ValueType, MAX_TEXT_BYTES},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum IoBuiltin {
    ReadLine,
    ReadLineOr,
    Ask,
    AskOr,
    TryReadLine,
    Integer,
    Boolean,
    Float,
    BigInt,
    Decimal,
    FlushStdout,
    FlushStderr,
}

impl IoBuiltin {
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "read_line" => Some(Self::ReadLine),
            "read_line_or" => Some(Self::ReadLineOr),
            "ask" | "input" => Some(Self::Ask),
            "ask_or" => Some(Self::AskOr),
            "try_read_line" => Some(Self::TryReadLine),
            "input_integer" => Some(Self::Integer),
            "input_boolean" => Some(Self::Boolean),
            "input_float" => Some(Self::Float),
            "input_bigint" => Some(Self::BigInt),
            "input_decimal" => Some(Self::Decimal),
            "flush_stdout" => Some(Self::FlushStdout),
            "flush_stderr" => Some(Self::FlushStderr),
            _ => None,
        }
    }

    pub(crate) fn prompts(self) -> bool {
        matches!(
            self,
            Self::Ask
                | Self::AskOr
                | Self::Integer
                | Self::Boolean
                | Self::Float
                | Self::BigInt
                | Self::Decimal
        )
    }

    pub(crate) fn has_fallback(self) -> bool {
        matches!(self, Self::ReadLineOr | Self::AskOr)
    }

    pub(crate) fn arity(self) -> usize {
        usize::from(self.prompts()) + usize::from(self.has_fallback())
    }

    pub(crate) fn result_type(self) -> SourceType {
        match self {
            Self::TryReadLine => {
                SourceType::tuple(vec![ValueType::Boolean.into(), ValueType::String.into()])
                    .expect("valid input tuple type")
            }
            Self::Integer => ValueType::Integer.into(),
            Self::Boolean => ValueType::Boolean.into(),
            Self::Float => ValueType::Float.into(),
            Self::BigInt => ValueType::BigInt.into(),
            Self::Decimal => ValueType::Decimal.into(),
            Self::FlushStdout | Self::FlushStderr => ValueType::Unit.into(),
            _ => ValueType::String.into(),
        }
    }

    pub(crate) fn output_target(self) -> Option<OutputTarget> {
        match self {
            Self::FlushStdout => Some(OutputTarget::Stdout),
            Self::FlushStderr => Some(OutputTarget::Stderr),
            _ => None,
        }
    }

    pub(crate) fn convert(
        self,
        value: Value,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        if self == Self::Boolean {
            budget.charge(1, span)?;
            return match value.as_str().expect("checked input line") {
                "true" => Ok(Value::Boolean(true)),
                "false" => Ok(Value::Boolean(false)),
                _ => Err(Diagnostic::new(
                    Kind::InvalidBooleanInput,
                    span,
                    "input_boolean: expected the literal true or false",
                )
                .with_help("enter lowercase true or false without surrounding whitespace")),
            };
        }
        let (conversion, action) = match self {
            Self::Integer => (Builtin::TextToInteger, "input_integer"),
            Self::Float => (Builtin::TextToFloat, "input_float"),
            Self::BigInt => (Builtin::BigInt, "input_bigint"),
            Self::Decimal => (Builtin::Decimal, "input_decimal"),
            _ => return Ok(value),
        };
        numeric::evaluate_with_budget(conversion, &[value], budget, span).map_err(|mut error| {
            error.message = format!("{action}: {}", error.message);
            error
        })
    }
}

/// Independent input quotas; existing `ExecutionOptions` struct literals remain valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputLimits {
    /// Raw bytes in one line, including any CR/LF terminator. The existing
    /// 1 MiB string ceiling also applies, even if this limit is raised.
    pub max_line_bytes: usize,
    /// Cumulative raw bytes consumed from the supplied buffered reader.
    pub max_total_bytes: usize,
    /// Selected input calls, including a call that encounters EOF.
    pub max_reads: usize,
}

impl Default for InputLimits {
    fn default() -> Self {
        Self {
            max_line_bytes: 64 * 1024,
            max_total_bytes: 1024 * 1024,
            max_reads: 4096,
        }
    }
}

pub(crate) fn unavailable(span: Span) -> Diagnostic {
    Diagnostic::new(
        Kind::InputUnavailable,
        span,
        "read_line requires an explicit input reader; this execution mode has none",
    )
    .with_help("use run_with_input / execute_with_input, redirect stdin to scarp exec, or explicitly enable --interactive for terminal input; check never reads stdin")
}

pub(crate) fn prompt_unavailable(span: Span) -> Diagnostic {
    Diagnostic::new(
        Kind::InputUnavailable,
        span,
        "interactive input prompts require an explicit reader and prompt writer",
    )
    .with_help(
        "enable --interactive on scarp exec/run, or use an explicit interactive Rust host API",
    )
}

fn limit(span: Span, message: &str) -> Diagnostic {
    Diagnostic::new(Kind::InputLimit, span, message).with_help(
        "reduce input or raise the relevant InputLimits / --max-input-* quota; line limits include CR/LF and the string ceiling still applies",
    )
}

pub(crate) struct InputState<'a> {
    reader: Option<&'a mut dyn BufRead>,
    prompt_writer: Option<&'a mut dyn Write>,
    error_writer: Option<&'a mut dyn Write>,
    limits: InputLimits,
    sink: Option<&'a mut dyn OutputSink>,
    sink_error: Option<io::Error>,
    consumed: usize,
    reads: usize,
}

impl<'a> InputState<'a> {
    pub(crate) fn new(reader: Option<&'a mut dyn BufRead>, limits: InputLimits) -> Self {
        Self {
            reader,
            prompt_writer: None,
            error_writer: None,
            limits,
            sink: None,
            sink_error: None,
            consumed: 0,
            reads: 0,
        }
    }

    /// The caller explicitly supplies both capabilities; no ambient stdin or
    /// stdout is acquired through the library.
    pub(crate) fn interactive(
        reader: &'a mut dyn BufRead,
        prompt_writer: &'a mut dyn Write,
        limits: InputLimits,
    ) -> Self {
        Self {
            reader: Some(reader),
            prompt_writer: Some(prompt_writer),
            error_writer: None,
            limits,
            sink: None,
            sink_error: None,
            consumed: 0,
            reads: 0,
        }
    }

    pub(crate) fn with_error_writer(mut self, writer: &'a mut dyn Write) -> Self {
        self.error_writer = Some(writer);
        self
    }

    pub(crate) fn managed(
        reader: Option<&'a mut dyn BufRead>,
        sink: &'a mut dyn OutputSink,
        limits: InputLimits,
    ) -> Self {
        let mut state = Self::new(reader, limits);
        state.sink = Some(sink);
        state
    }

    pub(crate) fn has_sink(&self) -> bool {
        self.sink.is_some()
    }

    pub(crate) fn take_sink_error(&mut self) -> Option<io::Error> {
        self.sink_error.take()
    }

    pub(crate) fn managed_checkpoint(&mut self) -> Result<(), Diagnostic> {
        let sink = self.sink.as_deref_mut().expect("managed execution sink");
        sink.checkpoint().map_err(|error| {
            self.sink_error = Some(error);
            Diagnostic::new(
                Kind::StreamFlush,
                Span::default(),
                "managed execution checkpoint stopped",
            )
        })
    }

    pub(crate) fn emit_managed(
        &mut self,
        target: OutputTarget,
        text: Option<&str>,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let sink = self.sink.as_deref_mut().expect("managed execution sink");
        let result = match text {
            Some(text) => sink.statement(target, text),
            None => sink.flush(target),
        };
        result.map_err(|error| {
            self.sink_error = Some(error);
            Diagnostic::new(Kind::StreamFlush, span, "managed output delivery stopped")
        })
    }

    /// Per-execution read attempts and actual raw reader consumption.
    pub(crate) fn usage(&self) -> (usize, usize) {
        (self.reads, self.consumed)
    }

    pub(crate) fn output_writer(&mut self, target: OutputTarget) -> Option<&mut (dyn Write + 'a)> {
        match target {
            OutputTarget::Stdout => self.prompt_writer.as_deref_mut(),
            OutputTarget::Stderr => self.error_writer.as_deref_mut(),
        }
    }

    fn check_read_limits(
        limits: InputLimits,
        reads: usize,
        consumed: usize,
        span: Span,
    ) -> Result<(), Diagnostic> {
        if reads >= limits.max_reads {
            return Err(limit(span, "input line-read quota exceeded"));
        }
        if consumed >= limits.max_total_bytes || limits.max_line_bytes == 0 {
            return Err(limit(span, "input byte quota exhausted before line read"));
        }
        Ok(())
    }

    /// Visible prompts are intentionally not transactional. Preflight local
    /// quotas before showing the prompt, and charge work for prompt length.
    pub(crate) fn ask(
        &mut self,
        prompt: &str,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        let legacy = self.reader.is_some() && self.prompt_writer.is_some();
        if !legacy
            && (self.reader.is_some()
                || self
                    .sink
                    .as_deref_mut()
                    .and_then(OutputSink::interactive_io)
                    .is_none())
        {
            return Err(prompt_unavailable(span));
        }
        Self::check_read_limits(self.limits, self.reads, self.consumed, span)?;
        budget.charge(prompt.len() as u64, span)?;
        // A selected read must be able to pay for its first buffer probe.
        // Preflight it before the prompt becomes irrevocably visible, without
        // changing the established work charge when the read actually starts.
        budget.preflight_steps(1, span)?;
        let writer: &mut dyn Write = if legacy {
            &mut **self.prompt_writer.as_mut().expect("checked prompt writer")
        } else {
            let sink = self.sink.as_deref_mut().expect("checked managed sink");
            sink.prepare_prompt().map_err(|_| prompt_io(span))?;
            sink.interactive_io()
                .map(|(_, writer)| writer)
                .ok_or_else(|| prompt_unavailable(span))?
        };
        let mut remaining = prompt.as_bytes();
        while !remaining.is_empty() {
            match writer.write(remaining) {
                Ok(written) if (1..=remaining.len()).contains(&written) => {
                    remaining = &remaining[written..];
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                    budget.charge(1, span)?;
                    budget.preflight_steps(1, span)?;
                }
                _ => return Err(prompt_io(span)),
            }
        }
        // An interrupted flush is transient, like an interrupted write. Charge
        // each retry so a hostile writer cannot spin forever, and reserve
        // enough work for the first reader probe before attempting it again.
        loop {
            match writer.flush() {
                Ok(()) => break,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                    budget.charge(1, span)?;
                    budget.preflight_steps(1, span)?;
                }
                Err(_) => return Err(prompt_io(span)),
            }
        }
        self.read_line(budget, span)
    }

    pub(crate) fn read_line(
        &mut self,
        budget: &mut Budget,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        let reader: &mut dyn BufRead = match self.reader.as_mut() {
            Some(reader) => &mut **reader,
            None => self
                .sink
                .as_deref_mut()
                .and_then(OutputSink::interactive_io)
                .map(|(reader, _)| reader)
                .ok_or_else(|| unavailable(span))?,
        };
        Self::check_read_limits(self.limits, self.reads, self.consumed, span)?;
        self.reads += 1;
        let line_limit = self.limits.max_line_bytes.min(MAX_TEXT_BYTES);
        let mut bytes = Vec::new();
        loop {
            // Reader calls (including Interrupted retries and EOF probes) cost
            // work. An adversarial reader cannot cause an unlimited retry loop.
            budget.charge(1, span)?;
            let available = match reader.fill_buf() {
                Ok(bytes) => bytes,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    // Do not include arbitrary, potentially unbounded host error text.
                    return Err(Diagnostic::new(
                        Kind::InputIo,
                        span,
                        "program input reader failed",
                    ));
                }
            };
            if available.is_empty() {
                if bytes.is_empty() {
                    return Err(Diagnostic::new(
                        Kind::InputEof,
                        span,
                        "end of input before a new line",
                    )
                    .with_help(
                        "supply another line; an empty line needs an LF or CRLF terminator",
                    ));
                }
                break;
            }
            let remaining_line = line_limit - bytes.len();
            let remaining_total = self.limits.max_total_bytes - self.consumed;
            let allowance = remaining_line.min(remaining_total).min(4096);
            if allowance == 0 {
                return Err(limit(span, "input line or cumulative byte quota exceeded"));
            }
            let scan = &available[..available.len().min(allowance)];
            // Prepay each inspected byte without charging future lines that
            // happen to be present in the host buffer.
            let mut newline = None;
            for (index, &byte) in scan.iter().enumerate() {
                budget.charge(3, span)?;
                if byte == b'\n' {
                    newline = Some(index);
                    break;
                }
            }
            let count = newline.map_or(scan.len(), |index| index + 1);
            // Charge raw payload before reserving, including terminators. This
            // bounds temporary input storage, not just the final shared string.
            budget.charge_text_allocation(count, span)?;
            let needed = bytes.len() + count;
            if needed > bytes.capacity() {
                // Bounded geometric growth avoids quadratic reallocation with
                // readers that expose only one byte at a time.
                let remaining_total = self.limits.max_total_bytes - self.consumed;
                let maximum = bytes.len().saturating_add(remaining_total).min(line_limit);
                let capacity = needed
                    .max(bytes.capacity().saturating_mul(2))
                    .max(64.min(maximum))
                    .min(maximum);
                budget.charge(bytes.len() as u64, span)?;
                bytes
                    .try_reserve_exact(capacity - bytes.len())
                    .map_err(|_| limit(span, "could not reserve bounded program input storage"))?;
            }
            bytes.extend_from_slice(&scan[..count]);
            reader.consume(count);
            self.consumed += count;
            if newline.is_some() {
                bytes.pop();
                if bytes.last() == Some(&b'\r') {
                    bytes.pop();
                }
                break;
            }
        }
        let text = String::from_utf8(bytes).map_err(|_| {
            Diagnostic::new(
                Kind::InputEncoding,
                span,
                "program input line is not valid UTF-8",
            )
            .with_help("encode program input as UTF-8; invalid bytes are never replaced silently")
        })?;
        Ok(Value::from(text))
    }
}

fn prompt_io(span: Span) -> Diagnostic {
    Diagnostic::new(
        Kind::PromptIo,
        span,
        "interactive prompt could not be written and flushed",
    )
    .with_help("check the host prompt writer; visible prompt bytes cannot be rolled back")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn prompt_is_not_exposed_without_work_for_first_read() {
        let mut reader = Cursor::new(b"Ada\n");
        let mut stdout = Vec::new();
        let mut budget = Budget::new(6);
        let span = Span::default();
        {
            let mut input =
                InputState::interactive(&mut reader, &mut stdout, InputLimits::default());
            let error = input.ask("Name: ", &mut budget, span).unwrap_err();
            assert_eq!(error.kind, Kind::ExecutionLimit);
        }
        assert!(stdout.is_empty());
        assert_eq!(reader.position(), 0);
    }

    #[test]
    fn first_read_probe_is_not_charged_twice() {
        let mut reader = Cursor::new(b"");
        let mut stdout = Vec::new();
        let mut budget = Budget::new(2);
        let span = Span::default();
        {
            let mut input =
                InputState::interactive(&mut reader, &mut stdout, InputLimits::default());
            let error = input.ask(">", &mut budget, span).unwrap_err();
            assert_eq!(error.kind, Kind::InputEof);
        }
        assert_eq!(stdout, b">");
        assert_eq!(reader.position(), 0);
    }

    #[test]
    fn an_interrupted_prompt_writer_cannot_retry_past_the_work_limit() {
        #[derive(Default)]
        struct InterruptedWriter(usize);

        impl Write for InterruptedWriter {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                self.0 += 1;
                Err(io::ErrorKind::Interrupted.into())
            }

            fn flush(&mut self) -> io::Result<()> {
                panic!("the interrupted prompt should never flush");
            }
        }

        let mut reader = Cursor::new(b"Ada\n");
        let mut writer = InterruptedWriter::default();
        let mut input = InputState::interactive(&mut reader, &mut writer, InputLimits::default());
        let error = input
            .ask(">", &mut Budget::new(3), Span::default())
            .unwrap_err();
        assert_eq!(error.kind, Kind::ExecutionLimit);
        assert_eq!(writer.0, 2);
        assert_eq!(reader.position(), 0);
    }

    #[test]
    fn prompt_retry_cannot_spend_the_first_reader_probe() {
        struct InterruptOnce(Vec<u8>, bool);

        impl Write for InterruptOnce {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if !std::mem::replace(&mut self.1, true) {
                    return Err(io::ErrorKind::Interrupted.into());
                }
                self.0.write(bytes)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut writer = InterruptOnce(Vec::new(), false);
        let mut reader = Cursor::new(b"");
        let mut input = InputState::interactive(&mut reader, &mut writer, InputLimits::default());
        let error = input
            .ask(">", &mut Budget::new(2), Span::default())
            .unwrap_err();
        assert_eq!(error.kind, Kind::ExecutionLimit);
        assert!(writer.0.is_empty());

        let mut writer = InterruptOnce(Vec::new(), false);
        let mut input = InputState::interactive(&mut reader, &mut writer, InputLimits::default());
        let error = input
            .ask(">", &mut Budget::new(3), Span::default())
            .unwrap_err();
        assert_eq!(error.kind, Kind::InputEof);
        assert_eq!(writer.0, b">");
    }

    #[test]
    fn interrupted_prompt_flush_is_retried_before_reading_input() {
        struct InterruptFlushOnce {
            bytes: Vec<u8>,
            flush_calls: usize,
        }

        impl Write for InterruptFlushOnce {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.bytes.extend_from_slice(bytes);
                Ok(bytes.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                self.flush_calls += 1;
                if self.flush_calls == 1 {
                    Err(io::ErrorKind::Interrupted.into())
                } else {
                    Ok(())
                }
            }
        }

        let mut reader = Cursor::new(b"Ada\n");
        let mut writer = InterruptFlushOnce {
            bytes: Vec::new(),
            flush_calls: 0,
        };
        {
            let mut input =
                InputState::interactive(&mut reader, &mut writer, InputLimits::default());
            let result = input
                .ask("Name: ", &mut Budget::new(64), Span::default())
                .unwrap();
            assert_eq!(result.as_str(), Some("Ada"));
        }
        assert_eq!(writer.bytes, b"Name: ");
        assert_eq!(writer.flush_calls, 2);
        assert_eq!(reader.position(), 4);
    }

    #[test]
    fn repeated_interrupted_prompt_flushes_exhaust_work_without_reading() {
        struct InterruptFlushForever {
            bytes: Vec<u8>,
            flush_calls: usize,
        }

        impl Write for InterruptFlushForever {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.bytes.extend_from_slice(bytes);
                Ok(bytes.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                self.flush_calls += 1;
                Err(io::ErrorKind::Interrupted.into())
            }
        }

        let mut reader = Cursor::new(b"Ada\n");
        let mut writer = InterruptFlushForever {
            bytes: Vec::new(),
            flush_calls: 0,
        };
        {
            let mut input =
                InputState::interactive(&mut reader, &mut writer, InputLimits::default());
            let error = input
                .ask(">", &mut Budget::new(3), Span::default())
                .unwrap_err();
            assert_eq!(error.kind, Kind::ExecutionLimit);
        }
        assert_eq!(writer.bytes, b">");
        assert_eq!(writer.flush_calls, 2);
        assert_eq!(reader.position(), 0);
    }
}
