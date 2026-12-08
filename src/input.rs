//! Explicit, bounded program input. No library API accesses process stdin.

use std::io::{self, BufRead, Write};

use crate::{
    ast::OutputTarget,
    diagnostics::{Diagnostic, DiagnosticKind as Kind, Span},
    limits::Budget,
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

pub(crate) fn end_of_input(span: Span) -> Diagnostic {
    Diagnostic::new(Kind::InputEof, span, "end of input before a new line")
        .with_help("supply another line; an empty line needs an LF or CRLF terminator")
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
            consumed: 0,
            reads: 0,
        }
    }

    pub(crate) fn with_error_writer(mut self, writer: &'a mut dyn Write) -> Self {
        self.error_writer = Some(writer);
        self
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

    fn check_read_limits(&self, span: Span) -> Result<(), Diagnostic> {
        if self.reads >= self.limits.max_reads {
            return Err(limit(span, "input line-read quota exceeded"));
        }
        if self.consumed >= self.limits.max_total_bytes || self.limits.max_line_bytes == 0 {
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
    ) -> Result<Option<Value>, Diagnostic> {
        if self.reader.is_none() || self.prompt_writer.is_none() {
            return Err(prompt_unavailable(span));
        }
        self.check_read_limits(span)?;
        budget.charge(prompt.len() as u64, span)?;
        // A selected read must be able to pay for its first buffer probe.
        // Preflight it before the prompt becomes irrevocably visible, without
        // changing the established work charge when the read actually starts.
        budget.preflight_steps(1, span)?;
        let writer = self
            .prompt_writer
            .as_deref_mut()
            .expect("checked prompt writer");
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
    ) -> Result<Option<Value>, Diagnostic> {
        if self.reader.is_none() {
            return Err(unavailable(span));
        }
        self.check_read_limits(span)?;
        let reader = self.reader.as_mut().expect("checked input reader");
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
                    // A caller may handle EOF as an ordinary result. Only
                    // required reads construct a diagnostic for it.
                    return Ok(None);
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
            let (newline, count) = metered_line_prefix(scan, budget, span)?;
            // Charge raw payload before reserving, including terminators. This
            // bounds temporary input storage, not just the final shared string.
            budget.charge_text_allocation(count, span)?;
            if let Some(index) = newline.filter(|_| bytes.is_empty()) {
                // The first bounded chunk already contains a complete line.
                // The old scratch growth would charge zero existing bytes.
                // Copy directly into the immutable string; raw consumption
                // still happens on UTF-8 errors, just as for chunked input.
                let payload = &scan[..index];
                let payload = payload.strip_suffix(b"\r").unwrap_or(payload);
                let line = std::str::from_utf8(payload)
                    .map(|text| Some(Value::from(text)))
                    .map_err(|_| invalid_line_encoding(span));
                reader.consume(count);
                self.consumed += count;
                return line;
            }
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
        let text = String::from_utf8(bytes).map_err(|_| invalid_line_encoding(span))?;
        Ok(Some(Value::from(text)))
    }
}

/// Inspect only bytes that the meter can pay for. Combine successful charges
/// without charging past the first LF or losing charges before a failed step.
fn metered_line_prefix(
    scan: &[u8],
    budget: &mut Budget,
    span: Span,
) -> Result<(Option<usize>, usize), Diagnostic> {
    const BYTE_STEPS: u64 = 3;
    let affordable = (budget.remaining_steps() / BYTE_STEPS).min(scan.len() as u64) as usize;
    let newline = first_line_feed(&scan[..affordable]);
    let count = newline.map_or(affordable, |index| index + 1);
    budget.charge(count as u64 * BYTE_STEPS, span)?;
    if newline.is_none() && affordable < scan.len() {
        // Match the failing next charge in the old byte-by-byte path. No part
        // of this scan has been consumed from the host reader yet.
        budget.charge(BYTE_STEPS, span)?;
        unreachable!("remaining work cannot pay for the next input byte");
    }
    Ok((newline, count))
}

/// Test eight lanes at once; use scalar search only in the matching word
/// or its final short tail. The word test detects presence, not position:
/// subtraction can propagate a borrow across lanes next to a match.
fn first_line_feed(bytes: &[u8]) -> Option<usize> {
    const LF: u64 = u64::from_ne_bytes([b'\n'; 8]);
    const LOW: u64 = 0x0101_0101_0101_0101;
    const HIGH: u64 = 0x8080_8080_8080_8080;

    let mut words = bytes.chunks_exact(8);
    for (index, word) in words.by_ref().enumerate() {
        let lanes = u64::from_ne_bytes(word.try_into().expect("eight input bytes")) ^ LF;
        if lanes.wrapping_sub(LOW) & !lanes & HIGH != 0 {
            return word
                .iter()
                .position(|&byte| byte == b'\n')
                .map(|offset| index * 8 + offset);
        }
    }
    words
        .remainder()
        .iter()
        .position(|&byte| byte == b'\n')
        .map(|offset| bytes.len() / 8 * 8 + offset)
}

fn invalid_line_encoding(span: Span) -> Diagnostic {
    Diagnostic::new(
        Kind::InputEncoding,
        span,
        "program input line is not valid UTF-8",
    )
    .with_help("encode program input as UTF-8; invalid bytes are never replaced silently")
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
    fn newline_word_search_matches_scalar_for_unaligned_binary_buffers() {
        let mut random = 0xa244_ea01_u32;
        let mut storage = [0; 72];
        for _ in 0..512 {
            for byte in &mut storage {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                *byte = random.to_le_bytes()[0];
            }
            for start in 0..8 {
                for end in start..=storage.len() {
                    let bytes = &storage[start..end];
                    assert_eq!(
                        first_line_feed(bytes),
                        bytes.iter().position(|&byte| byte == b'\n'),
                        "start {start}, end {end}, bytes {bytes:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn newline_search_preserves_budget_and_reader_tail_across_word_boundaries() {
        for index in 0..=32 {
            let mut stream = vec![b'x'; index];
            stream.extend_from_slice(b"\nnext\r\n");
            let span = Span::default();
            let steps = 1 + 3 * (index + 1) as u64;
            let mut reader = Cursor::new(&stream);
            let mut input = InputState::new(Some(&mut reader), InputLimits::default());
            let error = input
                .read_line(&mut Budget::new(steps - 1), span)
                .unwrap_err();
            assert_eq!(error.kind, Kind::ExecutionLimit, "LF at {index}");
            assert_eq!(input.usage(), (1, 0));
            assert_eq!(reader.position(), 0);

            let mut input = InputState::new(Some(&mut reader), InputLimits::default());
            let mut budget = Budget::new(steps);
            let first = input.read_line(&mut budget, span).unwrap().unwrap();
            assert_eq!(first.as_str().unwrap().as_bytes(), &stream[..index]);
            assert_eq!(input.usage(), (1, index + 1));
            assert_eq!(budget.usage().steps, steps);
            let next = input
                .read_line(&mut Budget::new(100), span)
                .unwrap()
                .unwrap();
            assert_eq!(next.as_str(), Some("next"));
            assert_eq!(input.usage(), (2, stream.len()));
        }
    }

    #[test]
    fn bulk_scan_matches_incremental_charges_and_first_error() {
        fn per_byte(
            bytes: &[u8],
            budget: &mut Budget,
            span: Span,
        ) -> Result<(Option<usize>, usize), Diagnostic> {
            for (index, &byte) in bytes.iter().enumerate() {
                budget.charge(3, span)?;
                if byte == b'\n' {
                    return Ok((Some(index), index + 1));
                }
            }
            Ok((None, bytes.len()))
        }
        let span = Span::default();
        for width in [0usize, 1, 2, 15, 32, 63, 4096] {
            for delimiter in [0, width / 2, width.saturating_sub(1), width] {
                let mut bytes = vec![b'x'; width];
                if let Some(byte) = bytes.get_mut(delimiter) {
                    *byte = b'\n';
                }
                let full = 3 * width as u64;
                for steps in [
                    0,
                    1,
                    2,
                    3,
                    4,
                    full / 2,
                    full.saturating_sub(1),
                    full,
                    full + 1,
                ] {
                    let (mut reference, mut bulk) = (Budget::new(steps), Budget::new(steps));
                    assert_eq!(
                        metered_line_prefix(&bytes, &mut bulk, span),
                        per_byte(&bytes, &mut reference, span),
                        "width {width}, delimiter {delimiter}, steps {steps}"
                    );
                    assert_eq!(bulk.usage().steps, reference.usage().steps);
                }
            }
        }
    }

    #[test]
    fn a_later_chunk_budget_failure_preserves_prior_consumption_and_failing_scan_charges() {
        let mut bytes = vec![b'x'; 5000];
        bytes.push(b'\n');
        let mut reader = Cursor::new(bytes);
        let mut input = InputState::new(Some(&mut reader), InputLimits::default());
        let first_chunk = 1 + 3 * 4096;
        let second_chunk_prefix = 1 + 3 * 2;
        let mut budget = Budget::new(first_chunk + second_chunk_prefix + 1);

        let error = input.read_line(&mut budget, Span::default()).unwrap_err();
        assert_eq!(error.kind, Kind::ExecutionLimit);
        assert_eq!(input.usage(), (1, 4096));
        assert_eq!(budget.usage().steps, first_chunk + second_chunk_prefix);
        assert_eq!(reader.position(), 4096);
    }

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
            assert!(input.ask(">", &mut budget, span).unwrap().is_none());
            assert_eq!(input.usage(), (1, 0));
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
        assert!(input
            .ask(">", &mut Budget::new(3), Span::default())
            .unwrap()
            .is_none());
        assert_eq!(input.usage(), (1, 0));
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
                .unwrap()
                .expect("a terminated input line");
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
