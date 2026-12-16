//! Terminal-only output decisions, separate from the program input stream.
use std::{
    ffi::OsStr,
    io::{self, BufRead, IsTerminal, Read, Write},
    path::Path,
};

use scarp::{
    ast::OutputTarget,
    managed_output::{OutputCount, OutputFile, OutputSink},
};

const PREFLIGHT_MEMORY_LIMIT: u64 = 1024 * 1024;
const FILE_LIMIT_DEFAULT: u64 = 512 * 1024 * 1024;
const PROGRESS_INTERVAL: u64 = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Limited,
    Full,
    Save,
    Cancel,
    Ask,
}

impl Mode {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        match text {
            "limited" => Some(Self::Limited),
            "full" => Some(Self::Full),
            "save" => Some(Self::Save),
            "cancel" => Some(Self::Cancel),
            "ask" => Some(Self::Ask),
            _ => None,
        }
    }
}

#[derive(Default)]
pub(crate) struct Choices<'a> {
    pub(crate) mode: Option<Mode>,
    pub(crate) bytes: Option<u64>,
    pub(crate) lines: Option<u64>,
    pub(crate) file: Option<&'a OsStr>,
    pub(crate) file_bytes: Option<u64>,
    pub(crate) min_free_bytes: Option<u64>,
    pub(crate) cancel_file: Option<&'a OsStr>,
}

impl Choices<'_> {
    pub(crate) fn validate(&self, json: bool) -> Result<(), &'static str> {
        let mode = match self.mode {
            Some(mode) => mode,
            None if self.bytes.is_some()
                || self.lines.is_some()
                || self.file.is_some()
                || self.file_bytes.is_some()
                || self.min_free_bytes.is_some()
                || self.cancel_file.is_some() =>
            {
                return Err("output options require an explicit --output-mode")
            }
            None => return Ok(()),
        };
        if (mode == Mode::Save) != self.file.is_some() {
            return Err("--output-file PATH is required for, and only for, --output-mode save");
        }
        if self.file_bytes.is_some() && !matches!(mode, Mode::Save | Mode::Ask) {
            return Err("--max-output-file-bytes requires --output-mode save or ask");
        }
        if self.min_free_bytes.is_some() && !matches!(mode, Mode::Save | Mode::Ask) {
            return Err("--output-min-free-bytes requires --output-mode save or ask");
        }
        if mode == Mode::Ask && (json || self.byte_limit() > PREFLIGHT_MEMORY_LIMIT) {
            return Err("ask requires text diagnostics and an output prefix budget of at most 1048576 bytes");
        }
        Ok(())
    }

    fn byte_limit(&self) -> u64 {
        self.bytes.unwrap_or(64 * 1024)
    }
}

pub(crate) struct Session<'a> {
    out: &'a mut dyn Write,
    err: &'a mut dyn Write,
    interactive_terminal: Option<io::StdinLock<'a>>,
    mode: Mode,
    prefix: Vec<(OutputTarget, String)>,
    file: Option<OutputFile>,
    total: OutputCount,
    displayed: OutputCount,
    byte_limit: u64,
    line_limit: u64,
    file_limit: u64,
    min_free_bytes: Option<u64>,
    cancel_file: Option<std::path::PathBuf>,
    omitted: bool,
    pub(crate) cancelled: bool,
    saved_bytes: u64,
    next_progress: u64,
    json: bool,
    previous: Option<OutputTarget>,
}

impl<'a> Session<'a> {
    pub(crate) fn new(
        choices: &Choices<'_>,
        stdout: &'a mut dyn Write,
        stderr: &'a mut dyn Write,
        json: bool,
        interactive_terminal: Option<io::StdinLock<'a>>,
    ) -> io::Result<Self> {
        let mode = choices.mode.expect("checked output mode");
        let file_limit = choices.file_bytes.unwrap_or(FILE_LIMIT_DEFAULT);
        let cancel_file = choices
            .cancel_file
            .map(Path::new)
            .map(|path| {
                let name = path.file_name().ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "expected a cancellation filename",
                    )
                })?;
                let parent = path
                    .parent()
                    .filter(|parent| !parent.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
                let parent = std::fs::canonicalize(parent)?;
                if !std::fs::metadata(&parent)?.is_dir() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "cancellation file parent must be a directory",
                    ));
                }
                Ok(parent.join(name))
            })
            .transpose()?;
        let file = if let Some(path) = choices.file {
            Some(OutputFile::create_with_preflight(
                Path::new(path),
                file_limit,
                choices.min_free_bytes,
            )?)
        } else {
            None
        };
        if mode == Mode::Ask && (!io::stdin().is_terminal() || !io::stderr().is_terminal()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ask requires a terminal; choose an explicit noninteractive output mode",
            ));
        }
        Ok(Self {
            out: stdout,
            err: stderr,
            interactive_terminal,
            mode,
            prefix: Vec::new(),
            file,
            total: OutputCount::default(),
            displayed: OutputCount::default(),
            byte_limit: choices.byte_limit(),
            line_limit: choices.lines.unwrap_or(1000),
            file_limit,
            min_free_bytes: choices.min_free_bytes,
            cancel_file,
            omitted: false,
            cancelled: false,
            saved_bytes: 0,
            next_progress: PROGRESS_INTERVAL,
            json,
            previous: None,
        })
    }

    pub(crate) fn finish(&mut self) -> io::Result<()> {
        self.checkpoint()?;
        self.drain_prefix()?;
        if let Some(file) = self.file.take() {
            file.finish_with_pre_publish_check(|| self.checkpoint())?;
        }
        if self.omitted {
            let notice = format!(
                "program output limited: displayed {} of {} bytes and {} of {} lines; output is incomplete",
                self.displayed.bytes(), self.total.bytes(), self.displayed.lines(), self.total.lines()
            );
            if self.json {
                scarp::diagnostics::write_json_message(&notice, None, &mut self.err)?;
            } else {
                writeln!(self.err, "{notice}")?;
            }
        }
        self.out.flush()?;
        self.err.flush()
    }

    pub(crate) fn failure_notice(&mut self) -> io::Result<()> {
        if self.mode == Mode::Save {
            // Close and drop the staged output before the other diagnostics run.
            drop(self.file.take());
        }
        if self.displayed.bytes() != 0
            && matches!(self.mode, Mode::Full | Mode::Limited | Mode::Cancel)
        {
            let text = "program stopped; previously displayed output is an incomplete prefix";
            self.out.flush()?;
            if self.json {
                scarp::diagnostics::write_json_message(text, None, &mut self.err)?;
            } else {
                writeln!(self.err, "{text}")?;
            }
        }
        Ok(())
    }

    fn drain_prefix(&mut self) -> io::Result<()> {
        for (channel, text) in std::mem::take(&mut self.prefix) {
            if self.mode == Mode::Save {
                self.save(&text)?;
            } else {
                self.display(channel, &text)?;
            }
        }
        Ok(())
    }

    fn control_line(&mut self) -> io::Result<String> {
        match self.interactive_terminal.as_mut() {
            Some(terminal) => bounded_control_line(terminal),
            None => bounded_control_line(&mut io::stdin().lock()),
        }
    }

    fn choose(&mut self) -> io::Result<()> {
        writeln!(self.err, "Scarp output exceeds the display limit. Choose:")?;
        writeln!(
            self.err,
            "1 Save complete TXT   2 Display limited   3 Continue printing   4 Cancel"
        )?;
        self.err.flush()?;
        match self.control_line()?.trim() {
            "1" => {
                writeln!(
                    self.err,
                    "Enter a new TXT file path (parent must exist; {}-byte file cap).",
                    self.file_limit
                )?;
                match self.min_free_bytes {
                    Some(bytes) => writeln!(
                        self.err,
                        "Require {bytes} available bytes before saving (not a reservation)."
                    )?,
                    None => writeln!(self.err, "No free-space preflight requested.")?,
                }
                self.err.flush()?;
                let path = self.control_line()?;
                if path.is_empty() {
                    return self.cancel();
                }
                self.file = Some(OutputFile::create_with_preflight(
                    Path::new(&path),
                    self.file_limit,
                    self.min_free_bytes,
                )?);
                self.mode = Mode::Save;
            }
            "2" => self.mode = Mode::Limited,
            "3" => self.mode = Mode::Full,
            _ => return self.cancel(),
        }
        self.drain_prefix()
    }

    fn cancel(&mut self) -> io::Result<()> {
        self.cancelled = true;
        Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "managed output cancelled",
        ))
    }

    fn display(&mut self, target: OutputTarget, text: &str) -> io::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if let Some(previous) = self.previous.filter(|previous| *previous != target) {
            self.flush(previous)?;
        }
        self.previous = Some(target);
        match target {
            OutputTarget::Stdout => self.out.write_all(text.as_bytes())?,
            OutputTarget::Stderr => self.err.write_all(text.as_bytes())?,
        }
        self.displayed = self
            .displayed
            .with_statement(target, text)
            .ok_or_else(counter_overflow)?;
        Ok(())
    }

    fn save(&mut self, text: &str) -> io::Result<()> {
        self.file
            .as_mut()
            .expect("save mode output file")
            .write_statement(text)?;
        self.saved_bytes += text.len() as u64;
        if !self.json && self.saved_bytes >= self.next_progress {
            writeln!(
                self.err,
                "Scarp output: {} bytes staged (not yet published)",
                self.saved_bytes
            )?;
            self.err.flush()?;
            self.next_progress = self.saved_bytes.saturating_add(PROGRESS_INTERVAL);
        }
        Ok(())
    }
}

impl OutputSink for Session<'_> {
    fn interactive_io(&mut self) -> Option<(&mut dyn BufRead, &mut dyn Write)> {
        Some((self.interactive_terminal.as_mut()?, &mut *self.err))
    }

    fn prepare_prompt(&mut self) -> io::Result<()> {
        self.out.flush()
    }

    fn checkpoint(&mut self) -> io::Result<()> {
        let Some(path) = self.cancel_file.as_deref() else {
            return Ok(());
        };
        match std::fs::symlink_metadata(path) {
            Ok(metadata) if metadata.is_file() => self.cancel(),
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cancellation signal must be a regular file",
            )),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn statement(&mut self, channel: OutputTarget, text: &str) -> io::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        self.total = self
            .total
            .with_statement(channel, text)
            .ok_or_else(counter_overflow)?;
        let excess = self.total.bytes() > self.byte_limit || self.total.lines() > self.line_limit;
        if self.mode == Mode::Ask && excess {
            self.choose()?;
        }
        match self.mode {
            Mode::Full => self.display(channel, text),
            Mode::Save => self.save(text),
            Mode::Limited if self.omitted || excess => {
                self.omitted = true;
                Ok(())
            }
            Mode::Limited => self.display(channel, text),
            Mode::Cancel if excess => self.cancel(),
            Mode::Cancel => self.display(channel, text),
            Mode::Ask => {
                self.prefix.push((channel, text.to_owned()));
                Ok(())
            }
        }
    }

    fn flush(&mut self, channel: OutputTarget) -> io::Result<()> {
        match self.mode {
            Mode::Ask => Ok(()), // choice buffer is not console output yet
            Mode::Save => self.file.as_mut().expect("save mode output file").flush(),
            _ => match channel {
                OutputTarget::Stdout => self.out.flush(),
                OutputTarget::Stderr => self.err.flush(),
            },
        }
    }
}

fn bounded_control_line(terminal: &mut dyn BufRead) -> io::Result<String> {
    let mut bytes = Vec::new();
    terminal.take(4097).read_until(b'\n', &mut bytes)?;
    if bytes.len() > 4096 || !bytes.ends_with(b"\n") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "incomplete or oversized output choice",
        ));
    }
    bytes.pop();
    if bytes.last() == Some(&b'\r') {
        bytes.pop();
    }
    String::from_utf8(bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "output choice is not UTF-8"))
}

fn counter_overflow() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "program output counter overflowed",
    )
}
