//! Deterministic, local project test discovery and compiler-backed execution.
//!
//! Test files are ordinary Scarp programs in a project's immediate `tests/`
//! directory. Exiting without a compiler or runtime error is a pass. This is
//! not a separate assertion framework and does not execute files during discovery.

use std::{
    fmt, fs,
    io::{self, Cursor, Read, Write},
    path::{Path, PathBuf},
};

use scarp::{
    diagnostics::write_json_message,
    modules::{self, FileSourceLoader, ModuleDiagnostic, ModuleLimits, ModuleRunError},
    ExecutionOptions, InputLimits,
};

const MAX_TESTS: usize = 64;
const MAX_TEST_DIRECTORY_ENTRIES: usize = 4096;
// Match the bounded report transport used by Studio and other clients.
const MAX_V2_REPORT_BYTES: usize = 256 * 1024;
const V2_HEADER_RESERVE: usize = 256;
const V2_CASE_SYNTAX_RESERVE: usize = 128;
const V2_MIN_DIAGNOSTIC_BYTES: usize = 1024;
const FAILURE_DETAIL_CHARS: usize = 1600;
const MAX_FILTER_BYTES: usize = 128;
const MAX_CASE_LABEL_BYTES: usize = 1024;
const MAX_FIXTURE_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy)]
pub enum JsonVersion {
    V1,
    V2,
}

/// A filter is a literal substring of a single UTF-8 test filename, not a
/// filesystem path, command option, regular expression, or glob.
pub fn valid_filter(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_FILTER_BYTES
        && !value.starts_with('-')
        && !value
            .chars()
            .any(|ch| ch.is_control() || matches!(ch, '/' | '\\' | ':'))
}

/// Accept only a canonical report label for a direct child of tests/.
/// The selector is used for comparison, never to construct a filesystem path.
pub fn valid_case_label(label: &str) -> bool {
    label.len() <= MAX_CASE_LABEL_BYTES
        && label
            .strip_prefix("tests/")
            .and_then(|name| name.strip_suffix(".srp").map(|stem| (name, stem)))
            .is_some_and(|(name, stem)| !stem.is_empty() && safe_filename(name))
}

fn safe_filename(name: &str) -> bool {
    !name
        .chars()
        .any(|ch| ch.is_control() || matches!(ch, '/' | '\\' | ':'))
}

pub(super) struct TestOptions<'a> {
    pub json: Option<JsonVersion>,
    pub json_diagnostics: bool,
    pub list_only: bool,
    pub require_tests: bool,
    pub filter: Option<&'a str>,
    pub case: Option<&'a str>,
}

struct ErrorReporter {
    json: bool,
}

impl ErrorReporter {
    fn write(&self, error: impl fmt::Display, stderr: &mut impl Write) -> u8 {
        if self.json {
            let _ = write_json_message(&error.to_string(), None, stderr);
        } else {
            let _ = writeln!(stderr, "error: {error}");
        }
        1
    }
}

fn discover(root: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let test_dir = root.join("tests");
    let metadata = match fs::symlink_metadata(&test_dir) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(format!(
                "could not inspect project tests directory: {error}"
            ))
        }
    };
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err("project tests path must be an ordinary directory, not a symlink".into());
    }
    let test_dir = fs::canonicalize(test_dir)
        .map_err(|error| format!("could not resolve project tests directory: {error}"))?;
    if !test_dir.starts_with(root) {
        return Err("project tests directory resolves outside the project root".into());
    }
    let mut candidates = Vec::new();
    let mut over_test_limit = false;
    let entries = fs::read_dir(&test_dir)
        .map_err(|error| format!("could not read project tests: {error}"))?;
    for (index, entry) in entries.enumerate() {
        // Bound the whole scan, including entries that will not be retained.
        if index >= MAX_TEST_DIRECTORY_ENTRIES {
            return Err(format!(
                "too many entries in project tests/ (scan limit {MAX_TEST_DIRECTORY_ENTRIES})"
            ));
        }
        let entry = entry.map_err(|error| format!("could not enumerate tests: {error}"))?;
        let name = entry.file_name();
        if Path::new(&name).extension() != Some(std::ffi::OsStr::new("srp")) {
            continue;
        }
        // Do not let directory order change whether the scan limit or the
        // test count takes precedence. Never retain more than MAX_TESTS entries.
        if candidates.len() == MAX_TESTS {
            over_test_limit = true;
        } else {
            candidates.push((name, entry));
        }
    }
    if over_test_limit {
        return Err(format!("too many project tests (limit {MAX_TESTS})"));
    }
    let mut candidates = candidates
        .into_iter()
        .map(|(name, entry)| {
            name.into_string()
                .map(|name| (name, entry))
                .map_err(|_| "test filenames must be UTF-8")
        })
        .collect::<Result<Vec<_>, _>>()?;
    candidates.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut files = Vec::with_capacity(candidates.len());
    for (filename, entry) in candidates {
        if !safe_filename(&filename) {
            return Err("test filename contains unsafe characters".into());
        }
        let label = format!("tests/{filename}");
        let kind = entry
            .file_type()
            .map_err(|error| format!("could not inspect test '{label}': {error}"))?;
        if !kind.is_file() {
            return Err(format!(
                "test '{label}' must be a regular .srp file, not a symlink or directory"
            ));
        }
        files.push((label, entry.path()));
    }
    Ok(files)
}

/// Read the optional sibling test input without reading process stdin.
///
/// A missing fixture preserves the previous no-input execution contract.
/// Malformed, oversized, or unsafe fixtures fail only their selected test;
/// listing remains read-only and does not inspect fixture bytes.
fn fixture(
    label: &str,
    test_path: &Path,
    root: &Path,
    extension: &str,
) -> Result<Option<Vec<u8>>, String> {
    let path = test_path.with_extension(extension);
    let meta = match fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(format!(
                "{label}: cannot inspect .{extension} fixture: {error}"
            ))
        }
    };
    if !meta.file_type().is_file() {
        return Err(format!(
            "{label}: .{extension} fixture must be an ordinary file, not a symlink or directory"
        ));
    }
    let canonical = fs::canonicalize(&path)
        .map_err(|error| format!("{label}: cannot resolve .{extension} fixture: {error}"))?;
    if !canonical.starts_with(root) {
        return Err(format!(
            "{label}: .{extension} fixture escapes the trusted project root"
        ));
    }
    let file = fs::File::open(&canonical)
        .map_err(|error| format!("{label}: cannot open .{extension} fixture: {error}"))?;
    let opened = file
        .metadata()
        .map_err(|error| format!("{label}: cannot stat .{extension} fixture: {error}"))?;
    if !opened.is_file() {
        return Err(format!(
            "{label}: .{extension} fixture is not a regular file"
        ));
    }
    let limit_name = if extension == "stdin" {
        "input limit"
    } else {
        "limit"
    };
    if opened.len() > MAX_FIXTURE_BYTES as u64 {
        return Err(format!(
            "{label}: .{extension} fixture exceeds the 1 MiB {limit_name}"
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_FIXTURE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("{label}: cannot read .{extension} fixture: {error}"))?;
    if bytes.len() > MAX_FIXTURE_BYTES {
        return Err(format!(
            "{label}: .{extension} fixture grew beyond the 1 MiB {limit_name}"
        ));
    }
    Ok(Some(bytes))
}

// Compare while replaying the interpreter's existing bounded output snapshots.
// Only the fixture and mismatch metadata are retained, never another copy of
// the program's output. With no fixture this writer discards the stream.
#[derive(Default)]
struct ExpectedOutput {
    bytes: Option<Vec<u8>>,
    seen: usize,
    difference: Option<usize>,
}

impl ExpectedOutput {
    fn from_fixture(bytes: Option<Vec<u8>>, stream: &str) -> Result<Self, Failure> {
        if bytes
            .as_deref()
            .is_some_and(|bytes| std::str::from_utf8(bytes).is_err())
        {
            return Err(Failure::Fixture(format!(
                ".{stream} fixture must contain valid UTF-8"
            )));
        }
        Ok(Self {
            bytes,
            ..Self::default()
        })
    }

    fn verify(&self, stream: &str) -> Result<(), Failure> {
        let Some(expected) = &self.bytes else {
            return Ok(());
        };
        if let Some(offset) = self
            .difference
            .or_else(|| (self.seen < expected.len()).then_some(self.seen))
        {
            return Err(Failure::OutputMismatch(format!(
                "{stream} differs from .{stream} at byte {offset} (expected {} bytes, received {})",
                expected.len(),
                self.seen,
            )));
        }
        Ok(())
    }
}

impl Write for ExpectedOutput {
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        if let Some(expected) = &self.bytes {
            if self.difference.is_none() {
                let available = &expected[self.seen..];
                self.difference = available
                    .iter()
                    .zip(input)
                    .position(|(a, b)| a != b)
                    .or_else(|| (input.len() > available.len()).then_some(available.len()))
                    .map(|offset| self.seen + offset);
            }
            self.seen = self
                .seen
                .checked_add(input.len())
                .ok_or_else(|| io::Error::other("output length exceeds host range"))?;
        }
        Ok(input.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

enum Failure {
    Compile(ModuleDiagnostic),
    Fixture(String),
    Runtime(ModuleRunError),
    OutputMismatch(String),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compile(error) => error.fmt(f),
            Self::Fixture(error) | Self::OutputMismatch(error) => error.fmt(f),
            Self::Runtime(error) => error.fmt(f),
        }
    }
}

impl Failure {
    fn text(&self) -> String {
        self.to_string()
            .chars()
            .take(FAILURE_DETAIL_CHARS)
            .collect()
    }

    fn structured(&self, bytes: usize) -> io::Result<ReportFailure> {
        let (phase, source) = match self {
            Self::Compile(error) => ("compile", Some(error)),
            Self::Fixture(_) => ("fixture", None),
            Self::OutputMismatch(_) | Self::Runtime(ModuleRunError::Output(_)) => ("runtime", None),
            Self::Runtime(ModuleRunError::Diagnostic(error)) => ("runtime", Some(error)),
        };
        let mut diagnostic = Vec::new();
        if let Some(error) = source {
            error.write_project_json(&mut diagnostic)?;
            if diagnostic.len() > bytes {
                diagnostic.clear();
                error.write_project_json_summary(&mut diagnostic, true)?;
            }
            if diagnostic.len() > bytes {
                diagnostic.clear();
                error.write_project_json_summary(&mut diagnostic, false)?;
            }
        } else {
            let help = matches!(self, Self::OutputMismatch(_)).then_some(
                "compare the expected fixture with program output using exact UTF-8 bytes",
            );
            let message = self.text();
            write_json_message(&message, help, &mut diagnostic)?;
            if diagnostic.len() > bytes {
                diagnostic.clear();
                let summary: String = message.chars().take(96).collect();
                write_json_message(&summary, None, &mut diagnostic)?;
            }
        }
        if diagnostic.len() > bytes {
            return Err(io::Error::other(
                "project test diagnostic exceeded its JSON byte budget",
            ));
        }
        // The compiler writer terminates a standalone diagnostic with LF.
        // Strip that terminator when embedding it in the single-line report.
        if diagnostic.last() == Some(&b'\n') {
            diagnostic.pop();
        }
        Ok(ReportFailure::Structured { phase, diagnostic })
    }
}

enum ReportFailure {
    Text(String),
    Structured {
        phase: &'static str,
        diagnostic: Vec<u8>,
    },
}

struct Case {
    path: String,
    error: Option<ReportFailure>,
}

fn write_report(
    stdout: &mut impl Write,
    discovered: usize,
    passed: usize,
    failed: usize,
    list_only: bool,
    version: JsonVersion,
    cases: &[Case],
) -> std::io::Result<()> {
    use crate::json::string;

    let mode = if list_only { "list" } else { "run" };
    let schema = match version {
        JsonVersion::V1 => 1,
        JsonVersion::V2 => 2,
    };
    write!(
        stdout,
        "{{\"schema_version\":{schema},\"mode\":\"{mode}\",\"discovered\":{discovered},\"passed\":{passed},\"failed\":{failed},\"tests\":["
    )?;
    for (index, case) in cases.iter().enumerate() {
        if index != 0 {
            write!(stdout, ",")?;
        }
        let status = if list_only {
            "discovered"
        } else if case.error.is_some() {
            "failed"
        } else {
            "passed"
        };
        stdout.write_all(b"{\"path\":")?;
        string(stdout, &case.path)?;
        write!(stdout, ",\"status\":\"{status}\"")?;
        if let (false, Some(error)) = (list_only, &case.error) {
            match error {
                ReportFailure::Text(error) => {
                    stdout.write_all(b",\"error\":")?;
                    string(stdout, error)?;
                }
                ReportFailure::Structured { phase, diagnostic } => {
                    write!(stdout, ",\"phase\":\"{phase}\",\"diagnostic\":")?;
                    stdout.write_all(diagnostic)?;
                }
            }
        }
        write!(stdout, "}}")?;
    }
    writeln!(stdout, "]}}")
}

#[derive(Default)]
struct JsonBytes(usize);

impl Write for JsonBytes {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.checked_add(bytes.len()).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "JSON byte count overflow")
        })?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn v2_diagnostic_budget(label: &str, case_count: usize) -> Option<usize> {
    // Run the actual encoder against a counter rather than allocating a
    // quoted copy. Budget and output cannot diverge when escapes change.
    let mut path = JsonBytes::default();
    crate::json::string(&mut path, label).ok()?;
    // Reserve worst-case case framing, including delimiters, and the full
    // outer report framing. Unused case shares need not be allocated.
    (MAX_V2_REPORT_BYTES - V2_HEADER_RESERVE)
        .checked_div(case_count)?
        .checked_sub(path.0.checked_add(V2_CASE_SYNTAX_RESERVE)?)
        .filter(|&bytes| bytes >= V2_MIN_DIAGNOSTIC_BYTES)
}

/// Discover direct project tests without compiling or executing anything,
/// or execute them through the real compiler with the original default
/// budgets. JSON reports emit one object in the selected schema.
pub fn run(
    directory: &Path,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
    options: TestOptions<'_>,
) -> u8 {
    let TestOptions {
        json,
        json_diagnostics,
        list_only,
        require_tests,
        filter,
        case,
    } = options;
    let reporter = ErrorReporter {
        json: json_diagnostics,
    };
    let project = match super::project::info(directory) {
        Ok(project) => project,
        Err(error) => return error.report(stderr, json_diagnostics),
    };
    let files = match discover(&project.root) {
        Ok(files) => files,
        Err(error) => return reporter.write(error, stderr),
    };
    // Inspect and validate *every* .srp entry before selecting by filename.
    // Filtering cannot bypass the 64-file limit or symlink safety checks.
    let mut files = files;
    if let Some(case) = case {
        files.retain(|(label, _)| label == case);
        if files.is_empty() {
            return reporter.write(
                format_args!("no discovered test has the label '{case}'"),
                stderr,
            );
        }
    } else if let Some(fragment) = filter {
        files.retain(|(label, _)| {
            label
                .strip_prefix("tests/")
                .is_some_and(|filename| filename.contains(fragment))
        });
    }
    let discovered = files.len();
    if matches!(json, Some(JsonVersion::V2))
        && files
            .iter()
            .any(|(label, _)| v2_diagnostic_budget(label, discovered).is_none())
    {
        return reporter.write(
            "project test filename exceeds the structured report budget",
            stderr,
        );
    }
    // Optional CI gate: a valid but empty suite must not silently pass.
    // Preserve the original zero-test text or JSON report for inspection.
    let empty_status = u8::from(require_tests && discovered == 0);

    if list_only {
        if let Some(version) = json {
            let cases: Vec<_> = files
                .into_iter()
                .map(|(path, _)| Case { path, error: None })
                .collect();
            return match write_report(stdout, discovered, 0, 0, true, version, &cases) {
                Ok(()) => empty_status,
                Err(error) => reporter.write(error, stderr),
            };
        }
        if discovered == 0 {
            return match writeln!(stdout, "No .srp test files found in tests/ (0 discovered)") {
                Ok(()) => empty_status,
                Err(error) => reporter.write(error, stderr),
            };
        }
        for (path, _) in files {
            if let Err(error) = writeln!(stdout, "{path}") {
                return reporter.write(error, stderr);
            }
        }
        return match writeln!(stdout, "{discovered} tests discovered") {
            Ok(()) => 0,
            Err(error) => reporter.write(error, stderr),
        };
    }

    if discovered == 0 && json.is_none() {
        return match writeln!(
            stdout,
            "No .srp test files found in tests/ (0 passed, 0 failed)"
        ) {
            Ok(()) => empty_status,
            Err(error) => reporter.write(error, stderr),
        };
    }

    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut cases = Vec::new();
    let loader = match FileSourceLoader::new(&project.root) {
        Ok(loader) if matches!(json, Some(JsonVersion::V2)) => loader.with_relative_diagnostics(),
        Ok(loader) => loader,
        Err(error) => {
            return reporter.write(
                format_args!("could not open trusted project loader: {error}"),
                stderr,
            )
        }
    };
    for (label, test_path) in files {
        let result = modules::compile_with_loader(&label, &loader, ModuleLimits::default())
            .map_err(Failure::Compile)
            .and_then(|program| {
                let read = |extension| {
                    fixture(&label, &test_path, loader.root(), extension).map_err(Failure::Fixture)
                };
                let input = read("stdin")?;
                let mut stdout = ExpectedOutput::from_fixture(read("stdout")?, "stdout")?;
                let mut stderr = ExpectedOutput::from_fixture(read("stderr")?, "stderr")?;
                let options = ExecutionOptions::default();
                match input {
                    Some(bytes) => program.execute_with_input(
                        &mut Cursor::new(bytes),
                        &mut stdout,
                        &mut stderr,
                        options,
                        InputLimits::default(),
                    ),
                    None => program.execute(&mut stdout, &mut stderr, options),
                }
                .map_err(Failure::Runtime)?;
                stdout.verify("stdout")?;
                stderr.verify("stderr")
            });
        match result {
            Ok(()) => {
                passed += 1;
                if json.is_some() {
                    cases.push(Case {
                        path: label,
                        error: None,
                    });
                } else if let Err(error) = writeln!(stdout, "PASS {label}") {
                    return reporter.write(error, stderr);
                }
            }
            Err(error) => {
                failed += 1;
                if let Some(version) = json {
                    let error = match version {
                        JsonVersion::V1 => ReportFailure::Text(error.text()),
                        JsonVersion::V2 => {
                            let budget = v2_diagnostic_budget(&label, discovered)
                                .expect("project test report budget checked");
                            match error.structured(budget) {
                                Ok(failure) => failure,
                                Err(error) => return reporter.write(error, stderr),
                            }
                        }
                    };
                    cases.push(Case {
                        path: label,
                        error: Some(error),
                    });
                } else {
                    if let Err(write_error) = writeln!(stdout, "FAIL {label}") {
                        return reporter.write(write_error, stderr);
                    }
                    // Ordinary program output is not an authenticated status
                    // line; include bounded compiler/runtime diagnostics only.
                    if let Err(write_error) = writeln!(stderr, "{label}: {}", error.text()) {
                        return reporter.write(write_error, stderr);
                    }
                }
            }
        }
    }
    if let Some(version) = json {
        if let Err(error) = write_report(stdout, discovered, passed, failed, false, version, &cases)
        {
            return reporter.write(error, stderr);
        }
    } else if let Err(error) = writeln!(stdout, "{passed} passed, {failed} failed") {
        return reporter.write(error, stderr);
    }

    if failed == 0 {
        empty_status
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v2_escaped_path_budget_counts_bytes_including_both_quotes() {
        let baseline = v2_diagnostic_budget("", 4).unwrap();
        for (label, encoded_payload_bytes) in [
            ("scripts/test.srp", 16),
            ("नाम.srp", 13),
            ("🪷", 4),
            ("\"\\\n\r\t", 10),
            ("\u{0000}\u{001f}\u{007f}\u{0085}\u{009f}", 30),
            ("\u{00a0}\u{2028}\u{feff}", 8),
        ] {
            assert_eq!(
                v2_diagnostic_budget(label, 4),
                Some(baseline - encoded_payload_bytes),
                "{label:?}"
            );
        }
        assert_eq!(v2_diagnostic_budget("", 0), None);

        let allowance = v2_diagnostic_budget("", MAX_TESTS).unwrap();
        let fit = "a".repeat(allowance - V2_MIN_DIAGNOSTIC_BYTES);
        assert_eq!(
            v2_diagnostic_budget(&fit, MAX_TESTS),
            Some(V2_MIN_DIAGNOSTIC_BYTES)
        );
        assert_eq!(v2_diagnostic_budget(&(fit + "a"), MAX_TESTS), None);
    }

    #[test]
    fn streaming_reports_keep_v1_and_v2_escaping_and_field_order() {
        let path = "tests/🪷\"\\\u{0085}.srp";
        let cases = [
            Case {
                path: path.into(),
                error: Some(ReportFailure::Text("expected\n\t\r\u{0001}न".into())),
            },
            Case {
                path: "tests/pass.srp".into(),
                error: None,
            },
        ];
        let escaped_path = r#"tests/🪷\"\\\u0085.srp"#;
        let mut report = Vec::new();
        write_report(&mut report, 2, 1, 1, false, JsonVersion::V1, &cases).unwrap();
        let expected_v1 = format!(
            "{{\"schema_version\":1,\"mode\":\"run\",\"discovered\":2,\"passed\":1,\"failed\":1,\"tests\":[{{\"path\":\"{escaped_path}\",\"status\":\"failed\",\"error\":\"expected\\n\\t\\r\\u0001न\"}},{{\"path\":\"tests/pass.srp\",\"status\":\"passed\"}}]}}\n"
        );
        assert_eq!(report, expected_v1.as_bytes());

        let structured = [
            Case {
                path: path.into(),
                error: Some(ReportFailure::Structured {
                    phase: "runtime",
                    diagnostic: br#"{"code":"E0002","message":"fail"}"#.to_vec(),
                }),
            },
            Case {
                path: "tests/pass.srp".into(),
                error: None,
            },
        ];
        report.clear();
        write_report(&mut report, 2, 1, 1, false, JsonVersion::V2, &structured).unwrap();
        let expected_v2 = format!(
            "{{\"schema_version\":2,\"mode\":\"run\",\"discovered\":2,\"passed\":1,\"failed\":1,\"tests\":[{{\"path\":\"{escaped_path}\",\"status\":\"failed\",\"phase\":\"runtime\",\"diagnostic\":{{\"code\":\"E0002\",\"message\":\"fail\"}}}},{{\"path\":\"tests/pass.srp\",\"status\":\"passed\"}}]}}\n"
        );
        assert_eq!(report, expected_v2.as_bytes());

        // A partially accepting writer must receive exactly the same bytes,
        // report its actual error kind, and not append unrelated text.
        struct Prefix {
            limit: usize,
            bytes: Vec<u8>,
        }
        impl Write for Prefix {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                let count = bytes.len().min(self.limit - self.bytes.len());
                if count == 0 {
                    return Err(std::io::ErrorKind::BrokenPipe.into());
                }
                self.bytes.extend_from_slice(&bytes[..count]);
                Ok(count)
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        for limit in 0..expected_v2.len() {
            let mut prefix = Prefix {
                limit,
                bytes: Vec::new(),
            };
            let failure = write_report(&mut prefix, 2, 1, 1, false, JsonVersion::V2, &structured)
                .unwrap_err();
            assert_eq!(failure.kind(), std::io::ErrorKind::BrokenPipe);
            assert_eq!(prefix.bytes, &expected_v2.as_bytes()[..limit]);
        }
    }

    #[test]
    fn complete_v2_report_fits_when_every_case_uses_its_escaped_byte_share() {
        let cases: Vec<_> = (0..MAX_TESTS)
            .map(|index| {
                let label = format!("tests/{}-{index}.srp", "\"न".repeat(85));
                let bytes = v2_diagnostic_budget(&label, MAX_TESTS).unwrap();
                let mut diagnostic = Vec::new();
                write_json_message("", None, &mut diagnostic).unwrap();
                let filler = "x".repeat(bytes - diagnostic.len());
                diagnostic.clear();
                write_json_message(&filler, None, &mut diagnostic).unwrap();
                assert_eq!(diagnostic.len(), bytes);
                diagnostic.pop();
                Case {
                    path: label,
                    error: Some(ReportFailure::Structured {
                        phase: "runtime",
                        diagnostic,
                    }),
                }
            })
            .collect();
        let mut report = Vec::new();
        write_report(
            &mut report,
            MAX_TESTS,
            0,
            MAX_TESTS,
            false,
            JsonVersion::V2,
            &cases,
        )
        .unwrap();
        assert!(report.len() <= MAX_V2_REPORT_BYTES);
        let report = String::from_utf8(report).unwrap();
        assert_eq!(report.matches("\"status\":\"failed\"").count(), MAX_TESTS);
    }

    #[test]
    fn filename_filter_rejects_paths_options_controls_and_oversized_text() {
        for invalid in ["", "-skip", "a/b", "a\\\\b", "c:d", "bad\\nname"] {
            assert!(!valid_filter(invalid), "{invalid:?}");
        }
        assert!(!valid_filter(&"a".repeat(129)));
        for valid in ["test", "हिंदी", "a b", "a.srp", &"a".repeat(128)] {
            assert!(valid_filter(valid), "{valid:?}");
        }
    }

    #[test]
    fn json_report_handles_empty_and_mixed_cases_without_inventing_diagnostics() {
        let mut empty = Vec::new();
        write_report(&mut empty, 0, 0, 0, false, JsonVersion::V1, &[]).unwrap();
        assert_eq!(
            std::str::from_utf8(&empty).unwrap(),
            "{\"schema_version\":1,\"mode\":\"run\",\"discovered\":0,\"passed\":0,\"failed\":0,\"tests\":[]}\n"
        );
        let cases = vec![
            Case {
                path: "tests/a\".srp".into(),
                error: None,
            },
            Case {
                path: "tests/b.srp".into(),
                error: Some(ReportFailure::Text("bad\nmessage".into())),
            },
        ];
        let mut out = Vec::new();
        write_report(&mut out, 2, 1, 1, false, JsonVersion::V1, &cases).unwrap();
        let output = String::from_utf8(out).unwrap();
        assert!(output.contains("\"path\":\"tests/a\\\".srp\""));
        assert!(output.contains("\"status\":\"failed\",\"error\":\"bad\\nmessage\""));
        let mut listed = Vec::new();
        write_report(&mut listed, 2, 0, 0, true, JsonVersion::V1, &cases).unwrap();
        let listed = String::from_utf8(listed).unwrap();
        assert!(listed.contains("\"mode\":\"list\""));
        assert!(listed.contains("\"status\":\"discovered\""));
        assert!(!listed.contains("\"error\""));
    }
}
