use std::{
    fs,
    io::{self, BufRead, Cursor, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};

use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    ExecutionOptions, InputLimits, RunError,
};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

fn diagnostic(error: RunError) -> Diagnostic {
    match error {
        RunError::Diagnostic(diagnostic) => diagnostic,
        other => panic!("expected a Scarp diagnostic, got {other}"),
    }
}

fn run_reader(
    source: &str,
    reader: &mut impl BufRead,
    limits: InputLimits,
) -> Result<(Vec<u8>, Vec<u8>), Diagnostic> {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    match scarp::run_with_input_and_options(
        source,
        reader,
        &mut stdout,
        &mut stderr,
        ExecutionOptions::default(),
        limits,
    ) {
        Ok(()) => Ok((stdout, stderr)),
        Err(error) => Err(diagnostic(error)),
    }
}

#[derive(Debug)]
struct InteractiveRunFailure(Diagnostic, Vec<u8>, Vec<u8>);

type InteractiveReaderResult = Result<(Vec<u8>, Vec<u8>), Box<InteractiveRunFailure>>;

fn run_interactive_reader(
    source: &str,
    reader: &mut impl BufRead,
    limits: InputLimits,
) -> InteractiveReaderResult {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    match scarp::run_with_interactive_input_and_options(
        source,
        reader,
        &mut stdout,
        &mut stderr,
        ExecutionOptions::default(),
        limits,
    ) {
        Ok(()) => Ok((stdout, stderr)),
        Err(error) => Err(Box::new(InteractiveRunFailure(
            diagnostic(error),
            stdout,
            stderr,
        ))),
    }
}

#[derive(Debug)]
struct FragmentedReader {
    chunks: Vec<Vec<u8>>,
    chunk: usize,
    offset: usize,
    interruptions: usize,
    consumed: usize,
}

impl FragmentedReader {
    fn new(chunks: impl IntoIterator<Item = impl AsRef<[u8]>>) -> Self {
        Self {
            chunks: chunks
                .into_iter()
                .map(|chunk| chunk.as_ref().to_vec())
                .collect(),
            chunk: 0,
            offset: 0,
            interruptions: 0,
            consumed: 0,
        }
    }

    fn one_byte(bytes: &[u8]) -> Self {
        Self::new(bytes.iter().map(|byte| [*byte]))
    }

    fn with_interruptions(mut self, interruptions: usize) -> Self {
        self.interruptions = interruptions;
        self
    }

    fn consumed(&self) -> usize {
        self.consumed
    }

    fn normalize_cursor(&mut self) {
        while self.chunk < self.chunks.len() && self.offset == self.chunks[self.chunk].len() {
            self.chunk += 1;
            self.offset = 0;
        }
    }
}

impl BufRead for FragmentedReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.interruptions > 0 {
            self.interruptions -= 1;
            return Err(io::ErrorKind::Interrupted.into());
        }
        self.normalize_cursor();
        if self.chunk == self.chunks.len() {
            Ok(&[])
        } else {
            Ok(&self.chunks[self.chunk][self.offset..])
        }
    }

    fn consume(&mut self, amount: usize) {
        self.normalize_cursor();
        if self.chunk == self.chunks.len() {
            return;
        }
        let available = self.chunks[self.chunk].len() - self.offset;
        let amount = amount.min(available);
        self.offset += amount;
        self.consumed += amount;
    }
}

impl Read for FragmentedReader {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let count = {
            let available = self.fill_buf()?;
            let count = available.len().min(destination.len());
            destination[..count].copy_from_slice(&available[..count]);
            count
        };
        self.consume(count);
        Ok(count)
    }
}

#[test]
fn fragmented_reader_preserves_crlf_across_host_buffer_boundaries() {
    let mut reader = FragmentedReader::new([
        b"first\r".as_slice(),
        b"\nsecond\r".as_slice(),
        b"\nthird".as_slice(),
    ]);
    let (stdout, stderr) = run_reader(
        "print(read_line()); print(read_line()); print(read_line());",
        &mut reader,
        InputLimits::default(),
    )
    .unwrap();
    assert_eq!(stdout, b"first\nsecond\nthird\n");
    assert!(stderr.is_empty());
    assert_eq!(reader.consumed(), b"first\r\nsecond\r\nthird".len());
}

#[test]
fn one_byte_host_buffers_reassemble_multibyte_utf8_before_validation() {
    let text = "नमस्ते café 🌍\r\n";
    let mut reader = FragmentedReader::one_byte(text.as_bytes());
    let (stdout, stderr) = run_reader(
        "bind line = read_line(); print(line);",
        &mut reader,
        InputLimits::default(),
    )
    .unwrap();
    assert!(stderr.is_empty());
    assert!(String::from_utf8(stdout)
        .unwrap()
        .starts_with("नमस्ते café 🌍\n"));
    assert_eq!(reader.consumed(), text.len());
}

#[test]
fn invalid_utf8_split_across_chunks_is_rejected_without_replacement() {
    let mut reader = FragmentedReader::new([b"ok ".as_slice(), &[0xe2], &[0x28], b"\n"]);
    let error = run_reader(
        "print(\"buffered\"); print(read_line());",
        &mut reader,
        InputLimits::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, Kind::InputEncoding);
    assert_eq!(reader.consumed(), 6);
}

#[test]
fn interrupted_fill_buf_retries_are_bounded_by_the_execution_budget() {
    let source = "print(read_line());";
    let mut reader = FragmentedReader::new([b"ready\n".as_slice()]).with_interruptions(3);
    let options = ExecutionOptions {
        limits: scarp::ExecutionLimits {
            max_steps: 100,
            ..scarp::ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    scarp::run_with_input_and_options(
        source,
        &mut reader,
        &mut stdout,
        &mut stderr,
        options,
        InputLimits::default(),
    )
    .unwrap();
    assert_eq!(stdout, b"ready\n");
    assert!(stderr.is_empty());

    let mut reader = FragmentedReader::new([b"ready\n".as_slice()]).with_interruptions(100);
    let options = ExecutionOptions {
        limits: scarp::ExecutionLimits {
            max_steps: 12,
            ..scarp::ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    let error = scarp::run_with_input_and_options(
        source,
        &mut reader,
        &mut Vec::new(),
        &mut Vec::new(),
        options,
        InputLimits::default(),
    )
    .unwrap_err();
    assert_eq!(diagnostic(error).kind, Kind::ExecutionLimit);
    assert_eq!(reader.consumed(), 0);
}

#[test]
fn line_limit_counts_lf_and_crlf_raw_bytes_exactly() {
    for (bytes, exact) in [(b"abc\n".as_slice(), 4), (b"abc\r\n".as_slice(), 5)] {
        let mut reader = Cursor::new(bytes);
        let result = run_reader(
            "print(read_line());",
            &mut reader,
            InputLimits {
                max_line_bytes: exact,
                max_total_bytes: exact,
                max_reads: 1,
            },
        )
        .unwrap();
        assert_eq!(result.0, b"abc\n");

        let mut reader = Cursor::new(bytes);
        let error = run_reader(
            "print(read_line());",
            &mut reader,
            InputLimits {
                max_line_bytes: exact - 1,
                max_total_bytes: exact,
                max_reads: 1,
            },
        )
        .unwrap_err();
        assert_eq!(error.kind, Kind::InputLimit);
    }
}

#[test]
fn unterminated_final_line_uses_payload_bytes_without_inventing_a_terminator() {
    let mut reader = Cursor::new(b"abcd".as_slice());
    assert_eq!(
        run_reader(
            "print(read_line());",
            &mut reader,
            InputLimits {
                max_line_bytes: 4,
                max_total_bytes: 4,
                max_reads: 1,
            },
        )
        .unwrap()
        .0,
        b"abcd\n"
    );
    let mut reader = Cursor::new(b"abcd".as_slice());
    assert_eq!(
        run_reader(
            "print(read_line());",
            &mut reader,
            InputLimits {
                max_line_bytes: 3,
                max_total_bytes: 4,
                max_reads: 1,
            },
        )
        .unwrap_err()
        .kind,
        Kind::InputLimit
    );
}

#[test]
fn cumulative_byte_limit_is_shared_across_selected_reads() {
    let source = "print(read_line(), read_line());";
    let data = b"a\r\nb\n";
    let mut reader = Cursor::new(data.as_slice());
    assert_eq!(
        run_reader(
            source,
            &mut reader,
            InputLimits {
                max_line_bytes: 8,
                max_total_bytes: data.len(),
                max_reads: 2,
            },
        )
        .unwrap()
        .0,
        b"a b\n"
    );
    let mut reader = Cursor::new(data.as_slice());
    let error = run_reader(
        source,
        &mut reader,
        InputLimits {
            max_line_bytes: 8,
            max_total_bytes: data.len() - 1,
            max_reads: 2,
        },
    )
    .unwrap_err();
    assert_eq!(error.kind, Kind::InputLimit);
}

#[test]
fn read_quota_counts_eof_attempts_and_try_read_line_calls() {
    let source = r#"
        print(try_read_line());
        print(try_read_line());
        print(try_read_line());
    "#;
    let mut reader = Cursor::new(b"x\n".as_slice());
    let error = run_reader(
        source,
        &mut reader,
        InputLimits {
            max_reads: 2,
            ..InputLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.kind, Kind::InputLimit);
    assert_eq!(reader.position(), 2);

    let mut reader = Cursor::new(b"x\n".as_slice());
    let (stdout, _) = run_reader(
        "print(try_read_line()); print(try_read_line());",
        &mut reader,
        InputLimits {
            max_reads: 2,
            ..InputLimits::default()
        },
    )
    .unwrap();
    assert_eq!(stdout, b"(true, \"x\")\n(false, \"\")\n");
}

#[test]
fn read_line_or_distinguishes_eof_from_an_empty_line() {
    let mut empty_line = Cursor::new(b"\n".as_slice());
    let (stdout, _) = run_reader(
        "print(read_line_or(\"fallback\"));",
        &mut empty_line,
        InputLimits::default(),
    )
    .unwrap();
    assert_eq!(stdout, b"\n");

    let mut eof = Cursor::new(b"".as_slice());
    let (stdout, _) = run_reader(
        "print(read_line_or(\"fallback\"));",
        &mut eof,
        InputLimits::default(),
    )
    .unwrap();
    assert_eq!(stdout, b"fallback\n");
}

#[test]
fn ask_or_publishes_prompt_then_uses_fallback_only_for_eof() {
    let mut eof = Cursor::new(b"".as_slice());
    let (stdout, stderr) = run_interactive_reader(
        "print(ask_or(\"Name> \", \"anonymous\"));",
        &mut eof,
        InputLimits::default(),
    )
    .unwrap();
    assert_eq!(stdout, b"Name> anonymous\n");
    assert!(stderr.is_empty());

    let mut empty = Cursor::new(b"\n".as_slice());
    let (stdout, _) = run_interactive_reader(
        "print(ask_or(\"Name> \", \"anonymous\"));",
        &mut empty,
        InputLimits::default(),
    )
    .unwrap();
    assert_eq!(stdout, b"Name> \n");
}

#[test]
fn interactive_prompt_is_visible_even_when_later_typed_conversion_fails() {
    let mut reader = Cursor::new(b"private value\n".as_slice());
    let InteractiveRunFailure(error, stdout, stderr) = *run_interactive_reader(
        "print(\"buffered\"); print(input_integer(\"Number> \"));",
        &mut reader,
        InputLimits::default(),
    )
    .unwrap_err();
    assert_eq!(error.kind, Kind::NumericConversion);
    assert_eq!(stdout, b"Number> ");
    assert!(stderr.is_empty());
    assert!(!error.message.contains("private value"));
}

#[test]
fn typed_input_handles_crlf_and_unterminated_final_values() {
    let source = r#"
        bind a = input_integer("i> ");
        bind b = input_boolean("b> ");
        bind c = input_float("f> ");
        bind d = input_decimal("d> ");
        bind e = input_bigint("n> ");
        print(a, b, c, d, e);
    "#;
    let mut reader = FragmentedReader::one_byte(
        b"-42\r\ntrue\r\n1.25e1\r\n0.125\r\n999999999999999999999999".as_slice(),
    );
    let (stdout, stderr) =
        run_interactive_reader(source, &mut reader, InputLimits::default()).unwrap();
    assert_eq!(
        stdout,
        b"i> b> f> d> n> -42 true 12.5 0.125 999999999999999999999999\n"
    );
    assert!(stderr.is_empty());
}

#[test]
fn short_circuiting_never_touches_the_explicit_reader() {
    let source = r#"
        print(false and read_line() == "never");
        print(true or read_line() == "never");
        if false { print(read_line()); }
        print("done");
    "#;
    let mut reader = FragmentedReader::new([b"sentinel\n".as_slice()]);
    let (stdout, stderr) = run_reader(source, &mut reader, InputLimits::default()).unwrap();
    assert_eq!(stdout, b"false\ntrue\ndone\n");
    assert!(stderr.is_empty());
    assert_eq!(reader.consumed(), 0);
}

#[test]
fn selected_short_circuit_rhs_consumes_exactly_one_line() {
    for source in [
        "print(true and read_line() == \"yes\");",
        "print(false or read_line() == \"yes\");",
    ] {
        let mut reader = FragmentedReader::new([b"yes\nunused\n".as_slice()]);
        let (stdout, _) = run_reader(source, &mut reader, InputLimits::default()).unwrap();
        assert_eq!(stdout, b"true\n");
        assert_eq!(reader.consumed(), 4);
    }
}

#[test]
fn zero_line_or_total_limits_fail_before_reader_consumption() {
    for limits in [
        InputLimits {
            max_line_bytes: 0,
            ..InputLimits::default()
        },
        InputLimits {
            max_total_bytes: 0,
            ..InputLimits::default()
        },
        InputLimits {
            max_reads: 0,
            ..InputLimits::default()
        },
    ] {
        let mut reader = FragmentedReader::new([b"x\n".as_slice()]);
        let error = run_reader("print(read_line());", &mut reader, limits).unwrap_err();
        assert_eq!(error.kind, Kind::InputLimit);
        assert_eq!(reader.consumed(), 0);
    }
}

#[test]
fn large_fragmented_line_respects_exact_default_scale_boundaries() {
    let payload = vec![b'a'; 32 * 1024];
    let mut data = payload.clone();
    data.extend_from_slice(b"\r\n");
    let mut reader = FragmentedReader::one_byte(&data);
    let (stdout, stderr) = run_reader(
        "print(text_len(read_line()));",
        &mut reader,
        InputLimits {
            max_line_bytes: data.len(),
            max_total_bytes: data.len(),
            max_reads: 1,
        },
    )
    .unwrap();
    assert_eq!(stdout, b"32768\n");
    assert!(stderr.is_empty());
    assert_eq!(reader.consumed(), data.len());
}

#[test]
fn compiled_program_can_be_reused_with_independent_input_states() {
    let program = scarp::compile("print(read_line(), try_read_line());").unwrap();
    for (bytes, expected) in [
        (b"a\nb\n".as_slice(), b"a (true, \"b\")\n".as_slice()),
        (b"x\n".as_slice(), b"x (false, \"\")\n".as_slice()),
    ] {
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        scarp::interpreter::execute_with_input_and_options(
            &program,
            &mut Cursor::new(bytes),
            &mut stdout,
            &mut stderr,
            ExecutionOptions::default(),
            InputLimits::default(),
        )
        .unwrap();
        assert_eq!(stdout, expected);
        assert!(stderr.is_empty());
    }
}

struct Fixture {
    directory: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let id = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let directory =
            std::env::temp_dir().join(format!("scarp-alpha6-input-{}-{id}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        Self { directory }
    }

    fn file(&self, name: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> PathBuf {
        let path = self.directory.join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.directory);
    }
}

fn command() -> Command {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
}

fn piped(mut command: Command, stdin: &[u8]) -> Output {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    if let Some(mut writer) = child.stdin.take() {
        let _ = writer.write_all(stdin);
    }
    child.wait_with_output().unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn exec_reads_redirected_stdin_with_crlf_on_every_host_platform() {
    let fixture = Fixture::new();
    let source = fixture.file(
        "program with spaces.srp",
        "bind first = read_line(); bind second = read_line(); print(first, second);",
    );
    let mut process = command();
    process.arg("exec").arg(&source);
    let result = piped(process, b"alpha\r\nbeta\r\n");
    assert!(result.status.success(), "{}", stderr(&result));
    assert_eq!(result.stdout, b"alpha beta\n");
    assert!(result.stderr.is_empty());
}

#[test]
fn run_reads_redirected_stdin_without_requiring_interactive_mode() {
    let fixture = Fixture::new();
    let source = fixture.file("redirect.srp", "print(read_line());");
    let mut process = command();
    process.arg("run").arg(&source);
    let result = piped(process, "नमस्ते 🌍\r\n".as_bytes());
    assert!(result.status.success(), "{}", stderr(&result));
    assert_eq!(result.stdout, "नमस्ते 🌍\n".as_bytes());
    assert!(result.stderr.is_empty());
}

#[test]
fn exec_enables_prompts_for_piped_stdin_without_an_extra_flag() {
    let fixture = Fixture::new();
    let source = fixture.file("prompt.srp", "bind name = input(\"Name> \" ); print(name);");
    let mut process = command();
    process.arg("exec").arg(&source);
    let result = piped(process, b"Ada\r\n");
    assert!(result.status.success(), "{}", stderr(&result));
    assert_eq!(result.stdout, b"Name> Ada\n");
    assert!(result.stderr.is_empty());
}

#[test]
fn explicit_interactive_flag_remains_compatible_with_exec() {
    let fixture = Fixture::new();
    let source = fixture.file("compat.srp", r#"print(input("> "));"#);
    let mut process = command();
    process.args(["exec", "--interactive"]).arg(&source);
    let result = piped(process, b"ok\n");
    assert!(result.status.success(), "{}", stderr(&result));
    assert_eq!(result.stdout, b"> ok\n");
}

#[test]
fn input_file_bypasses_stdin_and_handles_windows_line_endings() {
    let fixture = Fixture::new();
    let source = fixture.file("input-file.srp", "print(read_line()); print(read_line());");
    let input = fixture.file("payload.txt", b"from-file\r\nsecond\r\n");
    let mut process = command();
    process
        .arg("run")
        .arg("--input-file")
        .arg(&input)
        .arg(&source);
    let result = piped(process, b"from-stdin\nignored\n");
    assert!(result.status.success(), "{}", stderr(&result));
    assert_eq!(result.stdout, b"from-file\nsecond\n");
    assert!(result.stderr.is_empty());
}

#[test]
fn exec_input_file_supports_prompts_and_does_not_touch_stdin() {
    let fixture = Fixture::new();
    let source = fixture.file("prompt-file.srp", "print(input(\"Value> \"));");
    let input = fixture.file("input data.txt", b"file-value\r\n");
    let mut process = command();
    process
        .arg("exec")
        .arg("--input-file")
        .arg(&input)
        .arg(&source);
    let result = piped(process, b"stdin-value\n");
    assert!(result.status.success(), "{}", stderr(&result));
    assert_eq!(result.stdout, b"Value> file-value\n");
}

#[test]
fn invalid_utf8_input_file_reports_input_encoding_without_partial_output() {
    let fixture = Fixture::new();
    let source = fixture.file("invalid.srp", "print(\"buffered\"); print(read_line());");
    let input = fixture.file("invalid.bin", [0xff, b'\n']);
    let result = command()
        .arg("run")
        .arg("--input-file")
        .arg(&input)
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    assert!(stderr(&result).contains("E"));
    assert!(stderr(&result).to_ascii_lowercase().contains("utf"));
}

#[test]
fn check_never_consumes_redirected_stdin_for_input_programs() {
    let fixture = Fixture::new();
    let source = fixture.file("check-input.srp", "print(read_line());");
    let mut process = command();
    process.arg("check").arg(&source);
    let result = piped(process, b"supplied-but-not-readable\n");
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    let error = stderr(&result);
    assert!(
        error.contains("input") || error.contains("Input"),
        "{error}"
    );
}

#[test]
fn input_limits_cli_flags_apply_to_redirected_exec() {
    let fixture = Fixture::new();
    let source = fixture.file("limits.srp", "print(read_line());");
    let mut process = command();
    process
        .args(["exec", "--max-input-line-bytes", "4"])
        .arg(&source);
    let result = piped(process, b"abcd\n");
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    assert!(stderr(&result).contains("input"));

    let mut process = command();
    process
        .args(["exec", "--max-input-line-bytes", "5"])
        .arg(&source);
    let result = piped(process, b"abcd\n");
    assert!(result.status.success(), "{}", stderr(&result));
    assert_eq!(result.stdout, b"abcd\n");
}

#[test]
fn unicode_source_and_input_paths_are_accepted_by_input_file_mode() {
    let fixture = Fixture::new();
    let source = fixture.file("कार्यक्रम/मुख्य.srp", "print(read_line());");
    let input = fixture.file("डेटा/नाम.txt", "संस्कार 🌍\r\n".as_bytes());
    let result = command()
        .arg("run")
        .arg("--input-file")
        .arg(&input)
        .arg(&source)
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", stderr(&result));
    assert_eq!(result.stdout, "संस्कार 🌍\n".as_bytes());
}

#[test]
fn missing_input_file_is_reported_after_source_compilation() {
    let fixture = Fixture::new();
    let source = fixture.file("valid.srp", "print(read_line());");
    let missing = fixture.directory.join("missing.txt");
    let result = command()
        .arg("run")
        .arg("--input-file")
        .arg(&missing)
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    assert!(stderr(&result).contains("could not open input file"));
}

#[test]
fn source_diagnostic_precedes_missing_input_file_error() {
    let fixture = Fixture::new();
    let source = fixture.file("broken.srp", "print(missing_name); print(read_line());");
    let missing = fixture.directory.join("missing.txt");
    let result = command()
        .arg("run")
        .arg("--input-file")
        .arg(&missing)
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    let error = stderr(&result);
    assert!(!error.contains("could not open input file"), "{error}");
}

#[test]
fn input_file_option_is_rejected_for_nonexecution_commands() {
    let fixture = Fixture::new();
    let source = fixture.file("tokens.srp", "print(1);");
    let input = fixture.file("input.txt", b"unused\n");
    for command_name in ["tokens", "verify", "check"] {
        let result = command()
            .arg(command_name)
            .arg("--input-file")
            .arg(&input)
            .arg(&source)
            .output()
            .unwrap();
        assert_eq!(
            result.status.code(),
            Some(2),
            "{command_name}: {}",
            stderr(&result)
        );
    }
}

#[test]
fn repeated_cli_reads_preserve_empty_and_unterminated_lines() {
    let fixture = Fixture::new();
    let source = fixture.file(
        "lines.srp",
        "print(read_line()); print(read_line()); print(read_line());",
    );
    let mut process = command();
    process.arg("run").arg(&source);
    let result = piped(process, b"first\r\n\r\nlast");
    assert!(result.status.success(), "{}", stderr(&result));
    assert_eq!(result.stdout, b"first\n\nlast\n");
}
