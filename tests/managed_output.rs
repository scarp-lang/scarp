use std::{
    fs, io,
    path::PathBuf,
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};

use scarp::{
    ast::OutputTarget,
    managed_output::{OutputCount, OutputSink},
    ExecutionOptions, InputLimits, RunError,
};

#[derive(Default)]
struct Recording(Vec<(OutputTarget, String)>);

impl OutputSink for Recording {
    fn statement(&mut self, channel: OutputTarget, text: &str) -> io::Result<()> {
        self.0.push((channel, text.to_string()));
        Ok(())
    }
}

#[test]
fn counts_utf8_and_interleaved_partial_lines_without_counting_writes_as_lines() {
    use OutputTarget::{Stderr, Stdout};
    let first = OutputCount::default().with_statement(Stdout, "α").unwrap();
    assert_eq!((first.bytes(), first.lines()), (2, 1));
    let second = first.with_statement(Stderr, "a\nβ\n").unwrap();
    assert_eq!((second.bytes(), second.lines()), (7, 3));
    let third = second.with_statement(Stdout, "🙂\nb").unwrap();
    assert_eq!((third.bytes(), third.lines()), (13, 4));
    let last = third.with_statement(Stdout, "\r\n").unwrap();
    assert_eq!((last.bytes(), last.lines()), (15, 4));
}

#[test]
fn runtime_delivers_whole_statements_and_preserves_the_earlier_prefix_on_error() {
    let source = "print(\"a\\nb\", \"世界\"); ewrite(\"🙂\"); print(\"not sent\", 1 / 0);";
    let program = scarp::compile(source).unwrap();
    let mut io = Recording::default();
    let result = scarp::interpreter::execute_managed(
        &program,
        None,
        &mut io,
        ExecutionOptions::default(),
        InputLimits::default(),
    );
    assert!(matches!(result, Err(RunError::Diagnostic(_))));
    assert_eq!(
        io.0,
        vec![
            (OutputTarget::Stdout, "a\nb 世界\n".into()),
            (OutputTarget::Stderr, "🙂".into()),
        ]
    );
    let mut old_output = Vec::new();
    let mut old_stderr = Vec::new();
    assert!(scarp::run_with_io_and_options(
        source,
        &mut old_output,
        &mut old_stderr,
        ExecutionOptions::default()
    )
    .is_err());
    assert!(old_output.is_empty() && old_stderr.is_empty());
}

#[test]
fn no_cumulative_capture_for_completed_statements_but_work_budget_still_applies() {
    let text = "var i = 1; while i <= 1000 { print(i); i += 1; }";
    let program = scarp::compile(text).unwrap();
    let mut sink = Recording::default();
    let mut options = ExecutionOptions {
        max_capture_bytes: 72,
        ..ExecutionOptions::default()
    };
    scarp::interpreter::execute_managed(&program, None, &mut sink, options, InputLimits::default())
        .unwrap();
    assert_eq!(sink.0.len(), 1000);
    assert_eq!(sink.0.last().unwrap().1, "1000\n");
    options.limits.max_steps = 40;
    let mut short = Recording::default();
    assert!(scarp::interpreter::execute_managed(
        &program,
        None,
        &mut short,
        options,
        InputLimits::default(),
    )
    .is_err());
    assert!(!short.0.is_empty() && short.0.len() < 1000);
}

#[test]
fn sink_failure_stops_evaluation_at_once_and_is_not_retried() {
    struct Reject(usize);
    impl OutputSink for Reject {
        fn statement(&mut self, _: OutputTarget, _: &str) -> io::Result<()> {
            self.0 += 1;
            Err(io::Error::new(io::ErrorKind::Interrupted, "cancel"))
        }
    }
    let program = scarp::compile("print(1); print(1 / 0);").unwrap();
    let mut sink = Reject(0);
    let failure = scarp::interpreter::execute_managed(
        &program,
        None,
        &mut sink,
        ExecutionOptions::default(),
        InputLimits::default(),
    );
    assert!(
        matches!(failure, Err(RunError::Output(err)) if err.kind() == io::ErrorKind::Interrupted)
    );
    assert_eq!(sink.0, 1);
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "scarp-output-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn source(&self, text: &str) {
        fs::write(self.0.join("main.srp"), text).unwrap();
    }
    fn exec(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .current_dir(&self.0)
            .args(["exec"])
            .args(args)
            .arg("main.srp")
            .stdin(Stdio::null())
            .output()
            .unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn cli_limited_is_a_complete_statement_prefix_and_full_is_explicit() {
    let scratch = Scratch::new();
    scratch.source("write(\"α\"); print(\"🙂\"); print(\"x\");");
    let limited = scratch.exec(&["--output-mode", "limited", "--max-output-bytes", "6"]);
    assert!(limited.status.success());
    assert_eq!(limited.stdout, "α".as_bytes());
    assert!(String::from_utf8_lossy(&limited.stderr).contains("incomplete"));
    let line = scratch.exec(&["--output-mode", "limited", "--max-output-lines", "1"]);
    assert!(line.status.success());
    assert_eq!(line.stdout, "α🙂\n".as_bytes());
    let full = scratch.exec(&["--output-mode", "full", "--max-output-bytes", "0"]);
    assert!(full.status.success());
    assert_eq!(full.stdout, "α🙂\nx\n".as_bytes());
}

#[test]
fn cli_save_is_complete_lf_preserves_bytes_and_never_replaces_output() {
    let scratch = Scratch::new();
    scratch.source("print(\"α\"); ewrite(\"🙂\"); print(1);");
    let args = [
        "--output-mode",
        "save",
        "--output-file",
        "report.txt",
        "--max-output-file-bytes",
        "9",
    ];
    let saved = scratch.exec(&args);
    assert!(saved.status.success(), "{:?}", saved.stderr);
    assert!(saved.stdout.is_empty());
    assert_eq!(
        fs::read(scratch.0.join("report.txt")).unwrap(),
        "α\n🙂1\n".as_bytes()
    );
    scratch.source("print(2);");
    assert!(!scratch.exec(&args).status.success());
    assert_eq!(
        fs::read(scratch.0.join("report.txt")).unwrap(),
        "α\n🙂1\n".as_bytes()
    );
}

#[test]
fn cli_save_discards_runtime_failure_quota_and_impossible_destination() {
    let scratch = Scratch::new();
    scratch.source("print(1); print(1 / 0);");
    let base = ["--output-mode", "save", "--output-file", "report.txt"];
    assert!(!scratch.exec(&base).status.success());
    assert!(!scratch.0.join("report.txt").exists());
    scratch.source("print(111111111);");
    assert!(!scratch
        .exec(&[
            "--output-mode",
            "save",
            "--output-file",
            "report.txt",
            "--max-output-file-bytes",
            "9",
        ])
        .status
        .success());
    assert!(!scratch.0.join("report.txt").exists());
    assert!(!scratch
        .exec(&[
            "--output-mode",
            "save",
            "--output-file",
            "missing/report.txt"
        ])
        .status
        .success());
    assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 1);
}

#[test]
fn cli_cancel_is_noninteractive_while_ask_refuses_a_pipe_and_plain_prompts_are_not_partial() {
    let scratch = Scratch::new();
    scratch.source("print(1); print(2); print(1 / 0);");
    let cancel = scratch.exec(&["--output-mode", "cancel", "--max-output-lines", "1"]);
    assert_eq!(cancel.status.code(), Some(130));
    assert_eq!(cancel.stdout, b"1\n");
    assert!(!scratch.exec(&["--output-mode", "ask"]).status.success());
    scratch.source("print(ask(\"do not send a prompt\"));");
    let refused = scratch.exec(&["--output-mode", "full"]);
    assert!(!refused.status.success());
    assert!(refused.stdout.is_empty());
}

#[test]
fn huge_iteration_count_is_never_the_output_decision_and_nonprinting_continues() {
    let scratch = Scratch::new();
    scratch.source("var i = 1; while i <= 1000000000 { print(i); i += 1; }");
    let stopped = scratch.exec(&["--output-mode", "cancel", "--max-output-lines", "3"]);
    assert_eq!(stopped.status.code(), Some(130));
    assert_eq!(stopped.stdout, b"1\n2\n3\n");

    scratch.source("var i = 0; while i < 10000 { i += 1; }");
    let quiet = scratch.exec(&[
        "--output-mode",
        "cancel",
        "--max-output-lines",
        "0",
        "--max-output-bytes",
        "0",
    ]);
    assert!(quiet.status.success());
    assert!(quiet.stdout.is_empty());

    scratch.source("while true { print(1); }");
    let bounded = scratch.exec(&[
        "--output-mode",
        "limited",
        "--max-output-lines",
        "3",
        "--max-steps",
        "100",
    ]);
    assert!(!bounded.status.success());
    assert_eq!(bounded.stdout, b"1\n1\n1\n");
}

#[test]
fn nested_and_recursive_output_preserve_statement_order() {
    let scratch = Scratch::new();
    scratch.source("funcra count(n: integer) -> integer { print(n); if n == 0 { return 0; } return count(n - 1); } var i = 0; while i < 2 { var j = 0; while j < 2 { print(count(1)); j += 1; } i += 1; }");
    let ordinary = scratch.exec(&[]);
    assert!(ordinary.status.success(), "{:?}", ordinary.stderr);
    let streaming = scratch.exec(&["--output-mode", "full"]);
    assert!(streaming.status.success(), "{:?}", streaming.stderr);
    assert_eq!(ordinary.stdout, streaming.stdout);
    assert_eq!(streaming.stdout, b"1\n0\n0\n1\n0\n0\n1\n0\n0\n1\n0\n0\n");
}

#[cfg(unix)]
#[test]
fn real_permission_denial_does_not_execute_or_claim_a_complete_file() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new();
    let parent = scratch.0.join("read-only");
    fs::create_dir(&parent).unwrap();
    fs::set_permissions(&parent, fs::Permissions::from_mode(0o500)).unwrap();
    // Privileged environments can legitimately write here. The unprivileged
    // qualification host exercises the actual permission error.
    if fs::write(parent.join("control"), b"x").is_ok() {
        fs::set_permissions(&parent, fs::Permissions::from_mode(0o700)).unwrap();
        return;
    }
    scratch.source("print(1); print(1 / 0);");
    let result = scratch.exec(&[
        "--output-mode",
        "save",
        "--output-file",
        "read-only/report.txt",
    ]);
    fs::set_permissions(&parent, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(!result.status.success());
    assert!(!parent.join("report.txt").exists());
    assert_eq!(fs::read_dir(&parent).unwrap().count(), 0);
    assert!(!String::from_utf8_lossy(&result.stderr).contains("division by zero"));
}

#[test]
fn static_output_is_exact_only_on_whitelisted_literals_and_never_runs_source() {
    let scratch = Scratch::new();
    scratch.source("print(\"α\", \"β\\nγ\"); ewrite(\"tail\"); eprint(\"!\");");
    let estimate = scratch.exec(&["--estimate-output"]);
    assert!(estimate.status.success());
    assert_eq!(
        estimate.stdout,
        b"{\"schema_version\":1,\"status\":\"exact_if_completed\",\"bytes\":15,\"lines\":3}\n"
    );
    let real = scratch.exec(&[]);
    assert_eq!(real.stdout.len() + real.stderr.len(), 15);

    scratch.source("print(1, true, false);");
    assert_eq!(
        scratch.exec(&["--estimate-output"]).stdout,
        b"{\"schema_version\":1,\"status\":\"exact_if_completed\",\"bytes\":13,\"lines\":1}\n"
    );

    for source in [
        "print(1 / 0);",
        "print(read_line());",
        "if true { print(\"dependent\"); }",
    ] {
        scratch.source(source);
        let estimate = scratch.exec(&["--estimate-output"]);
        assert!(estimate.status.success());
        assert_eq!(
            estimate.stdout,
            b"{\"schema_version\":1,\"status\":\"unavailable\"}\n"
        );
        assert!(estimate.stderr.is_empty());
    }
}

#[test]
fn static_positive_counter_proof_matches_actual_output_and_billion_formula() {
    let scratch = Scratch::new();
    for (start, end) in [
        (1, 1),
        (8, 12),
        (98, 103),
        (997, 1002),
        (1, 1000),
        (20, 19),
        (i64::MAX - 1, i64::MAX - 1),
    ] {
        scratch.source(&format!(
            "var i = {start}; while i <= {end} {{ print(i); i += 1; }}"
        ));
        let actual = scratch.exec(&[]);
        assert!(actual.status.success(), "{:?}", actual.stderr);
        let expected: String = (start..=end).map(|i| format!("{i}\n")).collect();
        assert_eq!(actual.stdout, expected.as_bytes());
        let lines = expected.bytes().filter(|&b| b == b'\n').count();
        let estimate = scratch.exec(&["--estimate-output"]);
        assert!(estimate.status.success(), "{:?}", estimate.stderr);
        assert_eq!(estimate.stdout, format!(
            "{{\"schema_version\":1,\"status\":\"exact_if_completed\",\"bytes\":{},\"lines\":{lines}}}\n",
            expected.len()).as_bytes());
    }
    scratch.source("var i = 1; while i <= 1000000000 { print(i); i += 1; }");
    let billion = scratch.exec(&["--estimate-output", "--max-steps", "0"]);
    assert!(billion.status.success());
    assert_eq!(billion.stdout, b"{\"schema_version\":1,\"status\":\"exact_if_completed\",\"bytes\":9888888899,\"lines\":1000000000}\n");
}

#[test]
fn static_counter_proof_rejects_mutation_alias_mixed_body_and_both_overflows() {
    let scratch = Scratch::new();
    for source in [
        "var i = 0; while i <= 9 { print(i); i += 1; }",
        "var i: i8 = to_i8(126); while i <= to_i8(127) { print(i); i += to_i8(1); }",
        "var i = 1; while i < 9 { print(i); i += 1; }",
        "var i = 1; while i <= 9 { print(i); i += 2; }",
        "var i = 1; while i <= 9 { print(i, i); i += 1; }",
        "var i = 1; while i <= 9 { i += 1; print(i); }",
        "var i = 1; while i <= 9 { write(i); i += 1; }",
        "var i = 1; while i <= 9 { print(i); eprint(i); i += 1; }",
        "var i = 1; var j = i; while i <= 9 { print(j); i += 1; }",
        "var i = 1; while i <= 9 { print(i); i = i + 1; }",
        "var i = 9223372036854775807; while i <= 9223372036854775807 { print(i); i += 1; }",
        "var i = 1; while i <= 9223372036854775806 { print(i); i += 1; }",
    ] {
        scratch.source(source);
        let estimate = scratch.exec(&["--estimate-output"]);
        assert!(estimate.status.success(), "{:?}", estimate.stderr);
        assert_eq!(
            estimate.stdout, b"{\"schema_version\":1,\"status\":\"unavailable\"}\n",
            "{source}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires GNU /usr/bin/df and a hard-link-capable temporary filesystem"]
fn cli_optional_disk_preflight_refuses_insufficient_space_and_keeps_exact_output() {
    let scratch = Scratch::new();
    scratch.source("print(\"α\"); ewrite(\"🙂\"); print(1);");
    let args = |required| {
        [
            "--output-mode",
            "save",
            "--output-file",
            "report.txt",
            "--max-output-file-bytes",
            "9",
            "--output-min-free-bytes",
            required,
        ]
    };
    let denied = scratch.exec(&args("18446744073709551615"));
    assert!(!denied.status.success());
    assert!(denied.stdout.is_empty());
    assert!(String::from_utf8_lossy(&denied.stderr).contains("not enough available output space"));
    assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 1);
    let accepted = scratch.exec(&args("9"));
    assert!(accepted.status.success(), "{:?}", accepted.stderr);
    assert!(accepted.stdout.is_empty());
    assert_eq!(
        fs::read(scratch.0.join("report.txt")).unwrap(),
        "α\n🙂1\n".as_bytes()
    );
}

#[test]
fn host_can_cancel_without_any_program_output_and_before_publication() {
    struct CancelAfterFirst(usize);
    impl OutputSink for CancelAfterFirst {
        fn checkpoint(&mut self) -> io::Result<()> {
            self.0 += 1;
            if self.0 == 2 {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "host cancelled"));
            }
            Ok(())
        }
        fn statement(&mut self, _: OutputTarget, _: &str) -> io::Result<()> {
            panic!("silent program must not emit a statement")
        }
    }
    let program = scarp::compile("var i = 1; while i < 10000 { i += 1; }").unwrap();
    let mut sink = CancelAfterFirst(0);
    assert!(matches!(
        scarp::interpreter::execute_managed(
            &program, None, &mut sink, ExecutionOptions::default(), InputLimits::default()
        ),
        Err(RunError::Output(err)) if err.kind() == io::ErrorKind::Interrupted
    ));
    assert_eq!(sink.0, 2);

    let scratch = Scratch::new();
    let target = scratch.0.join("never.txt");
    let mut staged = scarp::managed_output::OutputFile::create(&target, 100).unwrap();
    staged.write_statement("already staged\n").unwrap();
    let result = staged.finish_with_pre_publish_check(|| {
        Err(io::Error::new(io::ErrorKind::Interrupted, "host cancelled"))
    });
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Interrupted);
    assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 0);
}

#[test]
fn cli_cooperative_cancel_file_is_explicit_and_caller_owned() {
    let scratch = Scratch::new();
    scratch.source("print(\"must not run\");");
    let args = [
        "--output-mode",
        "save",
        "--output-file",
        "never.txt",
        "--output-cancel-file",
        "stop",
    ];
    fs::write(scratch.0.join("stop"), b"sender-owned").unwrap();
    let stop = scratch.exec(&args);
    assert_eq!(stop.status.code(), Some(130));
    assert!(stop.stdout.is_empty());
    assert!(!scratch.0.join("never.txt").exists());
    assert_eq!(fs::read(scratch.0.join("stop")).unwrap(), b"sender-owned");
    assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 2);
    fs::remove_file(scratch.0.join("stop")).unwrap();
    fs::create_dir(scratch.0.join("stop")).unwrap();
    let invalid = scratch.exec(&args);
    assert_eq!(invalid.status.code(), Some(1));
    assert!(!scratch.0.join("never.txt").exists());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("regular file"));
    fs::remove_dir(scratch.0.join("stop")).unwrap();
    let ok = scratch.exec(&args);
    assert!(ok.status.success());
    assert_eq!(
        fs::read(scratch.0.join("never.txt")).unwrap(),
        b"must not run\n"
    );
    let missing_parent = scratch.exec(&[
        "--output-mode",
        "full",
        "--output-cancel-file",
        "nonexistent/stop",
    ]);
    assert_eq!(missing_parent.status.code(), Some(1));
    assert!(missing_parent.stdout.is_empty());
}
