//! Cross-platform CLI contracts for project test execution.
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Workspace(PathBuf);

impl Workspace {
    fn new() -> Self {
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "scarp-cli-test-project-{}-{serial}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn child(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command(args: &[&str], dir: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("Scarp CLI should start")
}

fn project(ws: &Workspace, name: &str) -> PathBuf {
    let path = ws.child(name);
    let output = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("init")
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    path
}

#[test]
fn empty_suite_is_reported_explicitly_not_silently() {
    let ws = Workspace::new();
    let root = project(&ws, "empty नमस्ते");
    let result = command(&["test"], &root);
    assert!(result.status.success(), "{result:?}");
    assert!(result.stdout.starts_with(b"No .srp test files found"));
    assert!(result.stderr.is_empty());
}

#[test]
fn tests_run_in_deterministic_filename_order_and_can_import_project_sources() {
    let ws = Workspace::new();
    let root = project(&ws, "cross-module");
    fs::write(root.join("src/math.srp"), "pub bind answer = 42;\n").unwrap();
    fs::write(root.join("tests/zeta.srp"), "print(2 + 2);\n").unwrap();
    fs::write(
        root.join("tests/alpha.srp"),
        "import \"../src/math.srp\" as math;\nprint(math.answer);\n",
    )
    .unwrap();
    // Non-.srp files and nested directories are not recursively executed.
    fs::write(root.join("tests/notes.txt"), "print(1 / 0);\n").unwrap();
    fs::create_dir(root.join("tests/nested")).unwrap();
    fs::write(root.join("tests/nested/ignored.srp"), "print(1 / 0);\n").unwrap();
    let result = command(&["test"], &root);
    assert!(result.status.success(), "{result:?}");
    assert_eq!(
        std::str::from_utf8(&result.stdout).unwrap(),
        "PASS tests/alpha.srp\nPASS tests/zeta.srp\n2 passed, 0 failed\n"
    );
    assert!(result.stderr.is_empty());
    let explicit = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("test")
        .arg(&root)
        .output()
        .unwrap();
    assert_eq!(explicit.stdout, result.stdout);
}

#[test]
fn compilation_and_runtime_failures_both_fail_suite_without_leaking_program_output() {
    let ws = Workspace::new();
    let root = project(&ws, "failure");
    fs::write(root.join("tests/1-pass.srp"), "print(\"hello\");").unwrap();
    fs::write(root.join("tests/2-error.srp"), "print(1 / 0);").unwrap();
    fs::write(root.join("tests/3-unknown.srp"), "print(missing_symbol);").unwrap();
    let result = command(&["test"], &root);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert_eq!(
        std::str::from_utf8(&result.stdout).unwrap(),
        "PASS tests/1-pass.srp\nFAIL tests/2-error.srp\nFAIL tests/3-unknown.srp\n1 passed, 2 failed\n"
    );
    let details = String::from_utf8_lossy(&result.stderr);
    assert!(details.contains("tests/2-error.srp:"), "{details}");
    assert!(details.contains("tests/3-unknown.srp:"), "{details}");
    assert!(!result.stdout.windows(5).any(|w| w == b"hello"));
}

#[test]
fn requires_valid_manifest_and_rejects_non_directory_tests_path() {
    let ws = Workspace::new();
    let root = project(&ws, "guards");
    fs::remove_file(root.join("scarp.project")).unwrap();
    let result = command(&["test"], &root);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert!(result.stdout.is_empty());
    fs::write(
        root.join("scarp.project"),
        "project \"guards\" { version: \"0.1.0\" entry: \"../outside.srp\" type: \"application\" }\n",
    ).unwrap();
    let invalid = command(&["test"], &root);
    assert_eq!(invalid.status.code(), Some(1), "{invalid:?}");
    assert!(invalid.stdout.is_empty());

    let other = project(&ws, "invalid-tests-path");
    fs::remove_dir(other.join("tests")).unwrap();
    fs::write(other.join("tests"), "not a directory").unwrap();
    let invalid = command(&["test", "--list", "--json"], &other);
    assert_eq!(invalid.status.code(), Some(1), "{invalid:?}");
    assert!(invalid.stdout.is_empty());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("ordinary directory"));
}

#[test]
fn absent_test_directory_behaves_like_an_empty_suite() {
    let ws = Workspace::new();
    let legacy = ws.child("legacy-empty");
    let created = command(&["create", "legacy-empty"], &ws.0);
    assert!(created.status.success(), "{created:?}");
    // Both scaffold commands now create tests/; test the absent-path case.
    fs::remove_dir(legacy.join("tests")).unwrap();
    let modern = project(&ws, "modern-empty");
    fs::remove_dir(modern.join("tests")).unwrap();

    for root in [legacy, modern] {
        for (args, status, mode) in [
            (&["test", "--json"][..], 0, "run"),
            (&["test", "--json", "--require-tests"][..], 1, "run"),
            (
                &["test", "--json", "--list", "--require-tests"][..],
                1,
                "list",
            ),
        ] {
            let result = command(args, &root);
            assert_eq!(result.status.code(), Some(status), "{result:?}");
            assert!(result.stderr.is_empty(), "{result:?}");
            assert_eq!(String::from_utf8(result.stdout).unwrap(), format!(
                "{{\"schema_version\":1,\"mode\":\"{mode}\",\"discovered\":0,\"passed\":0,\"failed\":0,\"tests\":[]}}\n"
            ));
        }
        assert!(!root.join("tests").exists());
    }
}

#[test]
fn tests_reject_bad_usage_and_accept_help() {
    let ws = Workspace::new();
    for args in [
        &["test", "--unknown"][..],
        &["test", "one", "two"][..],
        &["test", "--diagnostic-format=json", "."][..],
    ] {
        let result = command(args, &ws.0);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {result:?}");
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains("Usage: scarp test"));
    }
    for args in [&["test", "--help"][..], &["guide", "test"][..]] {
        let result = command(args, &ws.0);
        assert!(result.status.success(), "{args:?}: {result:?}");
        assert!(result.stderr.is_empty());
        assert!(result.stdout.starts_with(b"Usage: scarp test"));
    }
}

#[test]
fn discovery_limit_is_enforced_before_running_user_tests() {
    let ws = Workspace::new();
    let root = project(&ws, "too-many");
    for i in 0..65 {
        fs::write(root.join(format!("tests/{i:03}.srp")), "print(1 / 0);").unwrap();
    }
    let result = command(&["test"], &root);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("limit 64"));
}

#[test]
fn legacy_project_can_run_project_tests_without_migration() {
    let ws = Workspace::new();
    let root = ws.child("legacy");
    let output = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("create")
        .arg(&root)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    // Recreate a real pre-v2 uppercase manifest for backwards compatibility.
    fs::remove_file(root.join("scarp.project")).unwrap();
    fs::write(
        root.join("Scarp.project"),
        "scarp-project: 1\nname: legacy\nentry: src/main.srp\n",
    )
    .unwrap();
    fs::write(root.join("tests/test.srp"), "print(42);").unwrap();
    let result = command(&["test"], &root);
    assert!(result.status.success(), "{result:?}");
    assert!(String::from_utf8_lossy(&result.stdout).contains("1 passed, 0 failed"));
}

#[cfg(unix)]
#[test]
fn symlinked_test_directory_or_file_is_rejected() {
    use std::os::unix::fs::symlink;
    let ws = Workspace::new();
    let root = project(&ws, "symlinked");
    let outside = ws.child("outside.srp");
    fs::write(&outside, "print(42);").unwrap();
    symlink(&outside, root.join("tests/evil.srp")).unwrap();
    let result = command(&["test"], &root);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert!(result.stdout.is_empty());
    fs::remove_file(root.join("tests/evil.srp")).unwrap();
    fs::remove_dir(root.join("tests")).unwrap();
    let external_dir = ws.child("external-tests");
    fs::create_dir(&external_dir).unwrap();
    symlink(&external_dir, root.join("tests")).unwrap();
    let result = command(&["test"], &root);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert!(result.stdout.is_empty());
}

#[test]
fn golden_test_reports_both_stream_mismatches_without_exposing_either_stream() {
    let ws = Workspace::new();
    let root = project(&ws, "paired output");
    fs::write(
        root.join("tests/paired.srp"),
        "print(\"λ internal actual\"); eprint(\"one\");",
    )
    .unwrap();
    fs::write(root.join("tests/paired.stdout"), "λ internal wanted\n").unwrap();
    fs::write(root.join("tests/paired.stderr"), "one\nmore secret\n").unwrap();
    for flags in [&["test"][..], &["test", "--json"], &["test", "--json=v2"]] {
        let result = command(flags, &root);
        assert_eq!(result.status.code(), Some(1), "{result:?}");
        let out = String::from_utf8(result.stdout).unwrap();
        let err = String::from_utf8(result.stderr).unwrap();
        let diagnostic = if flags.len() == 1 {
            assert_eq!(out, "FAIL tests/paired.srp\n0 passed, 1 failed\n");
            &err
        } else {
            assert!(err.is_empty(), "{err}");
            assert!(out.contains("\"discovered\":1,\"passed\":0,\"failed\":1"));
            &out
        };
        let stdout = "stdout differs from .stdout at byte 12 (expected 19 bytes, received 19)";
        let stderr = "stderr differs from .stderr at byte 4 (expected 16 bytes, received 4)";
        assert!(
            diagnostic.contains(&format!("{stdout}; {stderr}")),
            "{diagnostic}"
        );
        assert!(!diagnostic.contains("internal actual"), "{diagnostic}");
        assert!(!diagnostic.contains("internal wanted"), "{diagnostic}");
        assert!(!diagnostic.contains("more secret"), "{diagnostic}");
        if flags.last() == Some(&"--json=v2") {
            assert!(diagnostic.contains("\"phase\":\"runtime\""), "{diagnostic}");
            assert!(diagnostic.contains("\"primary\":null"), "{diagnostic}");
        }
    }
}

#[test]
fn golden_test_preserves_single_stream_failure_and_real_runtime_error_precedence() {
    let ws = Workspace::new();
    let root = project(&ws, "runtime priority");
    fs::write(root.join("tests/paired.stdout"), "anything\n").unwrap();
    fs::write(root.join("tests/paired.stderr"), "same\n").unwrap();
    let file = root.join("tests/paired.srp");
    fs::write(&file, "print(\"different\"); eprint(\"same\");").unwrap();
    let result = command(&["test"], &root);
    assert_eq!(result.status.code(), Some(1));
    assert_eq!(
        String::from_utf8(result.stderr).unwrap(),
        "tests/paired.srp: stdout differs from .stdout at byte 0 (expected 9 bytes, received 10)\n"
    );
    fs::write(
        &file,
        "print(\"different\"); eprint(\"not same\"); assert(false);",
    )
    .unwrap();
    let result = command(&["test", "--json=v2"], &root);
    assert_eq!(result.status.code(), Some(1));
    let diagnostic = String::from_utf8(result.stdout).unwrap();
    assert!(diagnostic.contains("\"code\":\"E0065\""), "{diagnostic}");
    assert!(!diagnostic.contains("differs from"), "{diagnostic}");
}

#[cfg(unix)]
fn command_with_closed_stdout(args: &[&str], dir: &Path) -> Output {
    use std::{os::fd::OwnedFd, os::unix::net::UnixStream, process::Stdio};

    // No reader exists before spawning. This deterministically raises EPIPE,
    // unlike depending on the scheduler to close a child's stdout pipe first.
    let (reader, writer) = UnixStream::pair().unwrap();
    drop(reader);
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .current_dir(dir)
        .stdout(Stdio::from(OwnedFd::from(writer)))
        .output()
        .unwrap()
}

#[cfg(unix)]
#[test]
fn broken_buffered_report_keeps_the_empty_suite_gate_status() {
    let ws = Workspace::new();
    let root = project(&ws, "closed-empty-report");
    for args in [
        &["test", "--require-tests"][..],
        &["test", "--require-tests", "--json"][..],
        &["test", "--list", "--require-tests", "--json=v2"][..],
    ] {
        assert_eq!(command(args, &root).status.code(), Some(1), "{args:?}");
        let closed = command_with_closed_stdout(args, &root);
        assert_eq!(closed.status.code(), Some(1), "{args:?}: {closed:?}");
        assert!(closed.stderr.is_empty(), "{closed:?}");
    }
}

#[cfg(unix)]
#[test]
fn broken_buffered_report_keeps_failing_and_successful_suite_results() {
    let ws = Workspace::new();
    let root = project(&ws, "closed-suite-report");
    let case = root.join("tests/case.srp");
    for (source, expected) in [("print(1 / 0);", 1), ("print(9);", 0)] {
        fs::write(&case, source).unwrap();
        for args in [
            &["test"][..],
            &["test", "--json"][..],
            &["test", "--json=v2"][..],
        ] {
            let intact = command(args, &root);
            let closed = command_with_closed_stdout(args, &root);
            assert_eq!(intact.status.code(), Some(expected), "{args:?}");
            assert_eq!(closed.status.code(), Some(expected), "{args:?}: {closed:?}");
            assert_eq!(closed.stderr, intact.stderr, "{closed:?}");
        }
    }
}

#[test]
fn shared_sources_across_test_cases_keep_output_and_diagnostic_owners() {
    let ws = Workspace::new();
    let root = project(&ws, "shared-suite");
    fs::write(
        root.join("src/shared.srp"),
        "// प्रदेश 🌍\r\npub pure funcra answer()->integer { return 42; }\npub pure funcra fail()->integer { return 1 / 0; }",
    )
    .unwrap();
    fs::write(root.join("src/pad.srp"), "// reorders the discovered files").unwrap();
    fs::write(
        root.join("tests/alpha.srp"),
        "import \"../src/shared.srp\" as lib; print(lib.answer());",
    )
    .unwrap();
    fs::write(root.join("tests/alpha.stdout"), "42\n").unwrap();
    fs::write(
        root.join("tests/beta.srp"),
        "// a longer entry file\r\nimport \"../src/pad.srp\" as pad; import \"../src/./shared.srp\" as lib; print(lib.fail());",
    )
    .unwrap();
    fs::write(
        root.join("tests/gamma.srp"),
        "import \"../src/shared.srp\" as lib; print(lib.missing());",
    )
    .unwrap();
    let report = command(&["test", "--json=v2"], &root);
    assert_eq!(report.status.code(), Some(1), "{report:?}");
    assert!(report.stderr.is_empty());
    let result = String::from_utf8(report.stdout).unwrap();
    assert!(result.contains("\"discovered\":3,\"passed\":1,\"failed\":2"));
    assert!(result.contains("\"path\":\"tests/alpha.srp\",\"status\":\"passed\""));
    let (_, beta) = result.split_once("\"path\":\"tests/beta.srp\"").unwrap();
    let (beta, gamma) = beta.split_once("\"path\":\"tests/gamma.srp\"").unwrap();
    assert!(beta.contains("\"code\":\"E0008\""), "{beta}");
    assert!(beta.contains("src/shared.srp"), "{beta}");
    assert!(gamma.contains("\"code\":\"E0042\""), "{gamma}");
    assert!(gamma.contains("tests/gamma.srp"), "{gamma}");
    assert!(!result.contains(root.to_string_lossy().as_ref()));
}
