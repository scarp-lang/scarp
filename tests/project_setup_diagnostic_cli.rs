//! Project setup failures and test results belong to different streams.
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
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("scarp-project-setup-{}-{id}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap()
    }

    fn project(&self, relative: &str) -> PathBuf {
        let path = self.0.join(relative);
        let init = Command::new(env!("CARGO_BIN_EXE_scarp"))
            .arg("init")
            .arg(&path)
            .output()
            .unwrap();
        assert!(init.status.success(), "{init:?}");
        path
    }

    fn diagnostic(&self, args: &[&str], code: i32) -> String {
        let output = self.run(args);
        assert_eq!(output.status.code(), Some(code), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.starts_with("{\"schema_version\":1,\"severity\":\"error\",\"code\":null,"),
            "{stderr}"
        );
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
        assert!(
            stderr.contains("\"primary\":null,\"related\":[]"),
            "{stderr}"
        );
        stderr
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn both_project_commands_report_setup_errors_on_json_stderr() {
    let root = Workspace::new();
    for command in [&["project", "info"][..], &["test"][..]] {
        let mut args = command.to_vec();
        args.extend(["--json", "--diagnostic-format=json"]);
        let json = root.diagnostic(&args, 1);
        assert!(
            json.contains("manifest") || json.contains(".project"),
            "{json}"
        );

        let human = root.run(command);
        assert_eq!(human.status.code(), Some(1), "{human:?}");
        assert!(human.stdout.is_empty());
        assert!(human.stderr.starts_with(b"error: "), "{human:?}");
    }
}

#[test]
fn malformed_project_flags_keep_explicit_json_usage_and_do_not_swallow_options() {
    let root = Workspace::new();
    for command in [&["project", "info"][..], &["test"][..]] {
        let mut duplicate = command.to_vec();
        duplicate.extend(["--diagnostic-format", "json", "--diagnostic-format=text"]);
        assert!(root
            .diagnostic(&duplicate, 2)
            .contains("cannot be repeated"));

        let mut missing = command.to_vec();
        missing.extend(["--diagnostic-format", "--diagnostic-format=json"]);
        assert!(root.diagnostic(&missing, 2).contains("requires a value"));

        let mut wrong = command.to_vec();
        wrong.extend(["--not-a-real-project-option", "--diagnostic-format=json"]);
        assert!(root
            .diagnostic(&wrong, 2)
            .contains("not-a-real-project-option"));
    }

    let missing_filter = root.diagnostic(&["test", "--filter", "--diagnostic-format=json"], 2);
    assert!(missing_filter.contains("--filter requires a filename substring"));
}

#[test]
fn literal_dash_directory_is_not_a_diagnostic_option() {
    let root = Workspace::new();
    let path = root.project("--diagnostic-format=json");
    assert!(Path::is_dir(&path));
    for command in [&["project", "info"][..], &["test"][..]] {
        let mut args = command.to_vec();
        args.extend(["--json", "--", "--diagnostic-format=json"]);
        let output = root.run(&args);
        assert!(
            output.status.success() && output.stderr.is_empty(),
            "{output:?}"
        );
        assert!(
            output.stdout.starts_with(b"{\"schema_version\":"),
            "{output:?}"
        );
    }

    let missing = root.run(&["test", "--", "--diagnostic-format=text"]);
    assert_eq!(missing.status.code(), Some(1), "{missing:?}");
    assert!(missing.stderr.starts_with(b"error: "), "{missing:?}");
}

#[test]
fn stderr_format_does_not_change_test_report_schema_or_case_failure() {
    let root = Workspace::new();
    let path = root.project("fixture");
    fs::write(path.join("tests/case.srp"), "print(missing_name);\n").unwrap();
    for schema in ["--json", "--json=v2"] {
        let baseline = root.run(&["test", schema, "fixture"]);
        let actual = root.run(&["test", schema, "--diagnostic-format", "json", "fixture"]);
        assert_eq!(baseline.status.code(), Some(1), "{baseline:?}");
        assert_eq!(actual.status.code(), Some(1), "{actual:?}");
        assert!(actual.stderr.is_empty(), "{actual:?}");
        assert_eq!(baseline.stdout, actual.stdout);
        assert!(String::from_utf8(actual.stdout)
            .unwrap()
            .contains("tests/case.srp"));
    }
}
