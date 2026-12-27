//! CLI contracts for targeted project-command usage errors.
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn cli(args: &[&str], cwd: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .current_dir(cwd)
        .output()
        .expect("Scarp CLI must start")
}

fn usage(args: &[&str], first_line: &str) -> String {
    let out = cli(args, Path::new(env!("CARGO_MANIFEST_DIR")));
    assert_eq!(out.status.code(), Some(2), "{args:?}: {out:?}");
    assert!(out.stdout.is_empty(), "{args:?}: {out:?}");
    let text = String::from_utf8(out.stderr).unwrap();
    assert_eq!(text.lines().next(), Some(first_line), "{args:?}");
    assert!(text.contains("Usage:"), "{text}");
    text
}

#[test]
fn test_command_names_the_invalid_option_or_operand() {
    let cases: &[(&[&str], &str)] = &[
        (
            &["test", "--filter"],
            "error: --filter requires a filename substring",
        ),
        (
            &["test", "--filter", "--list"],
            "error: --filter requires a filename substring",
        ),
        (
            &["test", "--filter", "--", "example"],
            "error: --filter requires a filename substring",
        ),
        (
            &["test", "--json", "--json=v2"],
            "error: --json and --json=v2 cannot be repeated or combined",
        ),
        (
            &["test", "--list", "--list"],
            "error: --list cannot be repeated",
        ),
        (
            &["test", "--require-tests", "--require-tests"],
            "error: --require-tests cannot be repeated",
        ),
        (
            &["test", "--filter", "one", "--filter", "two"],
            "error: --filter cannot be repeated",
        ),
        (
            &["test", "one", "two"],
            "error: only one project directory is accepted",
        ),
    ];
    for (args, expected) in cases {
        usage(args, expected);
    }
}

#[test]
fn unknown_and_invalid_options_do_not_echo_attached_values() {
    let hint = usage(
        &["project", "info", "--jsoon=sample-private-value"],
        "error: unknown option \"--jsoon\"; did you mean '--json'?",
    );
    assert!(!hint.contains("sample-private-value"));
    let hint = usage(
        &["test", "--lsit=sample-private-value"],
        "error: unknown option \"--lsit\"; did you mean '--list'?",
    );
    assert!(!hint.contains("sample-private-value"));
    let mode = usage(
        &["test", "--json=sample-private-value"],
        "error: expected --json or --json=v2",
    );
    assert!(!mode.contains("sample-private-value"));
    let filter = usage(
        &["test", "--filter", "sample-private/value"],
        "error: --filter must be a valid UTF-8 filename substring (1–128 bytes, without separators or control characters)",
    );
    assert!(!filter.contains("sample-private/value"));
}

#[test]
fn project_info_separates_duplicate_options_from_extra_directories() {
    usage(
        &["project", "info", "--json", "--json"],
        "error: --json cannot be repeated",
    );
    usage(
        &["project", "info", "one", "--", "--json"],
        "error: only one project directory is accepted",
    );
}

struct Workspace(PathBuf);
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn project_commands_still_accept_options_after_paths_and_literal_dash_paths() {
    let root = std::env::temp_dir().join(format!("scarp-project-cli-usage-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let temp = Workspace(root);
    assert!(cli(&["init", "--", "--sample"], &temp.0).status.success());

    let before_path = cli(&["project", "info", "--json", "--", "--sample"], &temp.0);
    let after_path = cli(&["project", "info", "./--sample", "--json"], &temp.0);
    assert!(before_path.status.success(), "{before_path:?}");
    assert!(after_path.status.success(), "{after_path:?}");
    assert_eq!(before_path.stdout, after_path.stdout);
    assert!(before_path.stderr.is_empty() && after_path.stderr.is_empty());

    let before_path = cli(&["test", "--json=v2", "--list", "--", "--sample"], &temp.0);
    let after_path = cli(&["test", "./--sample", "--list", "--json=v2"], &temp.0);
    assert!(before_path.status.success(), "{before_path:?}");
    assert!(after_path.status.success(), "{after_path:?}");
    assert_eq!(before_path.stdout, after_path.stdout);
    assert!(before_path.stderr.is_empty() && after_path.stderr.is_empty());
}
