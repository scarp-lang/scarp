//! Version aliases and nested help report the same context as canonical routes.
use std::process::{Command, Output};

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .output()
        .expect("Scarp CLI must start")
}

fn usage(args: &[&str]) -> String {
    let result = cli(args);
    assert_eq!(result.status.code(), Some(2), "{args:?}: {result:?}");
    assert!(result.stdout.is_empty(), "{args:?}: {result:?}");
    String::from_utf8(result.stderr).unwrap()
}

#[test]
fn project_subtopic_typos_share_context_with_direct_dispatch() {
    let expected = usage(&["project", "inof"]);
    assert!(expected.starts_with("error: unknown project topic \"inof\"; did you mean 'info'?"));
    let contextual = cli(&["project", "info", "--help"]);
    assert!(contextual.status.success() && contextual.stderr.is_empty());
    for command in ["help", "guide"] {
        assert_eq!(usage(&[command, "project", "inof"]), expected);
        let requested = cli(&[command, "project", "info"]);
        assert!(requested.status.success() && requested.stderr.is_empty());
        assert_eq!(requested.stdout, contextual.stdout);
    }
}

#[test]
fn version_aliases_reject_extra_operands_with_version_help() {
    let version = cli(&["version"]);
    assert!(version.status.success() && version.stderr.is_empty());
    let expected = usage(&["version", "extra"]);
    assert!(expected.starts_with("error: unexpected version arguments"));
    assert!(expected.contains("Usage: scarp version"));
    for alias in ["--version", "-V"] {
        assert_eq!(usage(&[alias, "extra"]), expected);
        assert_eq!(usage(&[alias, "--help"]), expected);
        let single = cli(&[alias]);
        assert!(single.status.success() && single.stderr.is_empty());
        assert_eq!(single.stdout, version.stdout);
    }
}
