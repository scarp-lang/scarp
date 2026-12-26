//! Canonical inspect routes should not leak the legacy argument parser's help.
use std::process::{Command, Output};

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("Scarp CLI must start")
}

fn usage_error(args: &[&str]) -> String {
    let result = cli(args);
    assert_eq!(result.status.code(), Some(2), "{args:?}: {result:?}");
    assert!(result.stdout.is_empty(), "{args:?}: {result:?}");
    String::from_utf8(result.stderr).unwrap()
}

#[test]
fn inspect_missing_targets_use_the_same_help_as_the_requested_topic() {
    for topic in ["tokens", "ast", "modules", "symbols", "references"] {
        let help = cli(&["inspect", topic, "--help"]);
        assert!(
            help.status.success() && help.stderr.is_empty(),
            "{topic}: {help:?}"
        );
        let help = String::from_utf8(help.stdout).unwrap();
        assert!(help.starts_with(&format!("Usage: scarp inspect {topic} ")));
        assert!(usage_error(&["inspect", topic]).contains(&help), "{topic}");
    }
}

#[test]
fn inspect_option_errors_do_not_advertise_the_underlying_alias() {
    let ast = usage_error(&["inspect", "ast", "--json", "examples/hello.srp"]);
    assert!(ast.contains("unknown option \"--json\""));
    assert!(ast.contains("Usage: scarp inspect ast "));
    assert!(!ast.contains("Usage: scarp tokens "));

    let diagnostic = usage_error(&["inspect", "references", "--diagnostic-format=json"]);
    assert_eq!(diagnostic.lines().count(), 1);
    assert!(diagnostic.contains("\"schema_version\":1"));
    assert!(diagnostic.contains("\"help\":\"Usage: scarp inspect references "));
    assert!(!diagnostic.contains("Usage: scarp modules "));
}

#[test]
fn legacy_aliases_keep_their_own_help() {
    for alias in ["tokens", "modules"] {
        assert!(usage_error(&[alias]).contains(&format!("Usage: scarp {alias} ")));
    }
}
