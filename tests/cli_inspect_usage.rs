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

#[test]
fn split_and_attached_import_route_options_produce_identical_output() {
    let common = ["inspect", "modules", "--json"];
    let attached = cli(&[
        common[0],
        common[1],
        common[2],
        "--why=1",
        "examples/module_inspection.srp",
    ]);
    let separate = cli(&[
        common[0],
        common[1],
        common[2],
        "--why",
        "1",
        "examples/module_inspection.srp",
    ]);
    assert!(
        attached.status.success() && attached.stderr.is_empty(),
        "{attached:?}"
    );
    assert!(
        separate.status.success() && separate.stderr.is_empty(),
        "{separate:?}"
    );
    assert_eq!(attached.stdout, separate.stdout);
    assert!(String::from_utf8(separate.stdout)
        .unwrap()
        .contains("scarp.import-route"));
}

#[test]
fn usage_errors_preserve_json_diagnostics_after_either_route_option() {
    for route in [&["--why=0"][..], &["--why", "0"][..]] {
        let mut args = vec!["inspect", "modules"];
        args.extend_from_slice(route);
        args.extend(["--diagnostic-format=json", "--why=1", "examples/hello.srp"]);
        let diagnostic = usage_error(&args);
        assert_eq!(diagnostic.lines().count(), 1, "{diagnostic}");
        assert!(diagnostic.contains("\"schema_version\":1"), "{diagnostic}");
        assert!(
            diagnostic.contains("--why cannot be repeated"),
            "{diagnostic}"
        );
    }
}

#[test]
fn route_id_errors_keep_option_arity_and_topic_boundaries() {
    for id in ["", "x", "-1", "18446744073709551616"] {
        let error = usage_error(&["inspect", "modules", "--why", id, "examples/hello.srp"]);
        let expected = if id == "18446744073709551616" {
            "--why source ID exceeds the supported range"
        } else {
            "--why requires a decimal source ID"
        };
        assert!(error.contains(expected), "{error}");
    }
    let missing = usage_error(&["inspect", "modules", "--why", "--", "examples/hello.srp"]);
    assert!(missing.contains("--why requires a decimal source ID"));
    for prefix in [&["modules"][..], &["inspect", "ast"][..]] {
        let mut args = prefix.to_vec();
        args.extend(["--why", "0", "examples/hello.srp"]);
        let error = usage_error(&args);
        assert!(
            error.contains("--why is only available for inspect modules"),
            "{error}"
        );
    }
}

#[test]
fn diagnostic_format_for_unknown_options_is_independent_of_option_order() {
    for route in [&["check"][..], &["inspect", "ast"][..]] {
        for option in ["--diagnostic-format=json", "--diagnostic-format"] {
            let mut format = vec![option];
            if option == "--diagnostic-format" {
                format.push("json");
            }
            let mut first = route.to_vec();
            first.extend_from_slice(&format);
            first.extend(["--unknown-option", "examples/hello.srp"]);
            let expected = usage_error(&first);
            let mut last = route.to_vec();
            last.push("--unknown-option");
            last.extend(format);
            last.push("examples/hello.srp");
            let after_error = usage_error(&last);
            assert_eq!(after_error, expected, "{last:?}");
            assert_eq!(after_error.lines().count(), 1);
            assert!(after_error.starts_with("{\"schema_version\":1,"));
            assert!(after_error.contains("unknown option"));
        }
    }
}

#[test]
fn diagnostic_format_hint_stops_at_filename_separator_or_required_operand() {
    for tail in [
        &["--", "--diagnostic-format=json"][..],
        &["examples/hello.srp", "--diagnostic-format=json"][..],
        &["--max-steps", "--diagnostic-format=json"][..],
        &["--unknown=--diagnostic-format=json", "examples/hello.srp"][..],
    ] {
        let mut args = vec!["check", "--unknown-option"];
        args.extend_from_slice(tail);
        let error = usage_error(&args);
        assert!(
            error.starts_with("error: unknown option"),
            "{args:?}: {error}"
        );
    }

    let operand = usage_error(&["check", "--max-steps", "--diagnostic-format=json"]);
    assert!(operand.starts_with("error: execution limits must contain decimal digits"));
    let source_id = usage_error(&["inspect", "modules", "--why", "--diagnostic-format=json"]);
    assert!(source_id.starts_with("error: --why requires a decimal source ID"));
}
