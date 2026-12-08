use std::process::Command;

fn cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn nested_inspect_usage_matches_the_selected_help_page() {
    for topic in ["tokens", "ast", "modules", "symbols", "references"] {
        let help = cli(&["inspect", topic, "--help"]);
        assert!(help.status.success());
        let help = String::from_utf8(help.stdout).unwrap();
        for options in [&[][..], &["--unknown"][..], &["one.srp", "two.srp"][..]] {
            let output = cli(&[&["inspect", topic], options].concat());
            assert_eq!(output.status.code(), Some(2));
            assert!(output.stdout.is_empty());
            let errors = String::from_utf8(output.stderr).unwrap();
            assert!(
                errors.trim_end().ends_with(help.trim_end()),
                "{topic}, {options:?}: {errors}"
            );
        }
    }
}

#[test]
fn json_usage_keeps_nested_context_instead_of_the_global_menu() {
    for topic in ["tokens", "ast", "modules", "symbols", "references"] {
        let output = cli(&["inspect", topic, "--diagnostic-format=json", "--unknown"]);
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
        let errors = String::from_utf8(output.stderr).unwrap();
        assert_eq!(errors.lines().count(), 1);
        assert!(errors.contains("\"schema_version\":1"));
        assert!(errors.contains(&format!("\"help\":\"Usage: scarp inspect {topic} ")));
    }
}
