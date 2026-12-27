use std::{
    fs,
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

fn scarp(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .output()
        .unwrap()
}

fn stderr(result: &Output) -> &str {
    std::str::from_utf8(&result.stderr).unwrap()
}

#[test]
fn help_and_guide_share_the_same_command_pages() {
    for topic in ["exec", "run", "check", "tokens", "modules"] {
        let help = scarp(&["help", topic]);
        let guide = scarp(&["guide", topic]);
        assert!(help.status.success() && guide.status.success(), "{topic}");
        assert!(help.stderr.is_empty() && guide.stderr.is_empty(), "{topic}");
        assert!(!help.stdout.is_empty());
        assert_eq!(help.stdout, guide.stdout);
    }
    let nested = scarp(&["help", "inspect", "tokens"]);
    assert!(nested.status.success(), "{}", stderr(&nested));
    assert!(std::str::from_utf8(&nested.stdout)
        .unwrap()
        .contains("inspect tokens"));
}

#[test]
fn misspelled_command_and_option_are_usage_errors_not_file_errors() {
    for (args, name) in [
        (&["exce"][..], "exec"),
        (&["--hlep"][..], "--help"),
        (&["exec", "--max-stpes"][..], "--max-steps"),
    ] {
        let result = scarp(args);
        assert_eq!(
            result.status.code(),
            Some(2),
            "{args:?}: {}",
            stderr(&result)
        );
        assert!(result.stdout.is_empty());
        assert!(
            stderr(&result).contains(&format!("did you mean '{name}'?")),
            "{}",
            stderr(&result)
        );
    }
}

#[test]
fn machine_usage_error_keeps_a_single_record_and_redacts_attached_values() {
    let result = scarp(&[
        "exec",
        "--diagnostic-format",
        "json",
        "--max-stpes=PRIVATE_VALUE",
    ]);
    assert_eq!(result.status.code(), Some(2));
    assert!(result.stdout.is_empty());
    let report = stderr(&result);
    assert_eq!(report.lines().count(), 1);
    assert!(report.starts_with("{\"schema_version\":1,"));
    assert!(report.ends_with("}\n"));
    assert!(report.contains("--max-steps"));
    assert!(!report.contains("PRIVATE_VALUE"));
    assert!(!report.contains('\u{1b}'));
    let duplicate = scarp(&[
        "exec",
        "--diagnostic-format=json",
        "--diagnostic-format",
        "json",
    ]);
    assert_eq!(duplicate.status.code(), Some(2));
    assert!(duplicate.stdout.is_empty());
    assert_eq!(stderr(&duplicate).lines().count(), 1);
    assert!(stderr(&duplicate).starts_with("{\"schema_version\":1,"));
}

#[test]
fn literal_dash_and_unicode_path_keeps_stdout_and_stderr_separate() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("scarp-alpha9-{}-{unique}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let filename = "--caf\u{e9} with spaces.srp";
    let path = dir.join(filename);
    fs::write(&path, b"print(7);\n").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .current_dir(&dir)
        .args(["exec", "--", filename])
        .output();
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
    let result = result.unwrap();
    assert!(result.status.success(), "{}", stderr(&result));
    assert_eq!(result.stdout, b"7\n");
    assert!(result.stderr.is_empty());
}

#[test]
fn source_colors_never_modify_json_or_program_streams() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "scarp-alpha9-color-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&dir).unwrap();
    let bad = dir.join("bad.srp");
    let good = dir.join("good.srp");
    fs::write(&bad, b"print(;\n").unwrap();
    fs::write(
        &good,
        b"print(7); eprint(\"error[E0004]: authored by program\");\n",
    )
    .unwrap();

    let run = |options: &[&str], fixture| {
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .arg("exec")
            .args(options)
            .arg(fixture)
            .env("NO_COLOR", "1")
            .output()
            .unwrap()
    };
    let plain = run(&["--color=never"], &bad);
    let auto = run(&["--color", "auto"], &bad);
    let disabled = run(&["--no-color"], &bad);
    let colored = run(&["--color", "always"], &bad);
    let json = run(&["--diagnostic-format=json"], &bad);
    let color_json = run(&["--color", "always", "--diagnostic-format", "json"], &bad);
    let program = run(&["--color", "always"], &good);
    let conflict = run(
        &["--color=always", "--no-color", "--diagnostic-format=json"],
        &bad,
    );
    fs::remove_file(bad).unwrap();
    fs::remove_file(good).unwrap();
    fs::remove_dir(dir).unwrap();

    assert_eq!(plain.status.code(), Some(1));
    assert_eq!(auto.stderr, plain.stderr);
    assert_eq!(disabled.stderr, plain.stderr);
    assert!(!plain.stderr.contains(&0x1b));
    assert!(
        stderr(&colored).starts_with("\x1b[1;31merror[E"),
        "{}",
        stderr(&colored)
    );
    assert_eq!(
        stderr(&colored)
            .replace("\x1b[1;31m", "")
            .replace("\x1b[0m", ""),
        stderr(&plain)
    );
    assert_eq!(color_json.status.code(), Some(1));
    assert_eq!(color_json.stderr, json.stderr);
    assert!(!color_json.stderr.contains(&0x1b));
    assert!(program.status.success());
    assert_eq!(program.stdout, b"7\n");
    assert_eq!(program.stderr, b"error[E0004]: authored by program\n");
    assert_eq!(conflict.status.code(), Some(2));
    assert!(conflict.stdout.is_empty());
    assert_eq!(stderr(&conflict).lines().count(), 1);
    assert!(stderr(&conflict).starts_with("{\"schema_version\":1,"));
}

#[test]
fn attached_limits_and_literal_input_match_split_options() {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "scarp-option-values-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir(&dir).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());
    fs::write(dir.join("--entrée.txt"), "नमस्ते\r\n").unwrap();
    fs::write(dir.join("--entry.srp"), "print(read_line());").unwrap();
    let run = |options: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .current_dir(&dir)
            .arg("exec")
            .args(options)
            .args(["--", "--entry.srp"])
            .output()
            .unwrap()
    };
    let attached = run(&[
        "--input-file=--entrée.txt",
        "--max-input-reads=1",
        "--max-prints=1",
    ]);
    let split = run(&[
        "--input-file",
        "./--entrée.txt",
        "--max-input-reads",
        "1",
        "--max-prints",
        "1",
    ]);
    assert!(
        split.status.success() && split.stderr.is_empty(),
        "{split:?}"
    );
    assert!(
        attached.status.success() && attached.stderr.is_empty(),
        "{attached:?}"
    );
    assert_eq!(attached.stdout, "नमस्ते\n".as_bytes());
    assert_eq!(attached.stdout, split.stdout);

    for options in [
        [
            "--input-file=--entrée.txt",
            "--max-input-reads=0",
            "--diagnostic-format=json",
        ],
        [
            "--input-file=--entrée.txt",
            "--max-prints=0",
            "--diagnostic-format=json",
        ],
    ] {
        let failure = run(&options);
        assert_eq!(failure.status.code(), Some(1), "{failure:?}");
        assert!(failure.stdout.is_empty(), "{failure:?}");
        assert!(
            stderr(&failure).starts_with("{\"schema_version\":1,"),
            "{failure:?}"
        );
    }
}

#[test]
fn attached_values_preserve_machine_errors_and_reject_duplicates() {
    let broken: &[(&[&str], &str)] = &[
        (
            &["--max-steps=11", "--max-steps", "12"],
            "cannot be repeated: --max-steps",
        ),
        (
            &["--max-steps="],
            "execution limits must contain decimal digits only",
        ),
        (
            &["--max-steps=PRIVATE_VALUE"],
            "execution limits must contain decimal digits only",
        ),
        (
            &["--max-steps=18446744073709551616"],
            "execution limit is too large",
        ),
        (&["--input-file="], "--input-file requires a path"),
        (
            &["--input-file=ok", "--input-file", "duplicate"],
            "--input-file cannot be repeated",
        ),
    ];
    for &(options, expected) in broken {
        let mut args = vec!["exec"];
        args.extend_from_slice(options);
        args.push("--diagnostic-format=json");
        let failure = scarp(&args);
        assert_eq!(failure.status.code(), Some(2), "{args:?}: {failure:?}");
        assert!(failure.stdout.is_empty(), "{failure:?}");
        let report = stderr(&failure);
        assert_eq!(report.lines().count(), 1, "{report:?}");
        assert!(report.starts_with("{\"schema_version\":1,"), "{report:?}");
        assert!(report.contains(expected), "{report:?}");
        assert!(!report.contains("PRIVATE_VALUE"), "{report:?}");
    }
}
