//! End-to-end checks for the single-command Scarp execution workflow.
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Workspace(PathBuf);

impl Workspace {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "scarp-unified-exec-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn write(&self, path: &str, source: &str) {
        let path = self.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, source).unwrap();
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .current_dir(cwd)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

fn cli_with_input(cwd: &Path, args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .current_dir(cwd)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn zero_argument_exec_prioritizes_manifest_declared_entrypoint() {
    let ws = Workspace::new();
    ws.write(
        "scarp.project",
        "project \"demo\" { version: \"0.1.0\" entry: \"src/real.srp\" type: \"application\" dependencies {} }",
    );
    ws.write("src/real.srp", "print(\"manifest\");");
    ws.write("src/main.srp", "print(\"src fallback\");");
    ws.write("main.srp", "print(\"root fallback\");");

    for args in [
        vec!["exec"],
        vec!["exec", "--max-steps", "10000"],
        vec!["exec", "."],
    ] {
        let output = cli(&ws.0, &args);
        assert!(output.status.success(), "{args:?}: {output:?}");
        assert_eq!(output.stdout, b"manifest\n");
        assert!(output.stderr.is_empty());
    }

    let explicit = cli(&ws.0, &["exec", "src/main.srp"]);
    assert!(explicit.status.success(), "{explicit:?}");
    assert_eq!(explicit.stdout, b"src fallback\n");
}

#[test]
fn zero_argument_exec_supports_src_then_root_main_without_manifest() {
    let ws = Workspace::new();
    ws.write("src/main.srp", "print(\"src\");");
    ws.write("main.srp", "print(\"root\");");

    let src = cli(&ws.0, &["exec"]);
    assert!(src.status.success(), "{src:?}");
    assert_eq!(src.stdout, b"src\n");

    fs::remove_file(ws.0.join("src/main.srp")).unwrap();
    let root = cli(&ws.0, &["exec"]);
    assert!(root.status.success(), "{root:?}");
    assert_eq!(root.stdout, b"root\n");

    fs::remove_file(ws.0.join("main.srp")).unwrap();
    let missing = cli(&ws.0, &["exec"]);
    assert_eq!(missing.status.code(), Some(2), "{missing:?}");
    assert!(missing.stdout.is_empty());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("no Scarp entrypoint"));

    let json = cli(&ws.0, &["exec", "--diagnostic-format=json"]);
    assert_eq!(json.status.code(), Some(2), "{json:?}");
    assert!(String::from_utf8_lossy(&json.stderr).contains("schema_version"));
}

#[test]
fn one_exec_command_accepts_explicit_root_nested_and_dash_prefixed_files() {
    let ws = Workspace::new();
    ws.write("calculator.srp", "print(2 + 3);");
    ws.write("src/calculator.srp", "print(6 * 7);");
    ws.write("--private.srp", "print(9);");

    for (args, expected) in [
        (vec!["exec", "calculator.srp"], &b"5\n"[..]),
        (vec!["exec", "src/calculator.srp"], &b"42\n"[..]),
        (vec!["exec", "--", "--private.srp"], &b"9\n"[..]),
    ] {
        let result = cli(&ws.0, &args);
        assert!(result.status.success(), "{args:?}: {result:?}");
        assert_eq!(result.stdout, expected);
        assert!(result.stderr.is_empty());
    }

    // A custom file does not silently become the default project entrypoint.
    let missing = cli(&ws.0, &["exec"]);
    assert_eq!(missing.status.code(), Some(2), "{missing:?}");
}

#[test]
fn exec_prompts_and_reads_typed_input_without_an_interactive_flag() {
    let ws = Workspace::new();
    ws.write(
        "main.srp",
        r#"bind number: integer = input_integer("Number: "); print(number + number);"#,
    );
    let result = cli_with_input(&ws.0, &["exec"], b"21\n");
    assert!(result.status.success(), "{result:?}");
    assert_eq!(result.stdout, b"Number: 42\n");
    assert!(result.stderr.is_empty());

    // Legacy run retains explicit interactive opt-in for existing clients.
    let rejected = cli(&ws.0, &["run", "main.srp"]);
    assert_eq!(rejected.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("E0054"));
}

#[test]
fn malformed_manifest_never_falls_back_to_an_unrelated_source() {
    let ws = Workspace::new();
    ws.write("scarp.project", "this is not a valid project manifest");
    ws.write("src/main.srp", "print(\"must not execute\");");

    let failure = cli(&ws.0, &["exec"]);
    assert_eq!(failure.status.code(), Some(1), "{failure:?}");
    assert!(failure.stdout.is_empty());

    let malformed_option = cli(&ws.0, &["exec", "--max-steps"]);
    assert_eq!(
        malformed_option.status.code(),
        Some(2),
        "{malformed_option:?}"
    );
}

#[test]
fn explicit_exec_directory_reports_missing_manifest_without_running_any_fallback() {
    let ws = Workspace::new();
    ws.write("main.srp", "print(100);");
    ws.write("selected/main.srp", "print(200);");

    let result = cli(&ws.0, &["exec", "--diagnostic-format=json", "selected"]);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert!(result.stdout.is_empty());
    let stderr = String::from_utf8(result.stderr).unwrap();
    assert!(stderr.contains("\"schema_version\":1"), "{stderr}");
    assert!(stderr.contains("\"code\":null"), "{stderr}");
    assert!(
        stderr.contains("could not open scarp.project or Scarp.project"),
        "{stderr}"
    );
    let legacy = cli(&ws.0, &["run", "selected"]);
    assert_eq!(legacy.status.code(), Some(1), "{legacy:?}");
    assert!(String::from_utf8(legacy.stderr)
        .unwrap()
        .contains("could not read"));
}

#[test]
fn option_errors_are_reported_before_target_resolution_with_exec_help() {
    let ws = Workspace::new();
    ws.write("scarp.project", "not a manifest");
    ws.write("src/main.srp", "print(100);");
    ws.write("1/scarp.project", "also not a manifest");
    for (args, expected) in [
        (vec!["--max-steps"], "expected a decimal execution limit"),
        (
            vec!["--max-steps", "1", "--max-steps", "1"],
            "execution limit options cannot be repeated",
        ),
        (
            vec!["--interactive", "--interactive"],
            "--interactive cannot be repeated",
        ),
        (vec!["--input-file", "--"], "--input-file requires a path"),
        (
            vec!["--max-steps", "one"],
            "execution limits must contain decimal digits only",
        ),
        (
            vec!["--", "1", "extra"],
            "expected a command and a file path",
        ),
    ] {
        let mut command = vec!["exec", "--diagnostic-format=json"];
        command.extend(args);
        let result = cli(&ws.0, &command);
        assert_eq!(result.status.code(), Some(2), "{command:?}: {result:?}");
        assert!(result.stdout.is_empty());
        let stderr = String::from_utf8(result.stderr).unwrap();
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
        assert!(stderr.contains("\"code\":null"), "{stderr}");
        assert!(stderr.contains(expected), "{stderr}");
        assert!(stderr.contains("Usage: scarp exec"), "{stderr}");
    }
}

#[test]
fn option_separator_does_not_reinterpret_native_target_names() {
    let ws = Workspace::new();
    ws.write("--interactive", "print(19);");
    ws.write("--diagnostic-format=json", "print(23);");
    ws.write("--project/scarp.project",
        "project \"demo\" { version: \"0.1.0\" entry: \"custom.srp\" type: \"application\" dependencies {} }");
    ws.write("--project/custom.srp", "print(29);");
    for (args, stdout) in [
        (vec!["exec", "--", "--interactive"], &b"19\n"[..]),
        (vec!["exec", "--", "--diagnostic-format=json"], &b"23\n"[..]),
        (vec!["exec", "--", "--project"], &b"29\n"[..]),
        (vec!["run", "--", "--project"], &b"29\n"[..]),
        (vec!["launch", "--", "--project"], &b"29\n"[..]),
    ] {
        let result = cli(&ws.0, &args);
        assert!(result.status.success(), "{args:?}: {result:?}");
        assert_eq!(result.stdout, stdout);
        assert!(result.stderr.is_empty());
    }
    fs::remove_file(ws.0.join("--diagnostic-format=json")).unwrap();
    let result = cli(&ws.0, &["exec", "--", "--diagnostic-format=json"]);
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8(result.stderr)
        .unwrap()
        .starts_with("error[E0038]"));
}

#[test]
fn project_execution_preserves_cwd_relative_input_and_quota() {
    let ws = Workspace::new();
    ws.write("project/scarp.project",
        "project \"demo\" { version: \"0.1.0\" entry: \"main.srp\" type: \"application\" dependencies {} }");
    ws.write("project/main.srp", "print(input_integer(\"N: \") * 2);");
    ws.write("project/data.txt", "99\n");
    ws.write("data.txt", "21\r\n");

    for command in ["exec", "launch", "run"] {
        let result = cli(
            &ws.0,
            &[
                command,
                "--interactive",
                "--input-file",
                "data.txt",
                "--max-input-line-bytes",
                "4",
                "project",
            ],
        );
        assert!(result.status.success(), "{command}: {result:?}");
        assert_eq!(result.stdout, b"N: 42\n");
        assert!(result.stderr.is_empty());
    }
    let result = cli(
        &ws.0,
        &[
            "exec",
            "--input-file",
            "data.txt",
            "--max-input-line-bytes",
            "3",
            "project",
        ],
    );
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert_eq!(result.stdout, b"N: ");
    assert!(String::from_utf8(result.stderr).unwrap().contains("quota"));
}

#[test]
fn default_discovery_does_not_walk_up_to_a_parent_project() {
    let ws = Workspace::new();
    ws.write("scarp.project",
        "project \"demo\" { version: \"0.1.0\" entry: \"main.srp\" type: \"application\" dependencies {} }");
    ws.write("main.srp", "print(73);");
    ws.write("child/not-an-entry.srp", "print(59);");
    let result = cli(&ws.0.join("child"), &["exec", "--max-steps", "10000", "--"]);
    assert_eq!(result.status.code(), Some(2), "{result:?}");
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8(result.stderr)
        .unwrap()
        .contains("no Scarp entrypoint"));
}

#[test]
fn invalid_preferred_implicit_entry_does_not_execute_another_source() {
    let ws = Workspace::new();
    ws.write("main.srp", "print(\"root\");");
    fs::create_dir_all(ws.0.join("src/main.srp")).unwrap();

    let bad = cli(&ws.0, &["exec"]);
    assert_eq!(bad.status.code(), Some(1), "{bad:?}");
    assert!(bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("src/main.srp must be a regular file"));

    let json = cli(&ws.0, &["exec", "--diagnostic-format=json"]);
    assert_eq!(json.status.code(), Some(1), "{json:?}");
    assert!(json.stdout.is_empty());
    assert!(json.stderr.starts_with(b"{\"schema_version\":1,"));
    assert_eq!(String::from_utf8_lossy(&json.stderr).lines().count(), 1);

    let explicit = cli(&ws.0, &["exec", "main.srp"]);
    assert!(explicit.status.success(), "{explicit:?}");
    assert_eq!(explicit.stdout, b"root\n");

    // A real manifest still determines the entry before a standalone check.
    ws.write(
        "scarp.project",
        "project \"demo\" { version: \"0.1.0\" entry: \"main.srp\" type: \"application\" }",
    );
    let project = cli(&ws.0, &["exec"]);
    assert!(project.status.success(), "{project:?}");
    assert_eq!(project.stdout, b"root\n");
}

#[cfg(unix)]
#[test]
fn implicit_entry_accepts_a_file_symlink_but_not_a_dangling_one() {
    use std::os::unix::fs::symlink;

    let ws = Workspace::new();
    ws.write("src/entry.srp", "print(\"linked\");");
    ws.write("main.srp", "print(\"root\");");
    symlink("entry.srp", ws.0.join("src/main.srp")).unwrap();

    let linked = cli(&ws.0, &["exec"]);
    assert!(linked.status.success(), "{linked:?}");
    assert_eq!(linked.stdout, b"linked\n");

    fs::remove_file(ws.0.join("src/entry.srp")).unwrap();
    let dangling = cli(&ws.0, &["exec", "--max-steps", "10000"]);
    assert_eq!(dangling.status.code(), Some(1), "{dangling:?}");
    assert!(dangling.stdout.is_empty());
    assert!(String::from_utf8_lossy(&dangling.stderr).contains("could not resolve src/main.srp"));

    fs::remove_file(ws.0.join("src/main.srp")).unwrap();
    let fallback = cli(&ws.0, &["exec"]);
    assert!(fallback.status.success(), "{fallback:?}");
    assert_eq!(fallback.stdout, b"root\n");
}

#[test]
fn manifest_invocations_share_the_project_root_for_module_imports() {
    let ws = Workspace::new();
    ws.write(
        "scarp.project",
        r#"project "shared" { version: "0.1.0" entry: "src/app/main.srp" type: "application" dependencies {} }"#,
    );
    ws.write(
        "src/app/main.srp",
        "import \"../../shared/lib.srp\" as lib; print(lib.answer());",
    );
    ws.write(
        "shared/lib.srp",
        "pub pure funcra answer()->integer {return 42;}",
    );

    for args in [vec!["exec"], vec!["run", "."], vec!["launch", "."]] {
        let output = cli(&ws.0, &args);
        assert!(output.status.success(), "{args:?}: {output:?}");
        assert_eq!(output.stdout, b"42\n");
        assert!(output.stderr.is_empty());
    }
    let verify = cli(&ws.0, &["verify", "."]);
    assert!(verify.status.success(), "{verify:?}");
    assert!(verify.stdout.is_empty() && verify.stderr.is_empty());
    for topic in ["modules", "symbols", "references"] {
        let inspected = cli(&ws.0, &["inspect", topic, "--json", "."]);
        assert!(inspected.status.success(), "{topic}: {inspected:?}");
        assert!(inspected.stderr.is_empty());
        let json = std::str::from_utf8(&inspected.stdout).unwrap();
        assert!(json.contains("lib.srp"), "{topic}: {json}");
    }

    // A direct source-file invocation does not adopt an ambient project.
    let explicit = cli(
        &ws.0,
        &["exec", "--diagnostic-format=json", "src/app/main.srp"],
    );
    assert_eq!(explicit.status.code(), Some(1));
    assert!(explicit.stdout.is_empty());
    assert!(std::str::from_utf8(&explicit.stderr)
        .unwrap()
        .contains("escapes the trusted source root"));

    // Parent components may cross directories inside the project, never beyond it.
    ws.write(
        "src/app/main.srp",
        "import \"../../../outside.srp\" as outside;",
    );
    let escaped = cli(&ws.0, &["exec", "--diagnostic-format=json"]);
    assert_eq!(escaped.status.code(), Some(1));
    assert!(escaped.stdout.is_empty());
    assert!(std::str::from_utf8(&escaped.stderr)
        .unwrap()
        .contains("escapes the trusted source root"));
}

#[cfg(unix)]
#[test]
fn manifest_imports_canonicalize_symlinks_without_trusting_outside_targets() {
    use std::os::unix::fs::symlink;

    let project = Workspace::new();
    let outside = Workspace::new();
    outside.write("lib.srp", "pub pure funcra answer()->integer {return 99;}");
    project.write(
        "scarp.project",
        r#"project "links" { version: "0.1.0" entry: "src/start.srp" type: "application" dependencies {} }"#,
    );
    project.write(
        "src/main.srp",
        "import \"../lib.srp\" as lib; print(lib.answer());",
    );
    project.write(
        "shared/lib.srp",
        "pub pure funcra answer()->integer {return 42;}",
    );
    symlink("main.srp", project.0.join("src/start.srp")).unwrap();
    symlink("shared/lib.srp", project.0.join("lib.srp")).unwrap();

    let output = cli(&project.0, &["exec", "."]);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"42\n");
    assert!(output.stderr.is_empty());

    fs::remove_file(project.0.join("lib.srp")).unwrap();
    symlink(outside.0.join("lib.srp"), project.0.join("lib.srp")).unwrap();
    let escaped = cli(&project.0, &["verify", "--diagnostic-format=json", "."]);
    assert_eq!(escaped.status.code(), Some(1));
    assert!(escaped.stdout.is_empty());
    let stderr = std::str::from_utf8(&escaped.stderr).unwrap();
    assert!(
        stderr.contains("canonical module path escapes the trusted source root"),
        "{stderr}"
    );
    assert!(!stderr.contains(outside.0.to_str().unwrap()), "{stderr}");
}
