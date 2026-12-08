use std::{
    fs,
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "scarp-input-file-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn explicit_input_file_overrides_stdin_and_preserves_unicode() {
    let fixture = Fixture::new();
    let source = fixture.file("app with space.srp", b"print(read_line());");
    let input = fixture.file("input with space.txt", "नमस्ते 🌍\r\n".as_bytes());
    for command in ["exec", "run"] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_scarp"))
            .arg(command)
            .arg("--input-file")
            .arg(&input)
            .arg(&source)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"wrong\n").ok();
        let result = child.wait_with_output().unwrap();
        assert!(result.status.success(), "{result:?}");
        assert_eq!(result.stdout, "नमस्ते 🌍\n".as_bytes());
        assert!(result.stderr.is_empty());
    }
}

#[test]
fn file_errors_and_runtime_limits_produce_no_program_output() {
    let fixture = Fixture::new();
    let source = fixture.file("app.srp", b"print(\"before\"); print(read_line());");
    let invalid = fixture.file("invalid.txt", b"\xff\n");
    let valid = fixture.file("valid.txt", b"text\n");
    let missing = fixture.0.join("missing.txt");
    for (path, flag, expected, status) in [
        (&invalid, None, "E0056", 1),
        (&valid, Some("--max-input-reads"), "E0058", 1),
        (&missing, None, "could not open input file", 1),
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_scarp"));
        command.arg("exec").arg("--input-file").arg(path);
        if let Some(flag) = flag {
            command.arg(flag).arg("0");
        }
        let result = command.arg(&source).output().unwrap();
        assert_eq!(result.status.code(), Some(status));
        assert!(result.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&result.stderr).contains(expected),
            "{result:?}"
        );
    }

    let result = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(["exec", "--diagnostic-format=json", "--input-file"])
        .arg(&missing)
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("could not open input file"));
}

#[test]
fn static_commands_duplicates_and_missing_paths_reject_input_file() {
    let fixture = Fixture::new();
    let source = fixture.file("app.srp", b"print(read_line());");
    let input = fixture.file("input.txt", b"text\n");
    for args in [
        vec!["verify", "--input-file", "input.txt"],
        vec!["check", "--input-file", "input.txt"],
        vec!["exec", "--input-file"],
        vec![
            "exec",
            "--input-file",
            "input.txt",
            "--input-file",
            "again.txt",
        ],
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_scarp"))
            .args(args)
            .arg(&source)
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(2), "{result:?}");
    }
    let result = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("exec")
        .arg("--input-file")
        .arg(&input)
        .arg(&source)
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    assert_eq!(result.stdout, b"text\n");
}

#[test]
fn project_execution_accepts_the_same_explicit_input_file() {
    let fixture = Fixture::new();
    let project = fixture.0.join("project");
    fs::create_dir_all(project.join("src")).unwrap();
    fs::write(
        project.join("scarp.project"),
        "project \"input-demo\" { version: \"0.1.0\" entry: \"src/main.srp\" type: \"application\" dependencies {} }",
    )
    .unwrap();
    fs::write(project.join("src/main.srp"), "print(read_line());").unwrap();
    let input = fixture.file("project-data.txt", b"project input\n");
    for verb in ["run", "launch"] {
        let result = Command::new(env!("CARGO_BIN_EXE_scarp"))
            .arg(verb)
            .arg("--input-file")
            .arg(&input)
            .arg(&project)
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        assert_eq!(result.stdout, b"project input\n");
        assert!(result.stderr.is_empty());
    }
}

#[test]
fn explicitly_selected_directory_is_rejected_even_when_the_program_never_reads() {
    let fixture = Fixture::new();
    let project = fixture.0.join("project नमस्ते");
    fs::create_dir_all(project.join("src")).unwrap();
    fs::write(
        project.join("scarp.project"),
        "project \"input-selection\" { version: \"0.1.0\" entry: \"src/main.srp\" type: \"application\" }",
    ).unwrap();
    let source = project.join("src/main.srp");
    let directory = fixture.0.join("not input 🌍");
    fs::create_dir(&directory).unwrap();
    for source_text in [
        "print(\"must not run\");",
        "print(\"must not run\"); print(read_line());",
    ] {
        fs::write(&source, source_text).unwrap();
        for (verb, target) in [
            ("exec", &source),
            ("run", &source),
            ("exec", &project),
            ("launch", &project),
        ] {
            for mode in ["text", "json"] {
                // Interactive would make flushes visible once evaluation starts.
                let interactive = Command::new(env!("CARGO_BIN_EXE_scarp"))
                    .arg(verb)
                    .arg("--interactive")
                    .arg(format!("--diagnostic-format={mode}"))
                    .arg("--input-file")
                    .arg(&directory)
                    .arg(target)
                    .output()
                    .unwrap();
                assert_eq!(
                    interactive.status.code(),
                    Some(1),
                    "{verb}, {mode}: {interactive:?}"
                );
                assert!(interactive.stdout.is_empty(), "{interactive:?}");
                let stderr = std::str::from_utf8(&interactive.stderr).unwrap();
                assert!(stderr.contains("could not open input file"), "{stderr}");
                assert!(stderr.contains("not a regular file"), "{stderr}");
                assert!(stderr.contains("not input 🌍"), "{stderr}");
                if mode == "json" {
                    assert!(stderr.starts_with(
                        "{\"schema_version\":1,\"severity\":\"error\",\"code\":null,"
                    ));
                    assert!(
                        stderr.contains("\"primary\":null,\"related\":[]"),
                        "{stderr}"
                    );
                    assert_eq!(stderr.lines().count(), 1);
                }
            }
        }
    }
}

#[test]
fn invalid_input_file_does_not_change_static_source_diagnostic_precedence() {
    let fixture = Fixture::new();
    let source = fixture.file("invalid-source.srp", b"print(@);");
    let result = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(["exec", "--diagnostic-format=json", "--input-file"])
        .arg(&fixture.0)
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    let stderr = std::str::from_utf8(&result.stderr).unwrap();
    assert!(stderr.contains("\"code\":\"E0001\""), "{stderr}");
    assert!(!stderr.contains("could not open input file"), "{stderr}");
}

#[cfg(unix)]
#[test]
fn links_to_regular_input_files_keep_working_but_directory_aliases_fail() {
    use std::os::unix::fs::symlink;
    let fixture = Fixture::new();
    let source = fixture.file("app.srp", b"print(read_line());");
    fixture.file("content.txt", "वास्तविक 🌏\r\n".as_bytes());
    let file_alias = fixture.0.join("alias.txt");
    let directory_alias = fixture.0.join("directory-alias.txt");
    symlink("content.txt", &file_alias).unwrap();
    symlink(".", &directory_alias).unwrap();

    let run = |input: &PathBuf| {
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .args(["exec", "--input-file"])
            .arg(input)
            .arg(&source)
            .stdin(Stdio::null())
            .output()
            .unwrap()
    };
    let valid = run(&file_alias);
    assert!(valid.status.success(), "{valid:?}");
    assert_eq!(valid.stdout, "वास्तविक 🌏\n".as_bytes());
    assert!(valid.stderr.is_empty());

    let invalid = run(&directory_alias);
    assert_eq!(invalid.status.code(), Some(1), "{invalid:?}");
    assert!(invalid.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&invalid.stderr).contains("not a regular file"),
        "{invalid:?}"
    );
}
