use std::{
    fs,
    path::Path,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .output()
        .expect("Scarp CLI must start")
}

fn with_file(args: &[&str], file: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .arg(file)
        .output()
        .expect("Scarp CLI must start")
}

#[test]
fn inspect_ast_outputs_the_actual_parser_tree_without_executing() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("hello.srp");
    let source = fs::read_to_string(&path).unwrap();
    let parsed = scarp::parse(&source).unwrap();
    let output = with_file(&["inspect", "ast"], &path);
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty());
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        format!("{parsed:#?}\n")
    );
}

#[test]
fn inspect_ast_reads_only_entry_source_and_does_not_run_program() {
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let folder =
        std::env::temp_dir().join(format!("scarp-inspect-ast-{}-{id}", std::process::id()));
    fs::create_dir(&folder).unwrap();
    let file = folder.join("AST नमस्ते.srp");
    // Missing import would make verify fail; runtime arithmetic would fail
    // during execution. The frontend AST parser deliberately does neither.
    fs::write(&file, "import \"missing.srp\" as missing; print(1 / 0);").unwrap();
    let output = with_file(&["inspect", "ast"], &file);
    let verified = with_file(&["verify"], &file);
    let _ = fs::remove_dir_all(folder);
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty());
    let result = String::from_utf8(output.stdout).unwrap();
    assert!(result.contains("Import"), "{result}");
    assert!(
        result.contains("Println") || result.contains("Output"),
        "{result}"
    );
    assert_eq!(verified.status.code(), Some(1), "{verified:?}");
}

#[test]
fn inspect_ast_rejects_unavailable_success_json_and_top_level_alias() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("hello.srp");
    for args in [
        vec!["inspect", "ast", "--json"],
        vec!["inspect", "ast", "--max-steps", "1"],
        vec!["inspect", "ast", "--bogus"],
        vec!["ast"],
    ] {
        let output = with_file(&args, &path);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {output:?}");
        assert!(output.stdout.is_empty(), "{args:?}: {output:?}");
        assert!(!output.stderr.is_empty(), "{args:?}");
    }
    for args in [
        vec!["guide", "inspect", "ast"],
        vec!["inspect", "ast", "--help"],
        vec!["inspect", "ast", "-h"],
    ] {
        let output = cli(&args);
        assert!(output.status.success(), "{args:?}: {output:?}");
        assert!(output.stderr.is_empty());
        assert!(String::from_utf8_lossy(&output.stdout).contains("Usage: scarp inspect ast"));
    }
}

#[test]
fn inspect_ast_preserves_structured_parser_diagnostics() {
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let folder =
        std::env::temp_dir().join(format!("scarp-inspect-error-{}-{id}", std::process::id()));
    fs::create_dir(&folder).unwrap();
    let file = folder.join("invalid space.srp");
    fs::write(&file, "print(1 + );").unwrap();
    let output = with_file(&["inspect", "ast", "--diagnostic-format=json"], &file);
    let text_error = with_file(&["inspect", "ast"], &file);
    let _ = fs::remove_dir_all(folder);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty());
    let diagnostic = String::from_utf8(output.stderr).unwrap();
    assert!(diagnostic.contains("\"schema_version\":1"), "{diagnostic}");
    assert!(
        diagnostic.contains("\"severity\":\"error\""),
        "{diagnostic}"
    );
    assert_eq!(text_error.status.code(), Some(1), "{text_error:?}");
    assert!(text_error.stdout.is_empty());
    assert!(!text_error.stderr.is_empty());
}

#[test]
fn inspect_ast_accepts_explicit_separator_for_dash_leading_filename() {
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let folder = std::env::temp_dir().join(format!(
        "scarp-inspect-separator-{}-{id}",
        std::process::id()
    ));
    fs::create_dir(&folder).unwrap();
    fs::write(folder.join("-source.srp"), "print(12);").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(["inspect", "ast", "--", "-source.srp"])
        .current_dir(&folder)
        .output()
        .unwrap();
    let _ = fs::remove_dir_all(folder);
    assert!(output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("Program"),
        "{output:?}"
    );
    assert!(output.stderr.is_empty());
}

struct ProjectFixture(std::path::PathBuf);

impl ProjectFixture {
    fn new() -> Self {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "scarp inspect project नमस्ते {}-{id}",
            std::process::id()
        ));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("src")).unwrap();
        Self(root)
    }
}

impl Drop for ProjectFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn frontend_inspects_manifest_entry_without_loading_imports_or_running() {
    for (filename, manifest) in [
        (
            "scarp.project",
            r#"project "editor" { version: "1.2.3" entry: "src/entry.srp" type: "application" }"#,
        ),
        (
            "Scarp.project",
            "scarp-project: 1\nname: editor\nentry: src/entry.srp\n",
        ),
    ] {
        let root = ProjectFixture::new();
        fs::write(root.0.join(filename), manifest).unwrap();
        let entry = root.0.join("src/entry.srp");
        fs::write(
            &entry,
            "// Unicode नमस्ते\nimport \"missing.srp\" as missing; print(1 / 0);",
        )
        .unwrap();
        fs::write(root.0.join("src/main.srp"), "print(999);").unwrap();
        for topic in ["tokens", "ast"] {
            let project = with_file(&["inspect", topic, "--"], &root.0);
            let direct = with_file(&["inspect", topic, "--"], &entry);
            assert!(
                project.status.success(),
                "{filename} / {topic}: {project:?}"
            );
            assert!(direct.status.success(), "{direct:?}");
            assert!(project.stderr.is_empty() && direct.stderr.is_empty());
            assert_eq!(project.stdout, direct.stdout);
            assert!(String::from_utf8_lossy(&project.stdout).contains("missing.srp"));
        }
        assert_eq!(with_file(&["verify"], &root.0).status.code(), Some(1));
        assert_eq!(with_file(&["tokens"], &root.0).status.code(), Some(1));

        // Once the file itself is invalid, the diagnostics remain the same.
        fs::write(&entry, "print(@);").unwrap();
        let entry = fs::canonicalize(entry).unwrap();
        for topic in ["tokens", "ast"] {
            let args = ["inspect", topic, "--diagnostic-format=json"];
            let project = with_file(&args, &root.0);
            let direct = with_file(&args, &entry);
            assert_eq!(project.status.code(), Some(1));
            assert!(project.stdout.is_empty());
            assert!(project.stderr.starts_with(b"{\"schema_version\":1,"));
            assert_eq!(project.stderr, direct.stderr);
        }
    }
}

#[test]
fn frontend_reports_manifest_errors_without_trying_default_source() {
    let root = ProjectFixture::new();
    fs::write(root.0.join("src/main.srp"), "print(999);").unwrap();
    fs::write(root.0.join("scarp.project"), r#"project "broken" {"#).unwrap();
    for topic in ["tokens", "ast"] {
        let result = with_file(&["inspect", topic, "--diagnostic-format=json"], &root.0);
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        let stderr = String::from_utf8(result.stderr).unwrap();
        assert!(stderr.starts_with("{\"schema_version\":1,"));
        assert_eq!(stderr.lines().count(), 1);
        assert!(stderr.contains("missing closing project brace"), "{stderr}");
    }
}

#[cfg(unix)]
#[test]
fn frontend_manifest_entry_symlinks_must_resolve_inside_project() {
    use std::os::unix::fs::symlink;

    let root = ProjectFixture::new();
    let outside = ProjectFixture::new();
    let manifest =
        r#"project "editor" { version: "1.2.3" entry: "src/entry.srp" type: "application" }"#;
    fs::write(root.0.join("scarp.project"), manifest).unwrap();
    fs::write(root.0.join("src/inside.srp"), "print(3);").unwrap();
    fs::write(outside.0.join("escape.srp"), "print(999);").unwrap();
    let entry = root.0.join("src/entry.srp");
    symlink("inside.srp", &entry).unwrap();
    for topic in ["tokens", "ast"] {
        assert!(with_file(&["inspect", topic], &root.0).status.success());
    }
    fs::remove_file(&entry).unwrap();
    symlink(outside.0.join("escape.srp"), &entry).unwrap();
    for topic in ["tokens", "ast"] {
        let result = with_file(&["inspect", topic, "--diagnostic-format=json"], &root.0);
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        let stderr = String::from_utf8(result.stderr).unwrap();
        assert!(
            stderr.contains("project entry resolves outside the project directory"),
            "{stderr}"
        );
    }
}
