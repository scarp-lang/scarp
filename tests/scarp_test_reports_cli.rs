//! End-to-end contracts for machine-readable test reports and discovery.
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
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("scarp-test-report-cli-{}-{n}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn child(&self, label: &str) -> PathBuf {
        self.0.join(label)
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(args: &[&str], directory: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .current_dir(directory)
        .output()
        .unwrap()
}

fn project(workspace: &Workspace, label: &str) -> PathBuf {
    let project = workspace.child(label);
    let output = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("init")
        .arg(&project)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    project
}

#[test]
fn machine_report_has_sorted_results_with_bounded_failure_details() {
    let ws = Workspace::new();
    let root = project(&ws, "structured");
    fs::write(root.join("tests/c.srp"), "print(1 / 0);").unwrap();
    fs::write(root.join("tests/a.srp"), "print(42);").unwrap();
    fs::write(root.join("tests/b.srp"), "print(missing_name);").unwrap();
    let result = cli(&["test", "--json"], &root);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert!(result.stderr.is_empty(), "{result:?}");
    let text = String::from_utf8(result.stdout).unwrap();
    assert!(
        text.starts_with(
            "{\"schema_version\":1,\"mode\":\"run\",\"discovered\":3,\"passed\":1,\"failed\":2,\"tests\":["
        ),
        "{text}"
    );
    let a = text.find("\"path\":\"tests/a.srp\"").unwrap();
    let b = text.find("\"path\":\"tests/b.srp\"").unwrap();
    let c = text.find("\"path\":\"tests/c.srp\"").unwrap();
    assert!(a < b && b < c, "{text}");
    assert!(text.contains("\"status\":\"passed\""));
    assert_eq!(text.matches("\"status\":\"failed\"").count(), 2);
    assert!(text.contains("\"error\":"));
    assert!(!text.contains("42\n"));
    assert!(text.ends_with("]}\n"), "{text}");
}

#[test]
#[cfg(unix)]
fn schema_two_keeps_every_failure_inside_the_studio_capture_budget() {
    let ws = Workspace::new();
    let root = project(&ws, "budgeted-report");
    let lib_parent = format!("src/{}/{}", "d".repeat(180), "e".repeat(180));
    fs::create_dir_all(root.join(&lib_parent)).unwrap();
    fs::write(
        root.join(&lib_parent).join("library.srp"),
        r#"pub pure funcra depth(n: integer) -> integer {
            if n == 0 { assert(false, "deep failure"); return 0; }
            return 1 + depth(n - 1);
        }"#,
    )
    .unwrap();
    for index in 0..64 {
        fs::write(
            root.join(format!("tests/test-{index:02}.srp")),
            format!("import \"../{lib_parent}/library.srp\" as lib;\nprint(lib.depth(18));\n"),
        )
        .unwrap();
    }

    let report = cli(&["test", "--json=v2"], &root);
    assert_eq!(report.status.code(), Some(1), "{report:?}");
    assert!(report.stderr.is_empty());
    assert!(report.stdout.len() <= 256 * 1024, "{}", report.stdout.len());
    let text = std::str::from_utf8(&report.stdout).unwrap();
    assert!(text.starts_with(
        "{\"schema_version\":2,\"mode\":\"run\",\"discovered\":64,\"passed\":0,\"failed\":64,\"tests\":["
    ));
    assert_eq!(text.matches("\"status\":\"failed\"").count(), 64);
    assert_eq!(text.matches("\"phase\":\"runtime\"").count(), 64);
    assert_eq!(text.matches("\"code\":\"E0065\"").count(), 64);
    assert_eq!(text.matches("/library.srp").count(), 64);
    assert!(text.ends_with("]}\n"));
    for index in 0..64 {
        assert!(text.contains(&format!("\"path\":\"tests/test-{index:02}.srp\"")));
    }

    // The same failure retains rich call notes in a selected, small report.
    let one = cli(&["test", "--json=v2", "--filter", "test-42.srp"], &root);
    assert_eq!(one.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&one.stdout).contains("\"related\":[{"));
}

#[test]
fn v2_report_classifies_failures_and_keeps_unicode_source_coordinates() {
    let ws = Workspace::new();
    let root = project(&ws, "structured हिंदी");
    let statement = r#"assert(false, "line\nnext");"#;
    let line_prefix = "print(\"नमस्ते\"); ";
    let source = format!("// heading\r\n{line_prefix}{statement}\r\n");
    fs::write(root.join("tests/a हिंदी.srp"), &source).unwrap();
    fs::write(root.join("tests/b.srp"), "print(missing_name);\n").unwrap();
    fs::create_dir(root.join("tests/b.stdin")).unwrap();
    fs::write(root.join("tests/c.srp"), "assert(true);\n").unwrap();
    fs::create_dir(root.join("tests/c.stdin")).unwrap();
    fs::write(root.join("tests/d.srp"), "print(\"separate output\");\n").unwrap();

    let args = ["test", "--json=v2", "--require-tests"];
    let result = cli(&args, &root);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert!(result.stderr.is_empty(), "{result:?}");
    assert_eq!(result.stdout, cli(&args, &root).stdout);
    let text = String::from_utf8(result.stdout).unwrap();
    assert!(
        text.starts_with(
            "{\"schema_version\":2,\"mode\":\"run\",\"discovered\":4,\"passed\":1,\"failed\":3,"
        ),
        "{text}"
    );
    assert_eq!(text.lines().count(), 1);
    assert!(!text.contains("separate output") && !text.contains("नमस्ते"));
    assert!(!text.contains("\"error\":"));
    assert!(text.contains("\"path\":\"tests/a हिंदी.srp\",\"status\":\"failed\",\"phase\":\"runtime\",\"diagnostic\":{\"schema_version\":1,\"severity\":\"error\",\"code\":\"E0065\""), "{text}");
    assert!(text.contains(r#"line\\nnext"#), "{text}");
    let start = source.find(statement).unwrap();
    let column = line_prefix.chars().count() + 1;
    assert!(text.contains(&format!(
        "\"primary\":{{\"path\":\"tests/a हिंदी.srp\",\"span\":[{start},{}],\"start\":{{\"line\":2,\"column\":{column}}}",
        start + statement.len(),
    )), "{text}");
    assert!(text.contains("\"path\":\"tests/b.srp\",\"status\":\"failed\",\"phase\":\"compile\""));
    assert!(text.contains("\"code\":\"E0010\""));
    assert!(text.contains("\"path\":\"tests/c.srp\",\"status\":\"failed\",\"phase\":\"fixture\",\"diagnostic\":{\"schema_version\":1,\"severity\":\"error\",\"code\":null"));
    assert!(text.contains("\"primary\":null,\"related\":[],\"help\":null"));
    assert!(text.ends_with("{\"path\":\"tests/d.srp\",\"status\":\"passed\"}]}\n"));
}

#[test]
fn v2_report_keeps_imported_primary_and_related_locations_project_relative() {
    let ws = Workspace::new();
    let root = project(&ws, "import notes");
    fs::write(
        root.join("tests/cycle.srp"),
        "import \"../src/one.srp\" as one;\n",
    )
    .unwrap();
    fs::write(root.join("src/one.srp"), "import \"two.srp\" as two;\n").unwrap();
    fs::write(root.join("src/two.srp"), "import \"one.srp\" as one;\n").unwrap();
    let result = cli(&["test", "--json=v2"], &root);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert!(result.stderr.is_empty());
    let text = String::from_utf8(result.stdout).unwrap();
    assert!(
        text.contains("\"primary\":{\"path\":\"src/two.srp\""),
        "{text}"
    );
    assert!(text.contains(r#""related":[{"message":"import \"two.srp\" as \"two\" continues the cycle","location":{"path":"src/one.srp""#), "{text}");
    assert!(
        text.contains(r#"circular import reaches \"src/one.srp\""#),
        "{text}"
    );
    assert!(!text.contains("import notes"), "{text}");
}

#[test]
fn v2_report_uses_contained_paths_for_source_loading_failures() {
    let ws = Workspace::new();
    let root = project(&ws, "PRIVATE working directory");
    fs::write(
        root.join("tests/missing.srp"),
        "import \"../src/लापता.srp\" as missing;",
    )
    .unwrap();
    fs::write(
        root.join("tests/outside.srp"),
        "import \"../../outside.srp\" as outside;",
    )
    .unwrap();
    fs::write(ws.child("outside.srp"), "print(\"outside source\");").unwrap();

    let result = cli(&["test", "--json=v2"], &root);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert!(result.stderr.is_empty());
    let text = String::from_utf8(result.stdout).unwrap();
    assert_eq!(text.matches("\"phase\":\"compile\"").count(), 2, "{text}");
    assert!(text.contains("could not read 'src/लापता.srp'"), "{text}");
    assert!(text.contains("\"code\":\"E0043\""), "{text}");
    assert!(!text.contains("PRIVATE working directory"), "{text}");
    assert!(!text.contains("outside source"), "{text}");
}

#[test]
fn v2_report_uses_relative_qualified_names_in_linked_diagnostics() {
    let ws = Workspace::new();
    let root = project(&ws, "PRIVATE working directory");
    fs::write(
        root.join("src/लाइब्रेरी.srp"),
        "pub pure funcra broken() -> integer { return 1 / 0; }",
    )
    .unwrap();
    fs::write(
        root.join("tests/runtime.srp"),
        "import \"../src/लाइब्रेरी.srp\" as lib; print(lib.broken());",
    )
    .unwrap();
    fs::write(
        root.join("src/incomplete.srp"),
        "pub pure funcra incomplete() -> integer {}",
    )
    .unwrap();
    fs::write(
        root.join("tests/compile.srp"),
        "import \"../src/incomplete.srp\" as lib;",
    )
    .unwrap();

    let result = cli(&["test", "--json=v2"], &root);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert!(result.stderr.is_empty());
    let text = String::from_utf8(result.stdout).unwrap();
    assert!(text.contains("src/incomplete.srp::incomplete"), "{text}");
    assert!(
        text.contains("called funcra src/लाइब्रेरी.srp::broken here"),
        "{text}"
    );
    assert!(
        text.contains("\"primary\":{\"path\":\"src/लाइब्रेरी.srp\""),
        "{text}"
    );
    assert!(!text.contains("PRIVATE working directory"), "{text}");
}

#[test]
fn v2_report_caps_diagnostic_messages_without_losing_code_or_location() {
    let ws = Workspace::new();
    let root = project(&ws, "bounded");
    let name = "z".repeat(8000);
    fs::write(root.join("tests/bounded.srp"), format!("print({name});")).unwrap();
    let result = cli(&["test", "--json=v2"], &root);
    assert_eq!(result.status.code(), Some(1), "{result:?}");
    assert!(result.stderr.is_empty());
    let text = String::from_utf8(result.stdout).unwrap();
    assert!(text.len() < 2400, "{}", text.len());
    assert!(text.contains("\"code\":\"E0010\""));
    assert!(text.contains("\"primary\":{\"path\":\"tests/bounded.srp\",\"span\":[6,8006]"));
}

#[test]
fn v2_discovery_is_read_only_and_preserves_empty_filter_exit_status() {
    let ws = Workspace::new();
    let root = project(&ws, "listing v2");
    fs::write(root.join("tests/unread.srp"), [0xff]).unwrap();
    fs::create_dir(root.join("tests/unread.stdin")).unwrap();
    let args = ["test", "--json=v2", "--list", "--require-tests"];
    let listed = cli(&args, &root);
    assert!(listed.status.success(), "{listed:?}");
    assert!(listed.stderr.is_empty());
    assert_eq!(String::from_utf8(listed.stdout).unwrap(), "{\"schema_version\":2,\"mode\":\"list\",\"discovered\":1,\"passed\":0,\"failed\":0,\"tests\":[{\"path\":\"tests/unread.srp\",\"status\":\"discovered\"}]}\n");
    let mut filtered = args.to_vec();
    filtered.extend(["--filter", "absent"]);
    let empty = cli(&filtered, &root);
    assert_eq!(empty.status.code(), Some(1), "{empty:?}");
    assert!(empty.stderr.is_empty());
    assert_eq!(String::from_utf8(empty.stdout).unwrap(), "{\"schema_version\":2,\"mode\":\"list\",\"discovered\":0,\"passed\":0,\"failed\":0,\"tests\":[]}\n");
}

#[test]
fn listing_does_not_compile_or_execute_test_sources() {
    let ws = Workspace::new();
    let root = project(&ws, "listing");
    fs::write(root.join("tests/z.srp"), "print(1 / 0);").unwrap();
    fs::write(root.join("tests/a.srp"), "this would not compile").unwrap();
    let listed = cli(&["test", "--list"], &root);
    assert!(listed.status.success(), "{listed:?}");
    assert!(listed.stderr.is_empty());
    assert_eq!(
        std::str::from_utf8(&listed.stdout).unwrap(),
        "tests/a.srp\ntests/z.srp\n2 tests discovered\n"
    );

    let structured = cli(&["test", "--list", "--json"], &root);
    assert!(structured.status.success(), "{structured:?}");
    assert!(structured.stderr.is_empty());
    let text = std::str::from_utf8(&structured.stdout).unwrap();
    assert_eq!(
        text,
        "{\"schema_version\":1,\"mode\":\"list\",\"discovered\":2,\"passed\":0,\"failed\":0,\"tests\":[{\"path\":\"tests/a.srp\",\"status\":\"discovered\"},{\"path\":\"tests/z.srp\",\"status\":\"discovered\"}]}\n"
    );

    let executed = cli(&["test"], &root);
    assert_eq!(executed.status.code(), Some(1), "{executed:?}");
}

#[test]
fn empty_suites_report_unambiguously_in_both_json_modes() {
    let ws = Workspace::new();
    let root = project(&ws, "empty");
    let normal = cli(&["test", "--json"], &root);
    assert!(normal.status.success(), "{normal:?}");
    assert_eq!(
        std::str::from_utf8(&normal.stdout).unwrap(),
        "{\"schema_version\":1,\"mode\":\"run\",\"discovered\":0,\"passed\":0,\"failed\":0,\"tests\":[]}\n"
    );
    let list = cli(&["test", "--json", "--list"], &root);
    assert!(list.status.success(), "{list:?}");
    assert_eq!(
        std::str::from_utf8(&list.stdout).unwrap(),
        "{\"schema_version\":1,\"mode\":\"list\",\"discovered\":0,\"passed\":0,\"failed\":0,\"tests\":[]}\n"
    );
    let list_text = cli(&["test", "--list"], &root);
    assert!(list_text.status.success(), "{list_text:?}");
    assert_eq!(
        std::str::from_utf8(&list_text.stdout).unwrap(),
        "No .srp test files found in tests/ (0 discovered)\n"
    );
}

#[test]
fn unicode_test_filenames_are_reported_on_all_platforms() {
    let ws = Workspace::new();
    let root = project(&ws, "unicode");
    fs::write(root.join("tests/हिंदी.srp"), "print(3);").unwrap();
    let info = cli(&["test", "--json", "--list"], &root);
    assert!(info.status.success(), "{info:?}");
    assert!(
        String::from_utf8_lossy(&info.stdout).contains("\"path\":\"tests/हिंदी.srp\""),
        "{info:?}"
    );
}

#[cfg(unix)]
#[test]
fn filenames_with_unicode_and_quotes_are_escaped_correctly() {
    let ws = Workspace::new();
    let root = project(&ws, "quoted");
    fs::write(root.join("tests/हिंदी \"hi\".srp"), "print(3);").unwrap();
    let info = cli(&["test", "--json", "--list"], &root);
    assert!(info.status.success(), "{info:?}");
    assert!(
        String::from_utf8_lossy(&info.stdout).contains("\"path\":\"tests/हिंदी \\\"hi\\\".srp\""),
        "{info:?}"
    );
}

#[test]
fn explicit_path_and_legacy_projects_retain_report_compatibility() {
    let ws = Workspace::new();
    let root = ws.child("legacy");
    let created = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("create")
        .arg(&root)
        .output()
        .unwrap();
    assert!(created.status.success(), "{created:?}");
    // Test report behavior of the original uppercase v1 manifest.
    fs::remove_file(root.join("scarp.project")).unwrap();
    fs::write(
        root.join("Scarp.project"),
        "scarp-project: 1\nname: legacy\nentry: src/main.srp\n",
    )
    .unwrap();
    fs::write(root.join("tests/test.srp"), "print(42);").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("test")
        .arg("--json")
        .arg(&root)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("\"passed\":1,\"failed\":0"));
    let text = cli(&["test"], &root);
    assert!(text.status.success(), "{text:?}");
    assert_eq!(
        std::str::from_utf8(&text.stdout).unwrap(),
        "PASS tests/test.srp\n1 passed, 0 failed\n"
    );
}

#[test]
fn invalid_project_and_unsupported_flags_do_not_emit_partial_json() {
    let ws = Workspace::new();
    let root = project(&ws, "invalid");
    for args in [
        &["test", "--json", "--json"][..],
        &["test", "--json=v2", "--json=v2"][..],
        &["test", "--json=v2", "--json"][..],
        &["test", "--json", "--json=v2"][..],
        &["test", "--json=v3"][..],
        &["test", "--list", "--list"][..],
        &["test", "--json", "--unknown"][..],
        &["test", "--list", "--max-steps", "10"][..],
        &["test", "--json", "a", "b"][..],
    ] {
        let result = cli(args, &root);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {result:?}");
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains("Usage: scarp test"));
    }
    fs::remove_file(root.join("scarp.project")).unwrap();
    let invalid = cli(&["test", "--json"], &root);
    assert_eq!(invalid.status.code(), Some(1), "{invalid:?}");
    assert!(invalid.stdout.is_empty());
}

#[cfg(unix)]
#[test]
fn listing_observes_the_same_symlink_safety_rules_as_execution() {
    use std::os::unix::fs::symlink;
    let ws = Workspace::new();
    let root = project(&ws, "linked");
    let outside = ws.child("outside.srp");
    fs::write(&outside, "print(1);").unwrap();
    symlink(&outside, root.join("tests/unsafe.srp")).unwrap();
    let listed = cli(&["test", "--list", "--json"], &root);
    assert_eq!(listed.status.code(), Some(1), "{listed:?}");
    assert!(listed.stdout.is_empty());
}

#[test]
fn opt_in_json_test_diagnostics_cover_setup_and_usage_without_partial_stdout() {
    let workspace = Workspace::new();
    let root = project(&workspace, "json-setup");
    let manifest = root.join("scarp.project");
    let valid = fs::read(&manifest).unwrap();
    fs::write(&manifest, "not a manifest").unwrap();

    let setup = cli(&["test", "--json=v2", "--diagnostic-format=json"], &root);
    assert_eq!(setup.status.code(), Some(1));
    assert!(setup.stdout.is_empty());
    let diagnostic = String::from_utf8(setup.stderr).unwrap();
    assert!(diagnostic.starts_with("{\"schema_version\":1,\"severity\":\"error\",\"code\":null,"));
    assert!(diagnostic.contains("scarp.project:1:1"));
    assert_eq!(diagnostic.lines().count(), 1);

    let default = cli(&["test", "--json=v2"], &root);
    let explicit_text = cli(&["test", "--json=v2", "--diagnostic-format=text"], &root);
    assert_eq!(default.status.code(), Some(1));
    assert_eq!(default.stderr, explicit_text.stderr);
    assert!(default.stderr.starts_with(b"error: scarp.project:1:1"));

    let usage = cli(
        &["test", "--list", "--diagnostic-format=json", "--unknown"],
        &root,
    );
    assert_eq!(usage.status.code(), Some(2));
    assert!(usage.stdout.is_empty());
    assert!(usage.stderr.starts_with(b"{\"schema_version\":1,"));
    assert!(String::from_utf8_lossy(&usage.stderr).contains("Usage: scarp test"));

    for args in [
        &[
            "test",
            "--diagnostic-format=json",
            "--diagnostic-format=json",
        ][..],
        &[
            "test",
            "--diagnostic-format=json",
            "--diagnostic-format=custom",
        ][..],
    ] {
        let duplicate = cli(args, &root);
        assert_eq!(duplicate.status.code(), Some(2));
        assert!(duplicate.stdout.is_empty());
        assert!(duplicate.stderr.starts_with(b"{\"schema_version\":1,"));
        assert!(String::from_utf8_lossy(&duplicate.stderr).contains("cannot be repeated"));
    }
    let bad_value = cli(&["test", "--diagnostic-format=custom"], &root);
    assert_eq!(bad_value.status.code(), Some(2));
    assert!(bad_value.stdout.is_empty());
    assert!(bad_value
        .stderr
        .starts_with(b"error: diagnostic format must be json"));

    fs::write(manifest, valid).unwrap();
    fs::write(root.join("tests/failing.srp"), "assert(false);").unwrap();
    let default = cli(&["test", "--json=v2"], &root);
    let explicit = cli(&["test", "--diagnostic-format=json", "--json=v2"], &root);
    assert_eq!(default.status.code(), Some(1));
    assert_eq!(default.status, explicit.status);
    assert_eq!(default.stdout, explicit.stdout);
    assert!(explicit.stderr.is_empty());
}

#[test]
fn json_test_diagnostic_flag_after_separator_is_an_explicit_directory() {
    let workspace = Workspace::new();
    let target = workspace.child("--diagnostic-format=json");
    let initialized = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("init")
        .arg(&target)
        .output()
        .unwrap();
    assert!(initialized.status.success(), "{initialized:?}");
    let result = cli(
        &["test", "--json=v2", "--", "--diagnostic-format=json"],
        &workspace.0,
    );
    assert!(result.status.success(), "{result:?}");
    assert!(result.stderr.is_empty());
    assert!(String::from_utf8_lossy(&result.stdout).contains("\"discovered\":0"));

    fs::remove_file(target.join("scarp.project")).unwrap();
    let invalid = cli(
        &["test", "--json=v2", "--", "--diagnostic-format=json"],
        &workspace.0,
    );
    assert_eq!(invalid.status.code(), Some(1));
    assert!(invalid.stdout.is_empty());
    assert!(invalid.stderr.starts_with(b"error: "));
}

#[test]
fn v2_bounded_related_notes_keep_the_entry_import_for_deep_failures() {
    let ws = Workspace::new();
    let root = project(&ws, "deep import chain");
    let entry = "tests/entry.srp";
    fs::write(
        root.join(entry),
        "// caf\u{e9}\r\nimport \"../src/hop0.srp\" as child;\r\n",
    )
    .unwrap();
    for i in 0..10 {
        fs::write(
            root.join(format!("src/hop{i}.srp")),
            format!("import \"hop{}.srp\" as child;\r\n", i + 1),
        )
        .unwrap();
    }
    fs::write(root.join("src/hop10.srp"), "print(missing_name);\r\n").unwrap();

    let bounded = cli(&["test", "--json=v2"], &root);
    assert_eq!(bounded.status.code(), Some(1), "{bounded:?}");
    assert!(bounded.stderr.is_empty());
    let report = String::from_utf8(bounded.stdout).unwrap();
    assert!(report.contains("\"phase\":\"compile\""), "{report}");
    assert!(
        report.contains("\"primary\":{\"path\":\"src/hop10.srp\""),
        "{report}"
    );
    let anchor = "\"message\":\"imported from here\",\"location\":{\"path\":";
    assert_eq!(report.matches(anchor).count(), 8, "{report}");
    let nearest = report.find(&format!("{anchor}\"src/hop9.srp\"")).unwrap();
    let outermost = report
        .find(&format!(
            "{anchor}\"{entry}\",\"span\":[17,34],\"start\":{{\"line\":2,\"column\":8}}"
        ))
        .unwrap_or_else(|| panic!("missing original entry import coordinates: {report}"));
    assert!(nearest < outermost, "{report}");

    let unrestricted = cli(
        &["verify", "--diagnostic-format=json", "src/hop0.srp"],
        &root,
    );
    assert_eq!(unrestricted.status.code(), Some(1), "{unrestricted:?}");
    let stderr = String::from_utf8(unrestricted.stderr).unwrap();
    assert_eq!(stderr.matches(anchor).count(), 10, "{stderr}");
}

#[test]
fn shard_stride_partitions_filtered_sorted_files_and_controls_execution() {
    let ws = Workspace::new();
    let root = project(&ws, "sharded");
    for (name, source) in [
        ("math-z", "assert(true);"),
        ("math-m", "assert(false);"),
        ("a-other", "assert(false);"),
        ("math-b", "assert(true);"),
        ("math-y", "assert(true);"),
    ] {
        fs::write(root.join(format!("tests/{name}.srp")), source).unwrap();
    }

    for (spec, paths) in [("1/2", ["math-b", "math-y"]), ("2/2", ["math-m", "math-z"])] {
        for version in ["--json", "--json=v2"] {
            let output = cli(
                &[
                    "test", version, "--list", "--filter", "math", "--shard", spec,
                ],
                &root,
            );
            assert!(output.status.success(), "{output:?}");
            let report = String::from_utf8(output.stdout).unwrap();
            let expected = paths.map(|name| format!("\"path\":\"tests/{name}.srp\""));
            assert!(report.contains("\"discovered\":2"), "{report}");
            assert_eq!(report.matches("\"path\":\"tests/").count(), 2, "{report}");
            assert!(
                report.find(&expected[0]).unwrap() < report.find(&expected[1]).unwrap(),
                "{report}"
            );
        }
    }

    let passing = cli(
        &["test", "--json=v2", "--filter", "math", "--shard=1/2"],
        &root,
    );
    let failing = cli(
        &["test", "--json=v2", "--shard=2/2", "--filter", "math"],
        &root,
    );
    assert!(passing.status.success(), "{passing:?}");
    assert_eq!(failing.status.code(), Some(1), "{failing:?}");
    assert!(String::from_utf8(passing.stdout)
        .unwrap()
        .contains("\"passed\":2,\"failed\":0"));
    assert!(String::from_utf8(failing.stdout)
        .unwrap()
        .contains("\"passed\":1,\"failed\":1"));

    let unsharded = cli(&["test", "--list", "--json=v2"], &root);
    let single = cli(&["test", "--list", "--json=v2", "--shard=1/1"], &root);
    assert_eq!(unsharded.stdout, single.stdout);
}

#[test]
fn shard_empty_selection_and_invalid_options_keep_existing_report_contracts() {
    let ws = Workspace::new();
    let root = project(&ws, "empty-shard");
    fs::write(root.join("tests/one.srp"), "assert(true);").unwrap();
    let empty = cli(&["test", "--list", "--json=v2", "--shard", "64/64"], &root);
    let required = cli(
        &[
            "test",
            "--list",
            "--json=v2",
            "--shard",
            "64/64",
            "--require-tests",
        ],
        &root,
    );
    assert!(empty.status.success(), "{empty:?}");
    assert_eq!(required.status.code(), Some(1), "{required:?}");
    assert_eq!(empty.stdout, required.stdout);
    assert!(empty.stderr.is_empty() && required.stderr.is_empty());
    assert!(String::from_utf8(empty.stdout)
        .unwrap()
        .contains("\"discovered\":0"));

    for spec in [
        "",
        "0/2",
        "2/1",
        "1/0",
        "1/65",
        "1/2/3",
        "1/ 2",
        "+1/2",
        "1/999999999999999999999999",
    ] {
        let output = cli(
            &[
                "test",
                "--diagnostic-format=json",
                &format!("--shard={spec}"),
            ],
            &root,
        );
        assert!(
            !output.status.success() && output.stdout.is_empty(),
            "{spec}: {output:?}"
        );
        let message = String::from_utf8(output.stderr).unwrap();
        assert!(
            message.starts_with('{') && message.contains("INDEX/TOTAL"),
            "{message}"
        );
    }
    for flags in [&["--shard"][..], &["--shard=1/2", "--shard", "2/2"][..]] {
        let mut args = vec!["test"];
        args.extend_from_slice(flags);
        let output = cli(&args, &root);
        assert!(
            !output.status.success() && output.stdout.is_empty(),
            "{flags:?}: {output:?}"
        );
        assert!(String::from_utf8(output.stderr)
            .unwrap()
            .contains("--shard"));
    }
}

#[test]
fn shard_cannot_bypass_full_suite_discovery_limits() {
    let ws = Workspace::new();
    let root = project(&ws, "shard-limits");
    for index in 0..65 {
        fs::write(
            root.join(format!("tests/case-{index:02}.srp")),
            "assert(true);",
        )
        .unwrap();
    }
    let output = cli(
        &[
            "test",
            "--list",
            "--json",
            "--filter",
            "case-00",
            "--shard=1/64",
        ],
        &root,
    );
    assert!(
        !output.status.success() && output.stdout.is_empty(),
        "{output:?}"
    );
    assert!(String::from_utf8(output.stderr).unwrap().contains("64"));
}

#[test]
fn exact_case_and_shard_selectors_have_unambiguous_usage() {
    let ws = Workspace::new();
    let root = project(&ws, "case-shard");
    fs::write(root.join("tests/one.srp"), "assert(true);").unwrap();
    fs::write(root.join("tests/two.srp"), "assert(false);").unwrap();

    let exact = cli(&["test", "--json=v2", "--case", "tests/one.srp"], &root);
    assert!(exact.status.success(), "{exact:?}");
    let report = String::from_utf8(exact.stdout).unwrap();
    assert!(report.contains("\"discovered\":1,\"passed\":1,\"failed\":0"));
    assert!(report.contains("\"path\":\"tests/one.srp\""));
    assert!(!report.contains("tests/two.srp"));

    let combined = cli(
        &[
            "test",
            "--json=v2",
            "--diagnostic-format=json",
            "--case",
            "tests/one.srp",
            "--shard=1/1",
        ],
        &root,
    );
    assert_eq!(combined.status.code(), Some(2), "{combined:?}");
    assert!(combined.stdout.is_empty());
    let error = String::from_utf8(combined.stderr).unwrap();
    assert!(
        error.starts_with('{') && error.contains("--case"),
        "{error}"
    );
}
