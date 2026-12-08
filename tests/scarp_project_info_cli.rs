//! End-to-end contracts for read-only Scarp project metadata inspection.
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
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "scarp-project-info-cli-{}-{serial}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn child(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(args: &[&str], cwd: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .current_dir(cwd)
        .output()
        .expect("Scarp CLI must start")
}

fn init(ws: &Workspace, name: &str) -> PathBuf {
    let path = ws.child(name);
    let result = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("init")
        .arg(&path)
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    path
}

#[test]
fn modern_project_reports_stable_json_and_text_without_running_source() {
    let ws = Workspace::new();
    let root = init(&ws, "unicode नमस्ते");
    fs::write(root.join("src/main.srp"), "print(1 / 0);\n").unwrap();
    let from_cwd = cli(&["project", "info", "--json"], &root);
    assert!(from_cwd.status.success(), "{from_cwd:?}");
    assert!(from_cwd.stderr.is_empty());
    assert_eq!(
        std::str::from_utf8(&from_cwd.stdout).unwrap(),
        "{\"schema_version\":1,\"name\":\"unicode नमस्ते\",\"version\":\"0.1.0\",\"type\":\"application\",\"entry\":\"src/main.srp\",\"manifest\":\"scarp.project\",\"format\":\"v2\"}\n"
    );

    let from_path = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("project")
        .arg("info")
        .arg("--json")
        .arg(&root)
        .output()
        .unwrap();
    assert_eq!(from_path.stdout, from_cwd.stdout);

    let text = cli(&["project", "info"], &root);
    assert!(text.status.success(), "{text:?}");
    assert_eq!(
        std::str::from_utf8(&text.stdout).unwrap(),
        "Name: unicode नमस्ते\nVersion: 0.1.0\nType: application\nManifest: scarp.project (v2)\nEntry: src/main.srp\n"
    );
    // A runtime error in the application's entry does not affect read-only
    // project inspection. The old run command still executes source.
    assert_eq!(cli(&["run"], &root).status.code(), Some(1));
}

#[test]
fn legacy_v1_manifest_has_unspecified_version_and_same_entry() {
    let ws = Workspace::new();
    let path = ws.child("legacy");
    let created = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("create")
        .arg(&path)
        .output()
        .unwrap();
    assert!(created.status.success(), "{created:?}");
    // Restore an original v1 manifest to exercise legacy read compatibility.
    fs::remove_file(path.join("scarp.project")).unwrap();
    fs::write(
        path.join("Scarp.project"),
        "scarp-project: 1\nname: legacy\nentry: src/main.srp\n",
    )
    .unwrap();
    let result = cli(&["project", "info", "--json"], &path);
    assert!(result.status.success(), "{result:?}");
    assert_eq!(
        std::str::from_utf8(&result.stdout).unwrap(),
        "{\"schema_version\":1,\"name\":\"legacy\",\"version\":null,\"type\":\"application\",\"entry\":\"src/main.srp\",\"manifest\":\"Scarp.project\",\"format\":\"legacy-v1\"}\n"
    );
    let text = cli(&["project", "info"], &path);
    assert!(text.status.success(), "{text:?}");
    assert!(String::from_utf8_lossy(&text.stdout).contains("Version: unspecified\n"));
}

#[test]
fn project_consumers_accept_one_leading_utf8_bom_for_both_formats() {
    let ws = Workspace::new();
    let root = init(&ws, "bom-नमस्ते");
    let modern = root.join("scarp.project");
    let plain = fs::read_to_string(&modern).unwrap();
    fs::write(&modern, format!("\u{feff}{plain}")).unwrap();

    for args in [
        &["verify"][..],
        &["exec"][..],
        &["project", "info", "--json"][..],
    ] {
        let result = cli(args, &root);
        assert!(result.status.success(), "{args:?}: {result:?}");
        assert!(result.stderr.is_empty());
    }
    let info = cli(&["project", "info", "--json"], &root);
    let text = std::str::from_utf8(&info.stdout).unwrap();
    assert!(text.contains("\"name\":\"bom-नमस्ते\""));
    assert!(text.contains("\"format\":\"v2\""));

    fs::remove_file(modern).unwrap();
    fs::write(
        root.join("Scarp.project"),
        "\u{feff}scarp-project: 1\r\nname: legacy\r\nentry: src/main.srp\r\n",
    )
    .unwrap();
    let info = cli(&["project", "info", "--json"], &root);
    assert!(info.status.success(), "{info:?}");
    assert!(String::from_utf8_lossy(&info.stdout).contains("\"format\":\"legacy-v1\""));
    assert_eq!(cli(&["exec"], &root).stdout, b"Hello from Scarp!\n");
}

#[test]
fn a_bom_counts_against_manifest_size_and_is_not_general_whitespace() {
    let ws = Workspace::new();
    let root = init(&ws, "bom-limits");
    let manifest = root.join("scarp.project");
    let plain = fs::read_to_string(&manifest).unwrap();
    let mut exact = format!("\u{feff}{plain}").into_bytes();
    exact.resize(4096, b' ');
    fs::write(&manifest, &exact).unwrap();
    assert!(cli(&["verify"], &root).status.success());
    exact.push(b' ');
    fs::write(&manifest, &exact).unwrap();
    let oversized = cli(&["verify"], &root);
    assert_eq!(oversized.status.code(), Some(1), "{oversized:?}");
    assert!(String::from_utf8_lossy(&oversized.stderr).contains("exceeds 4096 bytes"));

    for malformed in [
        format!("\u{feff}\u{feff}{plain}"),
        format!(" \u{feff}{plain}"),
    ] {
        fs::write(&manifest, malformed).unwrap();
        let result = cli(&["project", "info", "--json"], &root);
        assert_eq!(result.status.code(), Some(1), "{result:?}");
        assert!(result.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("unexpected character in manifest")
        );
    }
}

#[test]
fn declarative_manifests_keep_comments_and_diagnostic_locations_across_newlines() {
    let ws = Workspace::new();
    let root = init(&ws, "line-endings");
    let path = root.join("scarp.project");
    let text = "project \"नमस्ते\" {\n// editor comment\nversion: \"1.2.3\"\nentry: \"src/main.srp\"\ntype: \"application\"\n}\n// trailing comment";
    let mut expected = None;
    for newline in ["\n", "\r\n", "\r"] {
        fs::write(&path, text.replace('\n', newline)).unwrap();
        let inspected = cli(&["project", "info", "--json"], &root);
        assert!(inspected.status.success(), "{newline:?}: {inspected:?}");
        assert!(inspected.stderr.is_empty());
        assert!(cli(&["verify"], &root).status.success());
        if let Some(previous) = &expected {
            assert_eq!(&inspected.stdout, previous);
        } else {
            expected = Some(inspected.stdout);
        }
    }

    fs::write(
        path,
        "project \"नमस्ते\" {\r\n// CR-only comment ending\rentry: \"नमस्ते.srp\" !\n}",
    )
    .unwrap();
    let invalid = cli(&["verify", "--diagnostic-format=json"], &root);
    assert_eq!(invalid.status.code(), Some(1), "{invalid:?}");
    assert!(invalid.stdout.is_empty());
    assert!(String::from_utf8_lossy(&invalid.stderr)
        .contains("scarp.project:3:21: unexpected character in manifest"));
}

#[test]
fn json_metadata_escapes_quotes_and_keeps_unicode_readable() {
    let ws = Workspace::new();
    let root = init(&ws, "quoted");
    fs::write(
        root.join("scarp.project"),
        "project \"a \\\"quoted\\\" हिंदी\" {\n version: \"2.3.4-rc.1+git.9\"\n entry: \"src/main.srp\"\n type: \"application\"\n}\n",
    )
    .unwrap();
    let result = cli(&["project", "info", "--json"], &root);
    assert!(result.status.success(), "{result:?}");
    let json = std::str::from_utf8(&result.stdout).unwrap();
    assert!(
        json.contains("\"name\":\"a \\\"quoted\\\" हिंदी\""),
        "{json}"
    );
    assert!(json.contains("\"version\":\"2.3.4-rc.1+git.9\""), "{json}");
}

#[test]
fn invalid_manifest_or_entry_reports_failure_without_success_json() {
    let ws = Workspace::new();
    let root = init(&ws, "broken");
    let manifest_path = root.join("scarp.project");
    let good = fs::read_to_string(&manifest_path).unwrap();
    for source in [
        good.replace("0.1.0", "0.01.0").into_bytes(),
        good.replace("src/main.srp", "../escape.srp").into_bytes(),
        good.replace("application", "library").into_bytes(),
        good.replace(
            "version: \"0.1.0\"",
            "version: \"0.1.0\"\n version: \"0.2.0\"",
        )
        .into_bytes(),
        vec![0xff, 0xfe],
        vec![b'x'; 4097],
    ] {
        fs::write(&manifest_path, source).unwrap();
        let result = cli(&["project", "info", "--json"], &root);
        assert_eq!(result.status.code(), Some(1), "{result:?}");
        assert!(result.stdout.is_empty(), "{result:?}");
        assert!(String::from_utf8_lossy(&result.stderr).starts_with("error: "));
    }
    fs::write(&manifest_path, good).unwrap();
    fs::remove_file(root.join("src/main.srp")).unwrap();
    let missing = cli(&["project", "info"], &root);
    assert_eq!(missing.status.code(), Some(1), "{missing:?}");
    assert!(missing.stdout.is_empty());
}

#[test]
fn usage_errors_do_not_open_or_execute_programs() {
    let ws = Workspace::new();
    let root = init(&ws, "usage");
    for args in [
        &["project"][..],
        &["project", "unknown"][..],
        &["project", "info", "a", "b"][..],
        &["project", "info", "--json", "--json"][..],
        &["project", "info", "--unknown"][..],
    ] {
        let result = cli(args, &root);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {result:?}");
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains("Usage:"));
    }
    for args in [
        &["project", "--help"][..],
        &["project", "info", "--help"][..],
        &["guide", "project"][..],
    ] {
        let result = cli(args, &root);
        assert!(result.status.success(), "{args:?}: {result:?}");
        assert!(result.stdout.starts_with(b"Usage:"));
        assert!(result.stderr.is_empty());
    }
    assert!(cli(&["project", "info", "--"], &root).status.success());
}

#[cfg(unix)]
#[test]
fn rejects_symlinked_manifests_and_outside_entrypoints() {
    use std::os::unix::fs::symlink;
    let ws = Workspace::new();
    let root = init(&ws, "linked");
    let manifest_path = root.join("scarp.project");
    let external = ws.child("outside.srp");
    fs::write(&external, "print(42);").unwrap();

    fs::remove_file(root.join("src/main.srp")).unwrap();
    symlink(&external, root.join("src/main.srp")).unwrap();
    let outside = cli(&["project", "info", "--json"], &root);
    assert_eq!(outside.status.code(), Some(1), "{outside:?}");
    assert!(outside.stdout.is_empty());

    fs::remove_file(&manifest_path).unwrap();
    let external_manifest = ws.child("external-manifest");
    fs::write(
        &external_manifest,
        "project \"linked\" { version: \"1.0.0\" entry: \"src/main.srp\" type: \"application\" }",
    )
    .unwrap();
    symlink(&external_manifest, &manifest_path).unwrap();
    let linked = cli(&["project", "info"], &root);
    assert_eq!(linked.status.code(), Some(1), "{linked:?}");
    assert!(linked.stdout.is_empty());
}

#[test]
fn info_diagnostics_select_stderr_independently_of_metadata_stdout() {
    let ws = Workspace::new();
    let root = init(&ws, "structured");
    for metadata in [None, Some("--json")] {
        let mut args = vec!["project", "info"];
        args.extend(metadata);
        let prior = cli(&args, &root);
        args.push("--diagnostic-format=json");
        let opted_in = cli(&args, &root);
        assert!(opted_in.status.success(), "{opted_in:?}");
        assert_eq!(opted_in.stdout, prior.stdout);
        assert!(opted_in.stderr.is_empty());
    }

    // A manifest error is the same structured diagnostic as verify, not a
    // metadata object or a usage error; no successful payload may be printed.
    fs::write(root.join("scarp.project"), "project \"नमस्ते\" { ! }").unwrap();
    let default = cli(&["project", "info", "--json"], &root);
    let explicit = cli(
        &["project", "info", "--json", "--diagnostic-format=text"],
        &root,
    );
    assert_eq!(default.status.code(), Some(1));
    assert_eq!(default.stderr, explicit.stderr);
    let opted_in = cli(
        &["project", "info", "--json", "--diagnostic-format=json"],
        &root,
    );
    let verify = cli(&["verify", "--diagnostic-format=json"], &root);
    assert_eq!(opted_in.status.code(), Some(1));
    assert!(opted_in.stdout.is_empty());
    assert_eq!(opted_in.stderr, verify.stderr);
    let diagnostic = std::str::from_utf8(&opted_in.stderr).unwrap();
    assert!(diagnostic.starts_with("{\"schema_version\":1,"));
    assert!(diagnostic.contains("unexpected character in manifest"));
    assert_eq!(diagnostic.lines().count(), 1);
}

#[test]
fn info_json_usage_rejects_bad_options_without_crossing_separator() {
    let ws = Workspace::new();
    init(&ws, "--diagnostic-format=json");
    for (flags, message) in [
        (
            &["--unknown", "--diagnostic-format=json"][..],
            "expected at most one project directory",
        ),
        (
            &["--diagnostic-format=text", "--diagnostic-format=json"][..],
            "diagnostic format cannot be repeated",
        ),
        (
            &["--diagnostic-format=xml", "--diagnostic-format=json"][..],
            "diagnostic format must be json or text",
        ),
    ] {
        let mut args = vec!["project", "info"];
        args.extend(flags);
        let result = cli(&args, &ws.0);
        assert_eq!(result.status.code(), Some(2), "{result:?}");
        assert!(result.stdout.is_empty());
        let diagnostic = std::str::from_utf8(&result.stderr).unwrap();
        assert!(diagnostic.starts_with("{\"schema_version\":1,"));
        assert!(diagnostic.contains(message), "{diagnostic}");
        assert!(diagnostic.contains("Usage:"), "{diagnostic}");
        assert_eq!(diagnostic.lines().count(), 1);
    }
    let result = cli(
        &["project", "info", "--", "--diagnostic-format=json"],
        &ws.0,
    );
    assert!(result.status.success(), "{result:?}");
    assert!(result.stdout.starts_with(b"Name: --diagnostic-format=json"));
    assert!(result.stderr.is_empty());
    let invalid = cli(
        &[
            "project",
            "info",
            "--unknown",
            "--",
            "--diagnostic-format=json",
        ],
        &ws.0,
    );
    assert_eq!(invalid.status.code(), Some(2));
    assert!(invalid.stderr.starts_with(b"error: "));
}

#[cfg(target_os = "linux")]
#[test]
fn buffered_output_failures_use_each_projects_parsed_diagnostic_format() {
    use std::process::Stdio;

    let ws = Workspace::new();
    let root = init(&ws, "buffered");
    init(&ws, "--diagnostic-format=json");
    fs::write(root.join("tests/only.srp"), "assert(true);").unwrap();
    for (cwd, args, expect_json) in [
        (
            &root,
            &["project", "info", "--json", "--diagnostic-format=json"][..],
            true,
        ),
        (
            &ws.0,
            &["project", "info", "--", "--diagnostic-format=json"][..],
            false,
        ),
        (
            &root,
            &[
                "test",
                "--list",
                "--case",
                "tests/only.srp",
                "--diagnostic-format=json",
            ][..],
            true,
        ),
        (
            &root,
            &["test", "--list", "--diagnostic-format=text"][..],
            false,
        ),
    ] {
        // A small successful payload stays buffered. /dev/full causes its
        // first actual write to fail in main's final output flush.
        let result = Command::new(env!("CARGO_BIN_EXE_scarp"))
            .args(args)
            .current_dir(cwd)
            .stdout(Stdio::from(
                fs::OpenOptions::new()
                    .write(true)
                    .open("/dev/full")
                    .unwrap(),
            ))
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(1), "{args:?}: {result:?}");
        let diagnostic = String::from_utf8(result.stderr).unwrap();
        assert!(
            diagnostic.contains("could not write output"),
            "{diagnostic}"
        );
        assert_eq!(
            diagnostic.starts_with("{\"schema_version\":1,"),
            expect_json
        );
        assert_eq!(diagnostic.lines().count(), 1, "{diagnostic}");
    }
}

#[test]
fn unknown_project_topics_honor_structured_usage_before_the_separator() {
    let args = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_scarp"))
            .args(args)
            .output()
            .unwrap()
    };
    let json = args(&["project", "typo", "--diagnostic-format=json"]);
    let text = args(&["project", "typo", "--", "--diagnostic-format=json"]);
    for error in [&json, &text] {
        assert_eq!(error.status.code(), Some(2), "{error:?}");
        assert!(error.stdout.is_empty());
        assert!(String::from_utf8_lossy(&error.stderr).contains("expected 'project info'"));
    }
    assert!(json.stderr.starts_with(b"{"), "{json:?}");
    assert_eq!(json.stderr.iter().filter(|&&b| b == b'\n').count(), 1);
    assert!(text.stderr.starts_with(b"error: "), "{text:?}");
}

#[test]
fn declarative_errors_expose_exact_manifest_spans_to_all_project_commands() {
    let ws = Workspace::new();
    let root = init(&ws, "manifest-locations");
    let path = root.join("scarp.project");
    let source = "\u{feff}project \"नमस्ते\" {\r\n// comment\rentry: \"नमस्ते.srp\" 💥\n}";
    fs::write(&path, source).unwrap();
    let start = source.find('💥').unwrap();
    let end = start + '💥'.len_utf8();
    let primary = format!(
        r#""primary":{{"path":"scarp.project","span":[{start},{end}],"start":{{"line":3,"column":21}},"end":{{"line":3,"column":22}}}}"#
    );
    for command in [
        vec!["project", "info"],
        vec!["exec"],
        vec!["run"],
        vec!["launch", "."],
        vec!["verify"],
        vec!["test", "--json=v2"],
        vec!["inspect", "ast", "."],
        vec!["inspect", "modules", "."],
    ] {
        let mut args = command;
        let format_index = args
            .iter()
            .position(|arg| *arg == ".")
            .unwrap_or(args.len());
        args.insert(format_index, "--diagnostic-format=json");
        let result = cli(&args, &root);
        assert_eq!(result.status.code(), Some(1), "{args:?}: {result:?}");
        assert!(result.stdout.is_empty(), "{args:?}: {result:?}");
        let stderr = String::from_utf8(result.stderr).unwrap();
        assert_eq!(stderr.lines().count(), 1);
        assert!(
            stderr.contains("scarp.project:3:21: unexpected character in manifest"),
            "{stderr}"
        );
        assert!(stderr.contains(&primary), "{args:?}: {stderr}");
        assert!(!stderr.contains("manifest-locations"), "{stderr}");
    }

    // EOF highlights a zero-width position, including the three BOM bytes,
    // and counts the BOM as one scalar on the first line.
    let source = "\u{feff}project \"अ\" {";
    fs::write(path, source).unwrap();
    let eof = cli(&["project", "info", "--diagnostic-format=json"], &root);
    let eof = String::from_utf8(eof.stderr).unwrap();
    let byte = source.len();
    assert!(eof.contains(&format!(
        r#""span":[{byte},{byte}],"start":{{"line":1,"column":15}},"end":{{"line":1,"column":15}}"#
    )), "{eof}");
}

#[test]
fn legacy_manifest_stays_strict_with_bare_cr_and_positions_bad_fields() {
    let ws = Workspace::new();
    let root = init(&ws, "legacy-line-endings");
    fs::remove_file(root.join("scarp.project")).unwrap();
    let path = root.join("Scarp.project");
    for ending in ["\n", "\r\n", "\r"] {
        fs::write(
            &path,
            format!("scarp-project: 1{ending}name: नमस्ते{ending}entry: src/main.srp{ending}"),
        )
        .unwrap();
        let output = cli(&["project", "info", "--json"], &root);
        assert!(output.status.success(), "{ending:?}: {output:?}");
        assert!(output.stderr.is_empty());
        assert!(std::str::from_utf8(&output.stdout)
            .unwrap()
            .contains("\"format\":\"legacy-v1\""));
        assert!(cli(&["verify"], &root).status.success());
    }

    // Unicode before the bad field and a BOM make character and byte offsets differ.
    let invalid = "\u{feff}scarp-project: 1\r\nname: नमस्ते\rentry: ../outside.srp\n";
    fs::write(&path, invalid).unwrap();
    let start = invalid.find("../").unwrap();
    let end = start + 1;
    let expected = format!(
        r#""span":[{start},{end}],"start":{{"line":3,"column":8}},"end":{{"line":3,"column":9}}"#
    );
    for command in [
        &["project", "info", "--diagnostic-format=json"][..],
        &["exec", "--diagnostic-format=json"][..],
        &["test", "--diagnostic-format=json"][..],
    ] {
        let output = cli(command, &root);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains("entry must be a contained, relative .srp path without traversal"),
            "{stderr}"
        );
        assert!(stderr.contains(&expected), "{stderr}");
        assert_eq!(stderr.lines().count(), 1);
    }

    // Do not loosen field order, required fields, or extra-line rules.
    for (text, message) in [
        (
            "scarp-project: 1\rentry: src/main.srp\rname: app",
            "expected 'name: NAME' as the second manifest line",
        ),
        (
            "scarp-project: 1\rname: app\r",
            "expected 'entry: SOURCE.srp' as the third manifest line",
        ),
        (
            "scarp-project: 1\rname: app\rentry: src/main.srp\r\r",
            "unknown or duplicate project manifest fields",
        ),
    ] {
        fs::write(&path, text).unwrap();
        let output = cli(&["project", "info"], &root);
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        assert_eq!(
            String::from_utf8(output.stderr).unwrap(),
            format!("error: {message}\n")
        );
    }
}
