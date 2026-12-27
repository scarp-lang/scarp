//! CLI-only coverage for module discovery diagnostics and source identity.
//! No external dependencies; run with the compiler's real binary.
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "scarp diagnostic café {} {}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }

    fn file(&self, path: &str, source: &str) -> PathBuf {
        let file = self.0.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, source).unwrap();
        file
    }

    fn invoke(&self, command: &str, entry: &Path, json: bool) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_scarp"));
        child.current_dir(&self.0).arg(command);
        if json {
            child.arg("--diagnostic-format=json");
        }
        child.arg(entry).output().unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).unwrap()
}

#[test]
fn missing_transitive_import_shows_the_importing_chain_without_output() {
    let work = Fixture::new();
    let entry = work.file(
        "main.srp",
        "import \"modules/middle.srp\" as middle; print(\"UNREACHABLE\");",
    );
    work.file(
        "modules/middle.srp",
        "import \"../missing.srp\" as absent; pub bind answer = 1;",
    );

    for command in ["check", "exec"] {
        let output = work.invoke(command, &entry, false);
        let diagnostic = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{command}: {diagnostic}");
        assert!(output.stdout.is_empty(), "{command} unexpectedly ran code");
        assert!(diagnostic.starts_with("error[E0038]"), "{diagnostic}");
        assert!(diagnostic.contains("middle.srp:1:"), "{diagnostic}");
        assert!(
            diagnostic.contains(" = note: imported from here"),
            "{diagnostic}"
        );
        assert!(diagnostic.contains("main.srp:1:"), "{diagnostic}");

        let output = work.invoke(command, &entry, true);
        let json = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{command}: {json}");
        assert!(output.stdout.is_empty());
        assert!(json.contains("\"schema_version\":1"), "{json}");
        assert!(json.contains("\"code\":\"E0038\""), "{json}");
        assert!(
            json.contains("\"message\":\"imported from here\""),
            "{json}"
        );
        assert!(
            json.contains("middle.srp") && json.contains("main.srp"),
            "{json}"
        );
    }
}

#[test]
fn imported_syntax_error_keeps_primary_file_and_import_site() {
    let work = Fixture::new();
    let entry = work.file(
        "main.srp",
        "import \"libs/कक्षा one.srp\" as library; print(\"UNREACHABLE\");",
    );
    work.file("libs/कक्षा one.srp", "// नमस्ते\npub bind answer = ;\n");

    for command in ["check", "exec"] {
        let output = work.invoke(command, &entry, false);
        let diagnostic = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{command}: {diagnostic}");
        assert!(output.stdout.is_empty());
        assert!(diagnostic.contains("कक्षा one.srp:2:"), "{diagnostic}");
        assert!(
            diagnostic.contains(" = note: imported from here"),
            "{diagnostic}"
        );
        assert!(diagnostic.contains("main.srp:1:"), "{diagnostic}");
    }
}

#[test]
fn imported_type_error_reports_imported_location_without_running() {
    let work = Fixture::new();
    let entry = work.file(
        "main.srp",
        "import \"libs/मूल्य with space.srp\" as lib; print(\"UNREACHABLE\");",
    );
    work.file(
        "libs/मूल्य with space.srp",
        "// café\npub bind answer: integer = true;\n",
    );

    for command in ["check", "exec"] {
        let output = work.invoke(command, &entry, false);
        let diagnostic = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{command}: {diagnostic}");
        assert!(output.stdout.is_empty());
        assert!(diagnostic.contains("मूल्य with space.srp:2:"), "{diagnostic}");
    }
}

#[test]
fn nested_semantic_error_keeps_first_discovery_import_ancestry() {
    let work = Fixture::new();
    let entry = work.file(
        "main.srp",
        "import \"first.srp\" as first; import \"second.srp\" as second; print(\"UNRELATED_IMPORTER_TEXT\");",
    );
    let shared_import = "import \"मूल्य.srp\" as shared; pub bind value = 1;";
    work.file("first.srp", shared_import);
    work.file("second.srp", shared_import);
    work.file("मूल्य.srp", "// café 🌍\r\npub bind answer: integer = true;");

    for command in ["verify", "exec"] {
        let output = work.invoke(command, &entry, false);
        let diagnostic = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{command}: {diagnostic}");
        assert!(output.stdout.is_empty());
        let primary = diagnostic.find("मूल्य.srp:2:").expect(&diagnostic);
        let first = diagnostic.find("first.srp:1:").expect(&diagnostic);
        let main = diagnostic.find("main.srp:1:").expect(&diagnostic);
        assert!(primary < first && first < main, "{diagnostic}");
        assert!(!diagnostic.contains("second.srp:1:"), "{diagnostic}");
        assert!(
            !diagnostic.contains("UNRELATED_IMPORTER_TEXT"),
            "{diagnostic}"
        );
        assert_eq!(
            diagnostic.matches(" = note: imported from here").count(),
            2,
            "{diagnostic}"
        );

        let output = work.invoke(command, &entry, true);
        let json = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{command}: {json}");
        assert!(output.stdout.is_empty());
        let (primary, related) = json.split_once("\"related\":").expect(&json);
        assert!(primary.contains("मूल्य.srp"), "{json}");
        assert!(primary.contains("\"line\":2"), "{json}");
        let notes: Vec<_> = related
            .split("\"message\":\"imported from here\"")
            .skip(1)
            .collect();
        assert_eq!(notes.len(), 2, "{json}");
        assert!(notes[0].contains("first.srp"), "{json}");
        assert!(notes[1].contains("main.srp"), "{json}");
        assert!(!related.contains("second.srp"), "{json}");
    }
}

#[test]
fn nested_runtime_error_keeps_its_primary_operator_and_import_ancestry() {
    let work = Fixture::new();
    let entry = work.file(
        "main.srp",
        "import \"middle.srp\" as middle; print(1); print(middle.value());",
    );
    work.file(
        "middle.srp",
        "import \"leaf.srp\" as leaf; pub pure funcra value()->integer {return leaf.value();}",
    );
    work.file(
        "leaf.srp",
        "// café\npub pure funcra value()->integer {return 1/0;}",
    );

    let verified = work.invoke("verify", &entry, false);
    assert!(verified.status.success(), "{}", stderr(&verified));
    assert!(verified.stdout.is_empty());

    let output = work.invoke("exec", &entry, true);
    let json = stderr(&output);
    assert_eq!(output.status.code(), Some(1), "{json}");
    assert!(output.stdout.is_empty());
    assert!(json.contains("\"code\":\"E0008\""), "{json}");
    let (primary, related) = json.split_once("\"related\":").expect(&json);
    assert!(
        primary.contains("leaf.srp") && primary.contains("\"line\":2"),
        "{json}"
    );
    let notes: Vec<_> = related
        .split("\"message\":\"imported from here\"")
        .skip(1)
        .collect();
    assert_eq!(notes.len(), 2, "{json}");
    assert!(notes[0].contains("middle.srp"), "{json}");
    assert!(notes[1].contains("main.srp"), "{json}");
}

#[test]
fn valid_import_in_a_unicode_space_path_preserves_successful_cli_output() {
    let work = Fixture::new();
    let entry = work.file(
        "main.srp",
        "import \"libs/मूल्य with space.srp\" as lib; print(lib.answer);",
    );
    work.file("libs/मूल्य with space.srp", "pub bind answer = 42;");

    for command in ["check", "exec"] {
        let output = work.invoke(command, &entry, false);
        assert!(output.status.success(), "{}", stderr(&output));
        assert!(output.stderr.is_empty());
        let expected: &[u8] = if command == "exec" { b"42\n" } else { b"" };
        assert_eq!(output.stdout, expected);
    }
}

#[test]
fn terminal_excerpt_keeps_wide_unexpected_character_at_viewport_edge() {
    let work = Fixture::new();
    let entry = work.file("wide.srp", &format!("{}🪷", " ".repeat(87)));

    let human = work.invoke("verify", &entry, false);
    let rendered = stderr(&human);
    assert_eq!(human.status.code(), Some(1), "{rendered}");
    assert!(rendered.contains("wide.srp:1:88"), "{rendered}");
    assert!(
        rendered
            .lines()
            .any(|row| row.contains(" | ...") && row.ends_with('🪷')),
        "highlighted glyph missing from the source excerpt: {rendered}"
    );
    assert!(
        rendered.lines().any(|row| row.ends_with("^^")),
        "{rendered}"
    );

    let machine = work.invoke("verify", &entry, true);
    let record = stderr(&machine);
    assert_eq!(machine.status.code(), Some(1), "{record}");
    assert!(
        record.contains("\"span\":[87,91],\"start\":{\"line\":1,\"column\":88},\"end\":{\"line\":1,\"column\":89}"),
        "{record}"
    );
}

#[test]
fn unicode_frontend_encoding_errors_report_exact_bad_byte_in_human_and_json() {
    let work = Fixture::new();
    let mut prefix = "// \u{0915}\u{093f} \u{1f680}\r\n".as_bytes().to_vec();
    let offset = prefix.len();
    let entry = work.0.join("bad-encoding.srp");

    for (suffix, detail) in [
        (
            &[0xff][..],
            format!("invalid sequence at byte offset {offset} (length 1)"),
        ),
        (
            &[0xf0, 0x9f][..],
            format!("incomplete sequence at byte offset {offset}"),
        ),
    ] {
        prefix.truncate(offset);
        prefix.extend_from_slice(suffix);
        fs::write(&entry, &prefix).unwrap();
        for command in ["tokens", "check", "exec"] {
            for json in [false, true] {
                let output = work.invoke(command, &entry, json);
                let report = stderr(&output);
                assert_eq!(output.status.code(), Some(1), "{command}: {report}");
                assert!(output.stdout.is_empty(), "{command}: {report}");
                assert!(report.contains("bad-encoding.srp"), "{report}");
                assert!(report.contains(&detail), "{command}: {report}");
                if json {
                    assert!(report.contains("\"schema_version\":1"), "{report}");
                    assert!(
                        report.contains("\"span_encoding\":\"utf-8-bytes\""),
                        "{report}"
                    );
                }
            }
        }
    }
}

#[test]
fn nested_unicode_lex_error_preserves_local_byte_span_and_scalar_column() {
    let work = Fixture::new();
    let entry = work.file(
        "main.srp",
        "import \"middle.srp\" as middle; print(\"UNREACHABLE\");",
    );
    let leaf = "\u{0915}\u{093f}\u{0930}\u{0923}.srp";
    work.file(
        "middle.srp",
        &format!("// UTF-8\r\nimport \"{leaf}\" as leaf; pub bind result = 1;"),
    );
    let preceding = "// first\r\npub bind label = \"\u{0915}\u{093f}\u{1f680}\"; ";
    let invalid = '\u{a7}';
    let source = format!("{preceding}{invalid}\r\n");
    work.file(leaf, &source);
    let start = preceding.len();
    let end = start + invalid.len_utf8();
    let column = preceding.rsplit_once('\n').unwrap().1.chars().count() + 1;
    for command in ["check", "exec"] {
        let output = work.invoke(command, &entry, true);
        let json = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{command}: {json}");
        assert!(output.stdout.is_empty());
        assert!(json.contains(&format!(
            "\"span\":[{start},{end}],\"start\":{{\"line\":2,\"column\":{column}}},\"end\":{{\"line\":2,\"column\":{}}}",
            column + 1
        )), "{json}");
        let primary = json.find(leaf).expect(&json);
        let middle = json[primary..].find("middle.srp").expect(&json);
        let root = json[primary..].find("main.srp").expect(&json);
        assert!(middle < root, "{json}");
    }
}

#[test]
fn inspect_why_preserves_unicode_crlf_byte_spans_without_execution() {
    let work = Fixture::new();
    let prefix = "// caf\u{e9}\r\n";
    let imported = "\"caf\u{e9}.srp\"";
    let entry = work.file(
        "main.srp",
        &format!("{prefix}import {imported} as dependency;\r\nprint(1/0);"),
    );
    work.file("caf\u{e9}.srp", "pub bind value = 1;");
    let run = |flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .current_dir(&work.0)
            .args(["inspect", "modules"])
            .args(flags)
            .arg(&entry)
            .output()
            .unwrap()
    };

    let inventory = run(&["--json"]);
    assert!(inventory.status.success(), "{}", stderr(&inventory));
    assert!(String::from_utf8(inventory.stdout)
        .unwrap()
        .contains("\"modules\":["));
    let route = run(&["--why=1", "--json"]);
    assert!(route.status.success(), "{}", stderr(&route));
    let json = String::from_utf8(route.stdout).unwrap();
    let path_start = prefix.len() + "import ".len();
    let path_end = path_start + imported.len();
    let alias_start = path_end + " as ".len();
    let alias_end = alias_start + "dependency".len();
    assert_eq!(
        json,
        format!(
            "{{\"schema_version\":1,\"kind\":\"scarp.import-route\",\"source\":0,\"target\":1,\"imports\":[{{\"source\":0,\"target\":1,\"path\":\"caf\u{e9}.srp\",\"alias\":\"dependency\",\"span\":[{},{}],\"path_span\":[{path_start},{path_end}],\"alias_span\":[{alias_start},{alias_end}]}}]}}\n",
            prefix.len(),
            alias_end + 1
        )
    );
    let text = run(&["--why=1"]);
    assert!(text.status.success(), "{}", stderr(&text));
    let text = String::from_utf8(text.stdout).unwrap();
    assert!(text.contains("caf\u{e9}.srp") && text.contains("1 hops"));
    let entry_route = run(&["--why=0", "--json"]);
    assert!(entry_route.status.success(), "{}", stderr(&entry_route));
    assert!(String::from_utf8(entry_route.stdout)
        .unwrap()
        .contains("\"imports\":[]"));

    for flags in [
        &["--why=999", "--json"][..],
        &["--why=-1"][..],
        &["--why=0", "--why=1"][..],
    ] {
        let invalid = run(flags);
        assert_eq!(invalid.status.code(), Some(2), "{}", stderr(&invalid));
        assert!(invalid.stdout.is_empty());
    }
}
