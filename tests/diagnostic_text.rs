use scarp::diagnostics::{Diagnostic, DiagnosticKind, Span};

#[test]
fn context_rendering_preserves_scalar_columns_and_visible_control_width() {
    let source = "first\r\n\té\u{1b}🌍\0x\r\nlast";
    let selected = source.find('🌍').unwrap();
    let end = source.find('x').unwrap();
    let related = source.find('\u{1b}').unwrap();
    let report = Diagnostic::new(
        DiagnosticKind::TypeMismatch,
        Span::new(selected, end),
        "test",
    )
    .with_related(Span::new(related, selected), "escape")
    .with_help("unchanged position");
    assert_eq!(
        report.render("example.srp", source),
        concat!(
            "error[E0015]: test\n",
            " --> example.srp:2:4\n",
            "  |\n",
            "2 |     é\\u{1b}🌍\\u{0}x\n",
            "  |            ^^^^^^\n",
            " = note: escape\n",
            " --> example.srp:2:3\n",
            "  |\n",
            "2 |     é\\u{1b}🌍\\u{0}x\n",
            "  |      ^^^^^^\n",
            " = help: unchanged position",
        )
    );
}

#[test]
fn long_caret_offsets_are_not_limited_by_formatting_width() {
    let source = "a".repeat(70_000);
    let report = Diagnostic::new(
        DiagnosticKind::TypeMismatch,
        Span::new(66_000, 70_000),
        "wide",
    )
    .render("wide.srp", &source);
    assert!(report.contains(" --> wide.srp:1:66001\n"));
    let line = report.lines().last().unwrap().strip_prefix("  | ").unwrap();
    assert_eq!(line.len(), 70_000);
    assert!(line.as_bytes()[..66_000].iter().all(|&byte| byte == b' '));
    assert!(line.as_bytes()[66_000..].iter().all(|&byte| byte == b'^'));
}

#[test]
fn location_paths_escape_controls_without_changing_unicode_or_the_source_column() {
    let diagnostic = Diagnostic::new(DiagnosticKind::TypeMismatch, Span::new(0, 1), "test");
    let rendered = diagnostic.render("café\r\n\t\u{1b}.srp", "x");
    assert!(rendered.contains(" --> café\\r\\n\\t\\u{1b}.srp:1:1\n"));
    assert_eq!(rendered.lines().count(), 5);
    assert!(!rendered.contains(['\r', '\t', '\u{1b}']));
}

#[test]
fn missing_entry_and_custom_module_labels_keep_text_locations_on_one_line() {
    use scarp::modules::{self, MemorySourceLoader, ModuleLimits, SourceLoadError, SourceLoader};

    struct Labeled(MemorySourceLoader);
    impl SourceLoader for Labeled {
        fn resolve(&self, importer: Option<&str>, path: &str) -> Result<String, SourceLoadError> {
            self.0.resolve(importer, path)
        }
        fn load(&self, identity: &str, max_bytes: usize) -> Result<String, SourceLoadError> {
            self.0.load(identity, max_bytes)
        }
        fn display_name(&self, _: &str) -> String {
            "lib\nsecond line\t.café.srp".to_string()
        }
    }

    let mut source = MemorySourceLoader::new();
    source
        .insert("main.srp", "import \"lib.srp\" as lib;")
        .unwrap();
    source.insert("lib.srp", "@").unwrap();
    let diagnostic =
        modules::load("main.srp", &Labeled(source), ModuleLimits::default()).unwrap_err();
    let text = diagnostic.render();
    assert!(text.contains(" --> lib\\nsecond line\\t.café.srp:1:1\n"));
    assert!(!text.contains("lib\nsecond line"));
    let mut json = Vec::new();
    diagnostic.write_json(&mut json).unwrap();
    assert!(String::from_utf8(json)
        .unwrap()
        .contains("\"path\":\"lib\\nsecond line\\t.café.srp\""));

    let missing = modules::load(
        "absent\nentry.srp",
        &MemorySourceLoader::new(),
        ModuleLimits::default(),
    )
    .unwrap_err()
    .render();
    assert!(missing
        .lines()
        .any(|line| line == " --> absent\\nentry.srp"));
}

#[test]
fn long_unicode_excerpt_preserves_exact_text_for_primary_and_related_spans() {
    let before = "é😀\t".repeat(23_000);
    let selected = "\u{1b}\tख";
    let source = format!("previous\r\n{before}{selected} end\r\nnext");
    let offset = "previous\r\n".len() + before.len();
    let span = Span::new(offset, offset + selected.len());
    let next = source.find("next").unwrap();
    let rendered = Diagnostic::new(DiagnosticKind::TypeMismatch, span, "wide unicode")
        // Begin inside a scalar and end after the line; preserve clamping
        // and exclude the later line from the highlighted excerpt.
        .with_related(Span::new(offset + 3, next + 1), "tail")
        .render("example.srp", &source);
    let prefix = "é😀    ".repeat(23_000);
    let padding = " ".repeat(6 * 23_000);
    assert_eq!(
        rendered,
        format!(
            "error[E0015]: wide unicode\n --> example.srp:2:69001\n  |\n2 | {prefix}\\u{{1b}}    ख end\n  | {padding}^^^^^^^^^^^\n = note: tail\n --> example.srp:2:69003\n  |\n2 | {prefix}\\u{{1b}}    ख end\n  | {padding}          ^^^^^"
        ),
    );
}

#[test]
fn module_cli_keeps_long_marker_and_byte_offsets_in_both_diagnostic_formats() {
    use std::{
        fs,
        process::Command,
        sync::atomic::{AtomicU64, Ordering},
    };
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let directory = std::env::temp_dir().join(format!(
        "scarp-diagnostic-padding-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&directory).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(directory.clone());
    fs::write(directory.join("main.srp"), "import \"bad.srp\" as bad;").unwrap();
    let prefix = "// पहले 🌍\r\n";
    fs::write(
        directory.join("bad.srp"),
        format!("{prefix}{}@\r\n", "\t".repeat(20_000)),
    )
    .unwrap();
    let invoke = |options: &[&str]| {
        let process = Command::new(env!("CARGO_BIN_EXE_scarp"))
            .current_dir(&directory)
            .arg("check")
            .args(options)
            .arg("main.srp")
            .output()
            .unwrap();
        assert_eq!(process.status.code(), Some(1));
        assert!(process.stdout.is_empty());
        String::from_utf8(process.stderr).unwrap()
    };
    let text = invoke(&[]);
    let padding = " ".repeat(80_000);
    assert!(text.contains("bad.srp:2:20001\n"));
    assert!(text.contains(&format!("2 | {padding}@\n  | {padding}^\n")));
    let json = invoke(&["--diagnostic-format=json"]);
    let byte = prefix.len() + 20_000;
    assert!(json.contains(&format!("\"span\":[{byte},{}]", byte + 1)));
    assert!(json.contains("\"column\":20001"));
    assert!(!json.contains(&padding));
}
