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
            "  |            ^^^^^^^\n",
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
    // Rendering is intentionally viewport-bounded, while the source
    // location above must still report the original 66,001st column.
    assert!(line.len() <= 128);
    assert!(line.starts_with(' '));
    assert!(line.contains('^'));
    assert!(line.trim_start().chars().all(|ch| ch == '^'));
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
