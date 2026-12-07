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
