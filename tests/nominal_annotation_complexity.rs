use scarp::diagnostics::DiagnosticKind;

#[test]
fn annotation_reports_complexity_after_nominal_layout_expansion() {
    for (nominal_kind, declaration) in [
        ("variant", "variant Payload { Full(array<integer, 31>) }"),
        ("record", "record Payload { full: array<integer, 31> }"),
    ] {
        // The nominal layout expands to 33 nodes. The array adds one node.
        // 1 + 1985*33 fits 65,536; 1 + 1986*33 does not.
        let within = format!(
            "{declaration}\nfuncra accept(input: array<{nominal_kind} Payload, 1985>) \
             -> integer {{ return 0; }}"
        );
        scarp::compile(&within).unwrap();

        let annotation = format!("array<{nominal_kind} Payload, 1986>");
        let source = format!(
            "// \u{0915}\u{0938}\u{094c}\u{091f}\u{0940}\n{declaration}\n\
             bind value: {annotation} = 0;"
        );
        scarp::parse(&source).unwrap();
        let diagnostic = scarp::compile(&source).unwrap_err();
        assert_eq!(
            diagnostic.kind,
            DiagnosticKind::TypeComplexity,
            "{diagnostic:?}"
        );
        assert_eq!(
            &source[diagnostic.span.start..diagnostic.span.end],
            annotation
        );
        assert!(diagnostic.message.contains("after expanding"));
        assert!(diagnostic.help.unwrap().contains("fixed-array lengths"));

        // Function signatures use the existing parameter-name span.
        let source =
            format!("{declaration}\nfuncra accept(input: {annotation}) -> integer {{ return 0; }}");
        let diagnostic = scarp::compile(&source).unwrap_err();
        assert_eq!(diagnostic.kind, DiagnosticKind::TypeComplexity);
        assert_eq!(&source[diagnostic.span.start..diagnostic.span.end], "input");
    }
}

#[test]
fn missing_nominal_layouts_still_identify_the_declared_kind() {
    for (nominal, kind) in [
        ("variant", DiagnosticKind::VariantDefinition),
        ("record", DiagnosticKind::RecordDefinition),
    ] {
        let annotation = format!("array<{nominal} Missing, 1986>");
        let source = format!("bind value: {annotation} = 0;");
        let diagnostic = scarp::compile(&source).unwrap_err();
        assert_eq!(diagnostic.kind, kind, "{diagnostic:?}");
        assert_eq!(
            &source[diagnostic.span.start..diagnostic.span.end],
            annotation
        );
        assert!(diagnostic.message.contains("unknown"));
    }
}

#[test]
fn genuinely_invalid_nominal_declarations_keep_their_definition_diagnostic() {
    let source = "variant Payload { Full(array<integer, 31>) } \
                  variant Invalid { Oversized(array<variant Payload, 1986>) }";
    let diagnostic = scarp::compile(source).unwrap_err();
    assert_eq!(diagnostic.kind, DiagnosticKind::VariantDefinition);
    assert!(diagnostic
        .message
        .contains("layout exceeds composite type limits"));
}
