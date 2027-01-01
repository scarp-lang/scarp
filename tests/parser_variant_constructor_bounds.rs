use scarp::diagnostics::DiagnosticKind;

#[test]
fn wide_generic_constructors_reach_the_shared_semantic_spelling_limit() {
    // The value has no storage-heavy payload, but its accepted generic type
    // uses more than 4096 lexical tokens for fewer than 4096 type nodes.
    let row = format!("tuple<{}>", ["array<T,0>"; 32].join(","));
    let payload = format!("tuple<{}>", vec![row; 32].join(","));
    for (family, case, params) in [
        ("option", "None()", payload.clone()),
        ("result", "Err(9)", format!("{payload},integer")),
    ] {
        let kind = format!("{family}<{params}>");
        assert!(scarp::lexer::lex(&kind).unwrap().len() > 4097);
        let text =
            format!("pure funcra wide<T>() -> {kind} {{ return new {kind}::{case}; }} print(7);");
        scarp::parse(&text).unwrap();
        // This concrete spelling budget is a separate semantic constraint;
        // parsing must not return a misleading error before applying it.
        let error = scarp::compile(&text).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::GenericLimit);
        assert!(error.message.contains("spelling limits"));
    }
}

#[test]
fn generic_constructor_rejects_structural_depth_at_the_type_token() {
    let opening = "option<".repeat(33);
    let closing = ">".repeat(33);
    let source = format!("// है\nbind x = new {opening}integer{closing}::None();");
    let diagnostic = scarp::parse(&source).unwrap_err();
    assert_eq!(diagnostic.kind, DiagnosticKind::TupleLimit);
    assert_eq!(
        diagnostic.span.start,
        source.find(&opening).unwrap() + "option<".len() * 32
    );
    assert_eq!(
        &source[diagnostic.span.start..diagnostic.span.end],
        "option"
    );
}

#[test]
fn variant_prefix_still_discriminates_nominal_records_and_contextual_names() {
    let text = r#"
        record option { number: integer }
        variant result { Pass(integer) }
        bind new = 4;
        print((new < 10), (new option { number: 5 })->number);
        match on new result::Pass(7) { case Pass(number) { print(number); } }
        match on new option<integer>::Some(9) {
            case Some(number) { print(number); }
            case None { print(0); }
        }
    "#;
    let mut output = Vec::new();
    scarp::run(text, &mut output).unwrap();
    assert_eq!(output, b"true 5\n7\n9\n");
}

#[test]
fn variant_syntax_still_requires_adjacent_case_separator_colons() {
    for gap in [" ", "\n", "/* keep the span */"] {
        let text = format!("bind value = new option<integer>:{gap}:None();");
        let diagnostic = scarp::parse(&text).unwrap_err();
        assert_eq!(diagnostic.kind, DiagnosticKind::UnexpectedToken);
        let first = text.find(':').unwrap();
        let second = text.rfind(':').unwrap();
        // The modern diagnostic covers both colons and the invalid gap.
        assert_eq!(diagnostic.span.start, first);
        assert_eq!(diagnostic.span.end, second + 1);
        assert!(diagnostic
            .message
            .contains("must not contain whitespace or comments"));
        assert!(diagnostic
            .help
            .as_deref()
            .is_some_and(|help| help.contains("nothing between")));
    }
}
