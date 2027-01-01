use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
};

#[test]
fn forbidden_payload_highlights_each_binding_pattern_not_the_valid_tag() {
    for (statement, tag, pattern, message) in [
        (
            "match on true { case true((left, right)) {} case false {} }",
            "true",
            "(left, right)",
            "boolean literal patterns cannot bind a payload",
        ),
        (
            "match on 1 { case 1([first, second]) {} case _ {} }",
            "1",
            "[first, second]",
            "scalar literal cases cannot bind a payload",
        ),
        (
            "match on \"hello\" { case \"hello\"({name: value}) {} case _ {} }",
            "\"hello\"",
            "{name: value}",
            "scalar literal cases cannot bind a payload",
        ),
        (
            "match on new option<integer>::None() { case _(unused) {} }",
            "_",
            "unused",
            "the wildcard cannot bind a payload",
        ),
        (
            "match on new option<integer>::None() { case None(extra) {} case _ {} }",
            "None",
            "extra",
            "this case has no payload",
        ),
    ] {
        let source = format!("// हिन्दी 🌍\r\n{statement}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::VariantCase);
        assert_eq!(error.message, message);
        assert_eq!(&source[error.span.start..error.span.end], pattern);
        let offset = source.find(pattern).unwrap();
        assert_eq!(error.span.start, offset);
        assert_eq!(error.related.len(), 1);
        let span = error.related[0].span;
        assert_eq!(&source[span.start..span.end], tag);
    }
}

#[test]
fn missing_payload_keeps_case_location_and_no_payload_hint_is_not_emitted() {
    let source = "match on new option<integer>::Some(3) { case Some {} case _ {} }";
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::VariantCase);
    assert!(error.message.contains("use a payload binding"));
    assert_eq!(&source[error.span.start..error.span.end], "Some");
    assert!(error.related.is_empty());
}

#[test]
fn wrong_match_subject_explains_actual_supported_domains() {
    for (subject, kind) in [("3.5", "float"), ("(1,2)", "tuple<integer, integer>")] {
        let source = format!("match on {subject} {{ case _ {{}} }}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::VariantCase);
        assert_eq!(&source[error.span.start..error.span.end], subject);
        assert!(error
            .message
            .contains("variant, boolean, integer, or string"));
        assert!(error.message.ends_with(kind), "{error}");
    }
}

#[test]
fn primary_and_related_spans_map_to_the_imported_module_that_written_them() {
    let library =
        "// हिन्दी 🌍\r\npub funcra check()->unit { match on 1 { case 1((x, y)) {} case _ {} } }";
    let mut loader = MemorySourceLoader::new();
    loader.insert("lib.srp", library).unwrap();
    loader
        .insert("main.srp", "import \"lib.srp\" as lib; lib.check();")
        .unwrap();
    let failure =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap_err();
    assert_eq!(failure.diagnostic.kind, DiagnosticKind::VariantCase);
    let location = failure
        .sources
        .locate_span(failure.diagnostic.span)
        .unwrap();
    let related = failure
        .sources
        .locate_span(failure.diagnostic.related[0].span)
        .unwrap();
    assert_eq!(failure.sources.source(location.source), Some(library));
    assert_eq!(related.source, location.source);
    assert_eq!(&library[location.span.start..location.span.end], "(x, y)");
    assert_eq!(&library[related.span.start..related.span.end], "1");
}
