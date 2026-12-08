use scarp::{
    ast::Statement,
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    types::TypeLimits,
};

#[test]
fn payload_annotation_excludes_delimiters_and_trivia_but_keeps_full_generic_type() {
    let source = "variant Event { Empty, Packet(\r\n /* हिन्दी 🌍 */ list<array<integer, 0>> /* stop */\n ) }";
    let parsed = scarp::parse(source).unwrap();
    let Statement::Variant(variant) = &parsed.statements[0] else {
        panic!("expected variant declaration");
    };
    assert!(variant.cases[0].payload.is_none());
    let span = variant.cases[1].payload.as_ref().unwrap().span;
    assert_eq!(&source[span.start..span.end], "list<array<integer, 0>>");
}

#[test]
fn unknown_nominal_payload_points_to_the_type_on_its_own_line() {
    let source = "variant Event { Item(\r\n  // टिप्पणी 🌍\r\n  record Missing\r\n) }";
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::RecordDefinition);
    assert_eq!(&source[error.span.start..error.span.end], "record Missing");
    assert!(error.render("event.srp", source).contains("event.srp:3:3"));
}

#[test]
fn public_payload_visibility_error_stays_in_the_imported_file() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert("main.srp", "import \"events.srp\" as events;")
        .unwrap();
    let library = "record Hidden { text: string }\r\npub variant Event { Item(\r\n  /* 🧪 */ record Hidden\r\n) }";
    loader.insert("events.srp", library).unwrap();
    let error =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, DiagnosticKind::ModuleVisibility);
    let at = error.sources.locate_span(error.diagnostic.span).unwrap();
    assert_eq!(error.sources.files()[at.source].name, "events.srp");
    assert_eq!(&library[at.span.start..at.span.end], "record Hidden");
    assert_eq!(error.diagnostic.related.len(), 1);
    let decl = error
        .sources
        .locate_span(error.diagnostic.related[0].span)
        .unwrap();
    assert_eq!(decl.source, at.source);
    assert_eq!(&library[decl.span.start..decl.span.end], "Hidden");
}

#[test]
fn type_budget_failure_uses_the_trimmed_payload_span() {
    let source = "variant Event { Item( /* ☀ */ list<integer> /* end */ ) }";
    let error = scarp::compile_with_type_limits(
        source,
        TypeLimits {
            max_depth: 1,
            ..TypeLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TypeComplexity);
    assert_eq!(&source[error.span.start..error.span.end], "list<integer>");
}
