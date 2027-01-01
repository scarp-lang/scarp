use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
};

#[test]
fn duplicate_named_argument_points_back_to_its_first_label_or_positional_expression() {
    for (call, first) in [
        ("pick(value: 1, value: 2)", "value"),
        ("pick(1 + 2, value: 3)", "1 + 2"),
    ] {
        let definition =
            "// हिन्दी 🧪\r\npure funcra pick(value:integer)->integer { return value; }\n";
        let source = format!("{definition}print({call});");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::CallArguments);
        assert!(error.message.contains("was supplied twice"));
        assert_eq!(error.span.start, source.rfind("value:").unwrap());
        assert_eq!(&source[error.span.start..error.span.end], "value");
        assert_eq!(error.related.len(), 1);
        let original = error.related[0].span;
        assert_eq!(
            original.start,
            definition.len() + "print(".len() + call.find(first).unwrap()
        );
        assert_eq!(&source[original.start..original.end], first);
    }
}

#[test]
fn named_order_and_excess_positional_arguments_are_distinct() {
    let definition = "pure funcra pick(a:integer,b:integer)->integer { return a+b; } ";
    let source = format!("{definition}print(pick(a:1, 2+3));");
    let error = scarp::compile(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::CallArguments);
    assert_eq!(
        error.message,
        "positional arguments must precede named arguments"
    );
    assert_eq!(&source[error.span.start..error.span.end], "2+3");
    let named = error.related[0].span;
    assert_eq!(named.start, source.find("a:1").unwrap());
    assert_eq!(&source[named.start..named.end], "a");

    let source = format!("{definition}print(pick(1, 2, 3+4));");
    let error = scarp::compile(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::CallArguments);
    assert_eq!(
        error.message,
        "too many positional arguments: \"pick\" accepts at most 2"
    );
    assert_eq!(&source[error.span.start..error.span.end], "3+4");
    assert!(error.related.is_empty());
}

#[test]
fn missing_required_imported_argument_links_to_original_parameter_definition() {
    let library = "// हिन्दी 🧪\r\npub pure funcra pick(required:integer, optional:integer=2)->integer {return required+optional;}";
    let entry = "// 中文 🌍\r\nimport \"lib.srp\" as lib; print(lib.pick(optional:3));";
    let mut loader = MemorySourceLoader::new();
    loader.insert("lib.srp", library).unwrap();
    loader.insert("main.srp", entry).unwrap();
    let error =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, DiagnosticKind::CallArguments);
    assert_eq!(
        error.diagnostic.message,
        "missing required argument \"required\""
    );
    let primary = error.sources.locate_span(error.diagnostic.span).unwrap();
    let parameter = error
        .sources
        .locate_span(error.diagnostic.related[0].span)
        .unwrap();
    assert_eq!(error.sources.source(primary.source), Some(entry));
    assert_eq!(error.sources.source(parameter.source), Some(library));
    assert_eq!(&entry[primary.span.start..primary.span.end], "lib.pick");
    assert_eq!(
        &library[parameter.span.start..parameter.span.end],
        "required"
    );
}

#[test]
fn valid_named_defaulted_and_generic_calls_keep_source_evaluation_order() {
    let source = r#"
        funcra visible(x:integer)->integer { print(x); return x; }
        funcra combine<T>(a:T, b:T, c:integer=3)->tuple<T,T,integer> { return (a,b,c); }
        print(combine::<integer>(b:visible(2), a:visible(1)));
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"2\n1\n(1, 2, 3)\n");
}
