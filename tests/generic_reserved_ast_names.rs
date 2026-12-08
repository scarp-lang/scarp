use scarp::{
    ast::Statement,
    diagnostics::{DiagnosticKind, Span},
    types::{PrimitiveType, TypeLimits},
};

#[test]
fn public_resolver_enforces_the_source_generic_name_rules() {
    let valid = "// हिन्दी 🧪\r\npure funcra sample<T>() -> integer { return 7; }";
    for reserved in [
        "integer", "string", "unit", "tensor", "array", "list", "map", "tuple", "option", "result",
        "record", "variant", "funcra", "pure",
    ] {
        let replaced = valid.replace("<T>", &format!("<{reserved}>"));
        let from_source = scarp::parse(&replaced).unwrap_err();
        assert_eq!(from_source.kind, DiagnosticKind::GenericDefinition);
        assert_eq!(
            &replaced[from_source.span.start..from_source.span.end],
            reserved
        );

        let mut ast = scarp::parse(valid).unwrap();
        let Statement::Function(function) = &mut ast.statements[0] else {
            panic!("expected a function");
        };
        let span = function.type_parameters[0].span;
        function.type_parameters[0].name = reserved.into();
        let from_ast = scarp::resolver::resolve(ast).unwrap_err();
        assert_eq!(from_ast.kind, from_source.kind);
        assert_eq!(from_ast.message, from_source.message);
        assert_eq!(from_ast.span, span);
    }
}

#[test]
fn malformed_generic_metadata_does_not_intern_a_reserved_name() {
    let mut ast = scarp::parse("pure funcra sample<T>() -> integer { return 7; }").unwrap();
    let Statement::Function(function) = &mut ast.statements[0] else {
        panic!("expected a function");
    };
    function.type_parameters[0].name = "option".into();
    let reserved = function.type_parameters[0].span;
    let error = scarp::resolver::resolve_with_type_limits(
        ast,
        TypeLimits {
            max_types: PrimitiveType::ALL.len(),
            ..TypeLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::GenericDefinition);
    assert_eq!(error.span, reserved);
}

#[test]
fn ordinary_generic_names_and_exact_duplicate_related_spans_are_unchanged() {
    let source = "pure funcra identity<T>(value: T) -> T { return value; } print(identity(7));";
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"7\n");

    let mut ast = scarp::parse("pure funcra sample<One, Two>() -> integer { return 7; }").unwrap();
    let Statement::Function(function) = &mut ast.statements[0] else {
        panic!("expected a function");
    };
    let first: Span = function.type_parameters[0].span;
    let second = function.type_parameters[1].span;
    function.type_parameters[1].name = function.type_parameters[0].name.clone();
    let error = scarp::resolver::resolve(ast).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::GenericDefinition);
    assert_eq!(error.span, second);
    assert_eq!(error.related.len(), 1);
    assert_eq!(error.related[0].span, first);
}
