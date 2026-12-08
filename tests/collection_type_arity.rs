use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, ConstantLimits, MemorySourceLoader, ModuleLimits},
    types::{
        PrimitiveType as P, TypeKind, TypeLimits, TypeRegistryBuilder, TypeRegistryError,
        TypeResource,
    },
};

fn limits(max_arity: usize) -> TypeLimits {
    TypeLimits {
        max_arity,
        ..TypeLimits::default()
    }
}

fn arity_error(limit: usize) -> TypeRegistryError {
    TypeRegistryError::Limit {
        resource: TypeResource::Arity,
        limit,
    }
}

#[test]
fn sequences_have_one_type_slot_regardless_of_runtime_length() {
    for length in [None, Some(0), Some(1), Some(4096)] {
        let kind = TypeKind::Sequence {
            element: P::Integer.id(),
            length,
        };
        let mut rejected = TypeRegistryBuilder::new(limits(0)).unwrap();
        assert_eq!(rejected.intern(kind.clone()), Err(arity_error(0)));
        assert_eq!(rejected.len(), P::ALL.len());
        assert_eq!(rejected.component_count(), 0);
        let mut exact = TypeRegistryBuilder::new(limits(1)).unwrap();
        let id = exact.intern(kind.clone()).unwrap();
        assert_eq!(exact.intern(kind).unwrap(), id);
        assert_eq!(exact.len(), P::ALL.len() + 1);
        assert_eq!(exact.component_count(), 1);
    }
}

#[test]
fn mapping_key_and_value_count_as_two_slots_even_if_types_are_equal() {
    for value in [P::Integer.id(), P::String.id()] {
        let kind = TypeKind::Mapping {
            key: P::Integer.id(),
            value,
        };
        let mut rejected = TypeRegistryBuilder::new(limits(1)).unwrap();
        assert_eq!(rejected.intern(kind.clone()), Err(arity_error(1)));
        assert_eq!(rejected.len(), P::ALL.len());
        assert_eq!(rejected.component_count(), 0);
        let mut exact = TypeRegistryBuilder::new(limits(2)).unwrap();
        let id = exact.intern(kind.clone()).unwrap();
        assert_eq!(exact.intern(kind).unwrap(), id);
        assert_eq!(exact.len(), P::ALL.len() + 1);
        assert_eq!(exact.component_count(), 2);
    }
}

#[test]
fn source_collection_types_follow_the_same_arity_bounds() {
    for (literal, limit) in [
        ("[array: 2, 4, 6]", 0),
        ("[array: <integer>]", 0),
        ("[list: 2, 4, 6]", 0),
        ("[list: <integer>]", 0),
        ("[map: 2: 4]", 1),
        ("[map: <integer, integer>]", 1),
    ] {
        let source = format!("// café 🌍\r\nbind collection = {literal};");
        let error = scarp::compile_with_type_limits(&source, limits(limit)).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::TypeComplexity);
        assert_eq!(&source[error.span.start..error.span.end], literal);
        assert!(error.message.contains(&format!("Arity limit of {limit}")));
        scarp::compile_with_type_limits(&source, limits(limit + 1)).unwrap();
    }
}

#[test]
fn linked_collection_budget_errors_stay_at_the_library_source() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert("main.srp", "import \"lib.srp\" as lib; print(lib.count());")
        .unwrap();
    let literal = "[map: <integer, string>]";
    let library = format!(
        "// café\npub pure funcra count() -> integer {{ bind values = {literal}; return map_len(values); }}"
    );
    loader.insert("lib.srp", &library).unwrap();
    let build = |width| {
        let graph = modules::load("main.srp", &loader, ModuleLimits::default()).unwrap();
        modules::resolve_with_compiler_limits(graph, ConstantLimits::default(), limits(width))
    };
    let error = build(1).unwrap_err();
    assert_eq!(error.diagnostic.kind, DiagnosticKind::TypeComplexity);
    let at = error.sources.locate_span(error.diagnostic.span).unwrap();
    assert_eq!(error.sources.files()[at.source].name, "lib.srp");
    assert_eq!(&library[at.span.start..at.span.end], literal);
    build(2).unwrap();
}
