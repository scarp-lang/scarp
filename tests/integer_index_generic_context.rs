use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    ExecutionOptions,
};

const FIRST: &str = "pure funcra first<T>(items:list<T>=[list:<T>])->T { return items[0]; }";

#[test]
fn dynamic_subscripts_supply_integer_context_across_collection_types() {
    let source = format!(
        "{FIRST}
        print([1.25, 2.5][if true {{ 1 }} else {{ first() }}]);
        print([integer: 11, 17][if true {{ 0 }} else {{ first() }}]);
        print([array: true, false][if true {{ 0 }} else {{ first() }}]);
        print([list: \"red\", \"blue\"][if true {{ 1 }} else {{ first() }}]);
        print([tensor: <float,2> [3.5, 4.5]][if true {{ 1 }} else {{ first() }}]);
        print([list: 8, 9][(if true {{ 0 }} else {{ first() }})]);"
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"2.5\n11\ntrue\nblue\n4.5\n8\n");
}

#[test]
fn repeat_count_supplies_integer_context_to_a_qualified_generic() {
    let mut loader = MemorySourceLoader::new();
    loader.insert("lib.srp", format!("pub {FIRST}")).unwrap();
    loader
        .insert(
            "main.srp",
            r#"
            import "lib.srp" as lib;
            repeat (if true { 2 } else { lib.first() }) as i { print(i); }
        "#,
        )
        .unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    program
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, b"0\n1\n");
    assert!(err.is_empty());
}

#[test]
fn inference_preserves_tuple_literal_requirement_and_wrong_types() {
    for (body, kind, marked) in [
        (
            "print((7, 8)[first()]);",
            DiagnosticKind::TupleIndex,
            "first()",
        ),
        (
            "print([integer: 7][first::<boolean>()]);",
            DiagnosticKind::TypeMismatch,
            "first::<boolean>()",
        ),
        (
            "repeat first::<float>() as i { print(i); }",
            DiagnosticKind::TypeMismatch,
            "first::<float>()",
        ),
        ("print(first());", DiagnosticKind::GenericArguments, "first"),
    ] {
        let source = format!("{FIRST}\n{body}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, kind, "{source}: {error}");
        assert_eq!(&source[error.span.start..error.span.end], marked);
    }
}
