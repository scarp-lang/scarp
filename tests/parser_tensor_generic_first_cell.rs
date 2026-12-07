use scarp::{
    ast::{ExpressionKind, Statement},
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    ExecutionOptions,
};

#[test]
fn bare_typed_tensor_allows_explicit_generic_first_cell() {
    let source = "// हिंदी 🧪\n        pure funcra id<T>(value:T)->T { return value; }\n        bind tx: tensor<float,2> = [id::<float>(1.25), id::<float>(2.75)];\n        print(tensor_sum(tx));";
    let ast = scarp::parse(source).unwrap();
    let Statement::Declaration { initializer, .. } = &ast.statements[1] else {
        panic!("expected annotated binding");
    };
    let root = &initializer.nodes()[initializer.root()];
    let ExpressionKind::Tensor { kind, elements } = &root.kind else {
        panic!("an annotated tensor must not become a vector");
    };
    assert_eq!(kind.as_tensor().unwrap().dimensions(), &[2]);
    assert_eq!(elements.len(), 2);
    assert_eq!(
        &source[root.span.start..root.span.end],
        "[id::<float>(1.25), id::<float>(2.75)]"
    );
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"4.0\n");
}

#[test]
fn collection_tag_and_contextual_generic_name_stay_distinct() {
    let source = r#"
        pure funcra tensor<T>(value:T)->T { return value; }
        bind from_generic: tensor<float,2> = [tensor::<float>(2.0), 3.0];
        bind explicit: tensor<float,2> = [tensor: <float,2> [4.0,5.0]];
        bind vector_value: vector = [tensor::<float>(6.0), 7.0];
        print(tensor_sum(from_generic), tensor_sum(explicit), vector_value[0]);
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"5.0 9.0 6.0\n");
}

#[test]
fn qualified_and_local_calls_fill_row_major_tensor_cells() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "lib.srp",
            "pub pure funcra id<T>(value:T)->T { return value; }",
        )
        .unwrap();
    loader
        .insert(
            "main.srp",
            r#"
        import "lib.srp" as lib;
        pure funcra id<T>(value:T)->T { return value; }
        bind from_module: tensor<float,2> = [lib.id::<float>(1.0), id::<float>(2.0)];
        bind nested: tensor<float,2,2> = [[id::<float>(3.0),4.0],[5.0,lib.id::<float>(6.0)]];
        print(tensor_sum(from_module), nested);
    "#,
        )
        .unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, b"3.0 tensor<float, 2, 2> [3.0, 4.0, 5.0, 6.0]\n");
    assert!(err.is_empty());
}

#[test]
fn short_typed_tensor_still_reports_its_axis_shape() {
    let source = "pure funcra id<T>(value:T)->T { return value; } bind tx:tensor<float,2>=[id::<float>(2.0)];";
    let error = scarp::parse(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TensorShape);
    assert_eq!(&source[error.span.start..error.span.end], "[");
    assert!(error.message.contains("requires 2 entries, found 1"));
}
