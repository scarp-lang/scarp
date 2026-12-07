use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    ExecutionOptions,
};

const ITEM: &str = "pure funcra inferred_item<T>(xs:list<T>=[list:<T>])->T { return xs[0]; }\n";

#[test]
fn contracts_assertions_and_statement_guards_supply_boolean_context() {
    let source = format!(
        "{ITEM}
        pure funcra work()->integer
            needs if true {{ true }} else {{ inferred_item() }};
            ensures if true {{ result == 7 }} else {{ inferred_item() }};
        {{ return 7; }}
        assert(if true {{ true }} else {{ inferred_item() }});
        if if true {{ true }} else {{ inferred_item() }} {{ print(work()); }}
        while if true {{ false }} else {{ inferred_item() }} {{ print(0); }}
    "
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"7\n");
}

#[test]
fn boolean_operator_and_conditional_children_supply_context_without_typed_outer_result() {
    let source = format!(
        "{ITEM}
        print(true or inferred_item(), false and inferred_item());
        print(if true {{ 8 }} elif inferred_item() {{ 0 }} else {{ 1 }});
        print(not (if true {{ false }} else {{ inferred_item() }}));
    "
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"true false\n8\ntrue\n");
}

#[test]
fn boolean_context_neither_coerces_integers_nor_skips_static_purity_checks() {
    let source = "// हिन्दी\npure funcra work()->integer needs (1 + 2); { return 7; }";
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TypeMismatch);
    assert_eq!(&source[error.span.start..error.span.end], "(1 + 2)");

    let invalid = format!("{ITEM}\nassert(inferred_item::<integer>());");
    assert_eq!(
        scarp::compile(&invalid).unwrap_err().kind,
        DiagnosticKind::TypeMismatch
    );

    let impure = r#"
        funcra read<T>(xs:list<T>=[list:<T>])->T { print(3); return xs[0]; }
        pure funcra work()->integer needs true or read(); { return 7; }
    "#;
    let error = scarp::compile(impure).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::ImpureFunction);
    assert_eq!(&impure[error.span.start..error.span.end], "read");

    let ordinary = format!("{ITEM}print(inferred_item());");
    assert_eq!(
        scarp::compile(&ordinary).unwrap_err().kind,
        DiagnosticKind::GenericArguments
    );
}

#[test]
fn imported_return_only_generic_uses_boolean_guard_context() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert("predicates.srp", format!("pub {ITEM}"))
        .unwrap();
    loader
        .insert(
            "main.srp",
            r#"
        import "predicates.srp" as p;
        pure funcra work()->integer
            needs true or p.inferred_item();
            ensures result == 9 or p.inferred_item();
        { return 9; }
        print(work());
    "#,
        )
        .unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, b"9\n");
    assert!(err.is_empty());
}
