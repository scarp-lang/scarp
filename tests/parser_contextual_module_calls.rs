use scarp::{
    ast::Statement,
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    ExecutionOptions,
};

#[test]
fn explicitly_generic_contextual_names_work_as_standalone_calls() {
    let source = "// हिन्दी 🧪\n        funcra import<T>(x:T)->unit { print(x); }\n        funcra pub<T>(x:T)->unit { print(x); }\n        import::<integer>(3);\n        pub::<string>(\"word\");\n        import(5); pub(6);";
    let program = scarp::parse(source).unwrap();
    assert_eq!(
        program
            .statements
            .iter()
            .filter(|statement| matches!(statement, Statement::Call { .. }))
            .count(),
        4
    );
    for (statement, expected) in program.statements[2..4]
        .iter()
        .zip(["import::<integer>(3);", "pub::<string>(\"word\");"])
    {
        let span = statement.span();
        assert_eq!(&source[span.start..span.end], expected);
    }

    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(output, b"3\nword\n5\n6\n");
}

#[test]
fn contextual_generic_calls_are_not_block_scoped_module_declarations() {
    let source = r#"
        funcra import<T>(x:T)->unit { print(x); }
        funcra pub<T>(x:T)->unit { print(x); }
        repeat 2 as i {
            import::<integer>(i);
            pub::<string>("inside");
        }
    "#;
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(output, b"0\ninside\n1\ninside\n");
}

#[test]
fn real_module_declarations_and_contextual_qualified_calls_coexist() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "library.srp",
            r#"
        pub funcra pub<T>(x:T)->unit { print(x); }
        pub bind exported = 11;
    "#,
        )
        .unwrap();
    loader
        .insert(
            "main.srp",
            r#"
        import "library.srp" as pub;
        funcra import<T>(x:T)->unit { print(x); }
        pub.pub::<string>("module");
        import::<integer>(pub.exported);
    "#,
        )
        .unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, b"module\n11\n");
    assert!(err.is_empty());
}

#[test]
fn malformed_module_declarations_keep_their_module_diagnostics() {
    for (source, span_text) in [
        ("import library as lib;", "import"),
        ("pub unknown;", "pub"),
        ("{ import \"library.srp\" as lib; }", "import"),
        ("{ pub bind value = 3; }", "pub"),
    ] {
        let error = scarp::parse(source).unwrap_err();
        assert_eq!(
            error.kind,
            DiagnosticKind::ModuleSyntax,
            "{source}: {error}"
        );
        assert_eq!(&source[error.span.start..error.span.end], span_text);
    }
}
