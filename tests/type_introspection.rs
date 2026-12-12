use scarp::diagnostics::DiagnosticKind;

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn infers_scalar_binding_and_expression_types() {
    assert_eq!(
        output(
            r#"
            bind n = 10;
            print(type_of(n));
            print(type_of(10 + 20));
            print(type_of(3.14));
            print(type_of("Scarp"));
            print(type_of(true));
            print(type_of(0.25d));
            print(type_of(type_of(n)));
            print(type_of(bigint("123456789012345678901")));
        "#,
        ),
        "integer\ninteger\nfloat\nstring\nboolean\ndecimal\nstring\nbigint\n"
    );
}

#[test]
fn preserves_structural_types() {
    assert_eq!(
        output(
            r#"
            bind pair = (10, "Scarp");
            bind names = [list: <string>];
            bind matrix: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0]];
            print(type_of(pair));
            print(type_of(names));
            print(type_of(matrix));
            print(type_of([array: 1, 2, 3]));
        "#,
        ),
        "tuple<integer, string>\nlist<string>\ntensor<float, 2, 2>\narray<integer, 3>\n"
    );
}

#[test]
fn does_not_evaluate_the_operand() {
    assert_eq!(output("print(type_of(1 / 0));"), "integer\n");
    assert_eq!(
        output(
            r#"
            funcra effect() -> integer {
                print("unexpected");
                return 7;
            }
            print(type_of(effect()));
        "#,
        ),
        "integer\n"
    );
}

#[test]
fn specializes_generic_type_names() {
    assert_eq!(
        output(
            r#"
            pure funcra describe<T>(value: T) -> string {
                return type_of(value);
            }
            print(describe(100));
            print(describe("Scarp"));
        "#,
        ),
        "integer\nstring\n"
    );
}

#[test]
fn validates_arity_and_still_checks_the_operand() {
    for source in [
        "print(type_of());",
        "print(type_of(1, 2));",
        "print(type_of(value: 1));",
    ] {
        assert_eq!(
            scarp::check(source).unwrap_err().kind,
            DiagnosticKind::CallArguments
        );
    }
    assert_eq!(
        scarp::check("print(type_of::<integer>(1));")
            .unwrap_err()
            .kind,
        DiagnosticKind::GenericArguments
    );
    assert!(scarp::check("print(type_of(missing));").is_err());
    assert!(scarp::check("print(type_of(1 + true));").is_err());
}

#[test]
fn preserves_user_function_shadowing() {
    assert_eq!(
        output(
            r#"
            pure funcra type_of(value: integer) -> string {
                return "user";
            }
            print(type_of(1));
        "#,
        ),
        "user\n"
    );
}

#[test]
fn typed_metadata_exposes_the_static_signature() {
    use scarp::types::{FunctionEffect, PrimitiveType, TypeKind};

    let program = scarp::compile("print(type_of(10));").unwrap();
    let signature = program
        .typed_expressions()
        .find_map(|expression| expression.nodes().find_map(|node| node.call_signature))
        .expect("type_of signature");
    assert_eq!(
        program.type_registry().get(signature),
        Some(&TypeKind::Function {
            parameters: vec![PrimitiveType::Integer.id()].into(),
            result: PrimitiveType::String.id(),
            effect: FunctionEffect::Pure,
        })
    );
}

#[test]
fn retains_effect_and_unit_restrictions_during_static_resolution() {
    assert_eq!(
        scarp::compile("pure funcra describe() -> string { return type_of(read_line()); }")
            .unwrap_err()
            .kind,
        DiagnosticKind::ImpureFunction
    );
    assert_eq!(
        scarp::compile("funcra empty() -> unit { return; } print(type_of(empty()));")
            .unwrap_err()
            .kind,
        DiagnosticKind::InvalidReturn
    );
}

#[test]
fn native_subset_rejects_string_valued_introspection() {
    assert_eq!(
        scarp::c_backend::emit_c("print(type_of(10));")
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );
}

#[test]
fn input_operand_is_not_read() {
    let mut input = std::io::Cursor::new(b"Scarp\n");
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_input(
        "print(type_of(read_line()));",
        &mut input,
        &mut out,
        &mut err,
    )
    .unwrap();
    assert_eq!(out, b"string\n");
    assert!(err.is_empty());
    assert_eq!(input.position(), 0);
}

#[test]
fn introspection_works_in_defaults_contracts_and_mutable_bindings() {
    assert_eq!(
        output(
            r#"
            pure funcra describe(n: integer, label: string = type_of(n)) -> string
                needs type_of(n) == "integer";
                ensures type_of(result) == "string";
            {
                return label;
            }
            var n = 1;
            n = 2;
            print(describe(n));
            print(describe(n, "explicit"));
            print(type_of(n));
        "#,
        ),
        "integer\nexplicit\ninteger\n"
    );
}

#[test]
fn imported_generic_function_and_entry_operand_use_linked_types() {
    use scarp::modules::{self, MemorySourceLoader, ModuleLimits};

    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "main.srp",
            r#"
                import "lib.srp" as lib;
                print(lib.describe(7));
                print(lib.describe("Scarp"));
                print(type_of(lib.number()));
            "#,
        )
        .unwrap();
    loader
        .insert(
            "lib.srp",
            r#"
                pub pure funcra describe<T>(value: T) -> string {
                    return type_of(value);
                }
                pub pure funcra number() -> integer { return 5; }
            "#,
        )
        .unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, scarp::ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, b"integer\nstring\ninteger\n");
    assert!(err.is_empty());
}

#[test]
fn type_name_obeys_cumulative_text_budget() {
    use scarp::{ExecutionOptions, RunError};

    let source = "print(type_of(10)); print(type_of(true));";
    let options = ExecutionOptions {
        max_text_bytes: 13,
        ..ExecutionOptions::default()
    };
    let mut out = Vec::new();
    let error = scarp::run_with_options(source, &mut out, options).unwrap_err();
    assert!(matches!(
        error,
        RunError::Diagnostic(diagnostic) if diagnostic.kind == DiagnosticKind::TextConstruction
    ));
    assert!(out.is_empty());
    let options = ExecutionOptions {
        max_text_bytes: 14,
        ..ExecutionOptions::default()
    };
    scarp::run_with_options(source, &mut out, options).unwrap();
    assert_eq!(out, b"integer\nboolean\n");
}

#[test]
fn example_matches_its_golden_output() {
    assert_eq!(
        output(include_str!("../examples/type_introspection.srp")),
        include_str!("../examples/type_introspection.stdout")
    );
}
