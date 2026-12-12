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
            print(type_of(read_line()));
        "#,
        ),
        "integer\nstring\n"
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
    for source in ["print(type_of());", "print(type_of(1, 2));"] {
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
    assert!(scarp::check(
        "pure funcra describe() -> string { return type_of(read_line()); }"
    )
    .is_err());
    assert!(scarp::check(
        "funcra empty() -> unit { return; } print(type_of(empty()));"
    )
    .is_err());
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
