use scarp::diagnostics::DiagnosticKind;

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn infers_scalar_binding_and_expression_types() {
    assert_eq!(
        output(r#"
            bind n = 10;
            print(type_of(n));
            print(type_of(10 + 20));
            print(type_of(3.14));
            print(type_of("Scarp"));
            print(type_of(true));
            print(type_of(0.25d));
            print(type_of(type_of(n)));
        "#),
        "integer\ninteger\nfloat\nstring\nboolean\ndecimal\nstring\n"
    );
}

#[test]
fn preserves_structural_types() {
    assert_eq!(
        output(r#"
            bind pair = (10, "Scarp");
            bind names = [list: <string>];
            bind matrix: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0]];
            print(type_of(pair));
            print(type_of(names));
            print(type_of(matrix));
        "#),
        "tuple<integer, string>\nlist<string>\ntensor<float, 2, 2>\n"
    );
}

#[test]
fn does_not_evaluate_the_operand() {
    assert_eq!(output("print(type_of(1 / 0));"), "integer\n");
}

#[test]
fn specializes_generic_type_names() {
    assert_eq!(
        output(r#"
            pure funcra describe<T>(value: T) -> string {
                return type_of(value);
            }
            print(describe(100));
            print(describe("Scarp"));
        "#),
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
    assert!(scarp::check("print(type_of(missing));").is_err());
    assert!(scarp::check("print(type_of(1 + true));").is_err());
}

#[test]
fn preserves_user_function_shadowing() {
    assert_eq!(
        output(r#"
            pure funcra type_of(value: integer) -> string {
                return "user";
            }
            print(type_of(1));
        "#),
        "user\n"
    );
}
