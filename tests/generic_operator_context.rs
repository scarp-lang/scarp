use scarp::diagnostics::DiagnosticKind;

const PREFACE: &str = r#"
pure funcra vacancy<T>() -> list<T> { return [list: <T>]; }
pure funcra pick<T>(values: list<T> = [list:<T>]) -> T { return values[0]; }
"#;

fn run(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(&format!("{PREFACE}{source}"), &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn error(source: &str) -> scarp::diagnostics::Diagnostic {
    scarp::compile(&format!("{PREFACE}{source}")).unwrap_err()
}

#[test]
fn comparison_operands_provide_symmetric_exact_context() {
    assert_eq!(
        run(r#"
            bind labels: list<string> = [list:<string>];
            bind numbers: list<integer> = [list: 4, 9];
            print(vacancy() == labels, numbers != vacancy(), vacancy() == [list: "Scarp"]);
            print(vacancy() == (if false { [list: "known"] } else { [list:<string>] }));
        "#),
        "true true false\ntrue\n"
    );
}

#[test]
fn scalar_operator_context_flows_through_chains_and_fixed_shifts() {
    assert_eq!(
        run(r#"
            funcra hidden() -> integer {
                bind from_annotation: integer = -((pick() + pick()) * pick());
                bind from_rhs = 5 - (pick() + 7);
                bind from_nested_rhs = pick() - (2 + 2);
                bind from_order = pick() > 4;
                bind from_modulus = 23 % pick();
                bind shifted: u32 = pick() << pick();
                bind complemented: u32 = ~pick();
                return from_annotation + from_rhs + from_nested_rhs + from_modulus;
            }
            print("ready");
        "#),
        "ready\n"
    );
}

#[test]
fn asymmetric_string_multiplication_uses_result_or_known_left() {
    assert_eq!(
        run(r#"
            funcra hidden() -> unit {
                bind annotated: string = pick() * pick();
                bind known_left = "x" * pick();
                bind known_rhs = pick() + "x";
            }
            print("ready");
        "#),
        "ready\n"
    );
}

#[test]
fn ambiguous_count_comparison_and_tensor_results_do_not_invent_types() {
    let cases = [
        "print(pick() * 3);",
        "print(pick() << 2);",
        "bind known: boolean = vacancy() == vacancy();",
        "bind known: tensor<float, 2> = pick() + pick();",
    ];
    for source in cases {
        let diagnostic = error(source);
        assert_eq!(
            diagnostic.kind,
            DiagnosticKind::GenericArguments,
            "{source}"
        );
        assert!(diagnostic.message.contains("T"), "{source}: {diagnostic:?}");
    }
}

#[test]
fn concrete_conflicts_and_explicit_types_keep_normal_diagnostics() {
    assert_eq!(
        error("print(2 < pick::<string>());").kind,
        DiagnosticKind::TypeMismatch
    );
    assert_eq!(
        error("print(2 + pick::<string>());").kind,
        DiagnosticKind::TypeMismatch
    );
    assert_eq!(
        error("print(2 + \"no\");").kind,
        DiagnosticKind::TypeMismatch
    );
    assert_eq!(
        error("print(vacancy() == vacancy::<string>());").kind,
        DiagnosticKind::GenericArguments
    );
}

#[test]
fn exact_operand_facts_do_not_evaluate_effectful_siblings_early() {
    assert_eq!(
        run(r#"
            funcra label(value: string) -> list<string> {
                print(value);
                return [list:<string>];
            }
            print(vacancy() == label("right"));
            print(label("left") == vacancy());
        "#),
        "right\ntrue\nleft\ntrue\n"
    );
}
