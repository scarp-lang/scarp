use scarp::diagnostics::DiagnosticKind as Kind;

const PRELUDE: &str = r#"
    pure funcra blank<T>() -> list<T> { return [list: <T>]; }
    pure funcra count<T>(items: list<T>, example: T) -> integer {
        return list_len(items);
    }
    pure funcra tuple_count<T>(parts: tuple<list<T>, T>) -> integer {
        return list_len(parts[0]);
    }
    pure funcra same<T>(first: T, second: T) -> T { return first; }
"#;

fn run(body: &str) -> String {
    let mut output = Vec::new();
    scarp::run(&format!("{PRELUDE}{body}"), &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

fn rejects(body: &str, kind: Kind, detail: &str) {
    let diagnostic = scarp::compile(&format!("{PRELUDE}{body}")).unwrap_err();
    assert_eq!(diagnostic.kind, kind, "{diagnostic:?}");
    assert!(diagnostic.message.contains(detail), "{diagnostic:?}");
}

#[test]
fn a_later_literal_grounds_a_nested_producer_without_a_result_annotation() {
    assert_eq!(
        run(r#"print(count(blank(), 7), count(blank(), "merit"));"#),
        "0 0\n"
    );
}

#[test]
fn a_reordered_named_binding_provides_the_parameter_type() {
    assert_eq!(
        run("bind example = true; print(count(example: example, items: blank()));"),
        "0\n"
    );
}

#[test]
fn a_concrete_member_grounds_another_member_of_the_same_tuple() {
    assert_eq!(run("print(tuple_count((blank(), (true))));"), "0\n");
}

#[test]
fn both_conditional_branches_receive_the_sibling_witness_context() {
    assert_eq!(
        run("print(count(if false { blank() } else { blank() }, 0));"),
        "0\n"
    );
}

#[test]
fn option_and_result_witnesses_use_their_declared_type_even_for_inactive_cases() {
    let source = r#"
        pure funcra none<T>() -> option<T> { return new option<T>::None(); }
        pure funcra failure<T, E>(reason: E) -> result<T, E> {
            return new result<T, E>::Err(reason);
        }
        bind absent = same(none(), new option<string>::Some("different case"));
        bind rejected = same(failure("message"), new result<integer, string>::Ok(12));
        match on absent { case None { print("none"); } case Some(_) { print("wrong"); } }
        match on rejected { case Ok(_) { print("wrong"); } case Err(reason) { print(reason); } }
    "#;
    assert_eq!(run(source), "none\nmessage\n");
}

#[test]
fn explicit_arguments_remain_authoritative() {
    rejects(
        "print(count::<boolean>(blank(), 7));",
        Kind::TypeMismatch,
        "expected boolean, found integer",
    );
    rejects(
        "print(count(blank::<boolean>(), 7));",
        Kind::GenericArguments,
        "conflicting types for T",
    );
}

#[test]
fn inference_does_not_guess_without_evidence_for_the_missing_type() {
    rejects(
        "print(same(blank(), blank()));",
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
}

#[test]
fn projected_context_does_not_validate_an_ill_typed_constructor_payload() {
    rejects(
        r#"
        pure funcra absent<T>() -> option<T> { return new option<T>::None(); }
        bind item = same(absent(), new option<integer>::Some("not an integer"));
        "#,
        Kind::TypeMismatch,
        "expected integer, found string",
    );
}
