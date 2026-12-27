use scarp::diagnostics::DiagnosticKind as Kind;

fn evaluate(source: &str) -> Vec<u8> {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    output
}

#[test]
fn option_uses_the_bind_annotation_not_the_functions_success_type() {
    let source = r#"
        pure funcra missing<T>() -> option<T> { return new option<T>::None(); }
        pure funcra local(flag: boolean) -> option<string> {
            bind n: integer = (if flag { missing() } else { new option<integer>::Some(42) })?;
            assert(n == 42);
            return new option<string>::Some("continued");
        }
        match on local(true) {
            case None { print("early"); }
            case Some(text) { print(text); }
        }
        match on local(false) {
            case None { print("unexpected"); }
            case Some(text) { print(text); }
        }
    "#;
    assert_eq!(evaluate(source), b"early\ncontinued\n");
}

#[test]
fn result_guides_both_parameters_of_a_nested_producer() {
    let source = r#"
        pure funcra reject<T, E>(detail: E) -> result<T, E> {
            return new result<T, E>::Err(detail);
        }
        pure funcra pass<T>(value: T) -> T { return value; }
        pure funcra wrap() -> result<boolean, string> {
            bind number: integer = pass(reject("kept"))?;
            return new result<boolean, string>::Ok(number == 1);
        }
        match on wrap() {
            case Ok(_) { print("unexpected"); }
            case Err(reason) { print(reason); }
        }
    "#;
    assert_eq!(evaluate(source), b"kept\n");
}

#[test]
fn explicit_input_mutability_and_failure_type_checks_remain_authoritative() {
    let option_setup = "pure funcra missing<T>() -> option<T> { return new option<T>::None(); }";
    let explicit_mismatch = format!(
        "{option_setup}
         pure funcra local() -> option<string> {{
             bind value: integer = missing::<boolean>()?;
             return new option<string>::None();
         }}"
    );
    let error = scarp::compile(&explicit_mismatch).unwrap_err();
    assert!(error
        .to_string()
        .contains("expected integer, found boolean"));

    let wrong_family = r#"
        pure funcra local() -> option<string> {
            bind value: integer = new result<integer, string>::Ok(4)?;
            return new option<string>::Some("expected");
        }
    "#;
    let error = scarp::compile(wrong_family).unwrap_err();
    assert_eq!(error.kind, Kind::InvalidReturn);

    let wrong_error = r#"
        pure funcra local() -> result<boolean, string> {
            bind value: integer = new result<integer, boolean>::Err(false)?;
            return new result<boolean, string>::Ok(true);
        }
    "#;
    let error = scarp::compile(wrong_error).unwrap_err();
    assert_eq!(error.kind, Kind::InvalidReturn);

    let mutable = format!(
        "{option_setup}
         pure funcra local() -> option<string> {{
             var value: integer = missing::<integer>()?;
             return new option<string>::None();
         }}"
    );
    let error = scarp::compile(&mutable).unwrap_err();
    assert!(error
        .to_string()
        .contains("propagation binding must use bind, not var"));
}

#[test]
fn unannotated_success_still_does_not_guess_the_outer_success_type() {
    let source = r#"
        pure funcra missing<T>() -> option<T> { return new option<T>::None(); }
        pure funcra local() -> option<integer> {
            bind value = missing()?;
            return new option<integer>::Some(9);
        }
    "#;
    let error = scarp::compile(source).unwrap_err();
    assert!(error.to_string().contains("cannot infer type parameter T"));
}
