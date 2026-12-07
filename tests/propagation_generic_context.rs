use scarp::diagnostics::DiagnosticKind;

const HELPERS: &str = r#"
    pure funcra missing<T>() -> option<T> { return new option<T>::None(); }
    pure funcra reject<T,E>(error:E) -> result<T,E> { return new result<T,E>::Err(error); }
"#;

#[test]
fn typed_option_propagation_infers_the_inner_success_not_the_outer_result() {
    let source = format!(
        "{HELPERS}
        pure funcra convert(select: boolean) -> option<string> {{
            bind item: integer = (if select {{ new option<integer>::Some(6) }} else {{ missing() }})?;
            assert(item == 6);
            return new option<string>::Some(\"selected\");
        }}
        print(convert(true));
        print(convert(false));"
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(
        out,
        b"new option<string>::Some(\"selected\")\nnew option<string>::None()\n"
    );
}

#[test]
fn typed_result_propagation_uses_success_annotation_and_enclosing_error() {
    let source = format!(
        "{HELPERS}
        pure funcra fail<T,E>() -> result<T,E> {{
            return new result<T,E>::Err([list:<E>][0]);
        }}
        pure funcra convert(select: boolean) -> result<string,integer> {{
            bind item: boolean = if select {{ reject(23) }} else {{ fail() }}?;
            return new result<string,integer>::Ok(\"not selected\");
        }}
        print(convert(true));"
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"new result<string, integer>::Err(23)\n");
}

#[test]
fn context_does_not_replace_existing_propagation_type_checks() {
    let cases = [
        (
            "pure funcra f()->option<string> { bind item = missing()?; return new option<string>::None(); }",
            DiagnosticKind::GenericArguments,
        ),
        (
            "pure funcra f()->option<string> { bind item: integer = missing::<boolean>()?; return new option<string>::None(); }",
            DiagnosticKind::TypeMismatch,
        ),
        (
            "pure funcra f()->result<string,integer> { bind item: boolean = reject(\"wrong\")?; return new result<string,integer>::Ok(\"\"); }",
            DiagnosticKind::InvalidReturn,
        ),
        (
            "pure funcra f()->integer { bind item: integer = missing::<integer>()?; return item; }",
            DiagnosticKind::InvalidReturn,
        ),
    ];
    for (body, expected) in cases {
        let source = format!("{HELPERS}{body}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, expected, "{source}: {error}");
    }
}
