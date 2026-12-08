use scarp::diagnostics::DiagnosticKind as Kind;

const HELPERS: &str = r#"
pure funcra blank<T>() -> list<T> { return [list: <T>]; }
pure funcra vacant<K: MapKey, V>() -> map<K,V> { return [map: <K,V>]; }
pure funcra empty<T>() -> array<T,0> { return [array: <T>]; }
"#;

fn source(body: &str) -> String {
    format!("{HELPERS}\n{body}")
}

#[test]
fn normal_shape_kind_and_call_diagnostics_remain_authoritative() {
    for (body, kind) in [
        (
            "bind bad: list<list<integer>> = list_push(blank::<list<boolean>>(), blank::<boolean>());",
            Kind::TypeMismatch,
        ),
        (
            "bind bad: array<list<integer>,3> = array_fill(blank::<integer>(), 2);",
            Kind::TypeMismatch,
        ),
        (
            "bind bad: list<list<integer>> = list_reverse([list: <list<integer>>], 0);",
            Kind::CallArguments,
        ),
        (
            "bind bad: list<integer> = list_reverse(items: [list: <integer>]);",
            Kind::CallArguments,
        ),
    ] {
        let diagnostic = scarp::compile(&source(body)).unwrap_err();
        assert_eq!(diagnostic.kind, kind, "{diagnostic:?}");
    }
}

#[test]
fn unsafe_inverse_context_is_not_inferred_and_user_functions_keep_precedence() {
    for body in [
        "bind no_result_annotation = list_reverse(blank());",
        "bind no_input_length: array<integer,0> = array_concat(empty(), empty());",
        "bind no_value_type: list<integer> = map_keys(vacant());",
    ] {
        let diagnostic = scarp::compile(&source(body)).unwrap_err();
        assert_eq!(diagnostic.kind, Kind::GenericArguments, "{diagnostic:?}");
        assert!(diagnostic.message.contains("cannot infer type parameter"));
    }

    let script = source(
        "pure funcra list_push(x: list<string>, y: list<integer>) -> list<list<boolean>> {
            return [list: <list<boolean>>];
         }
         bind items: list<list<boolean>> = list_push(blank(), blank());
         print(list_len(items));",
    );
    let mut out = Vec::new();
    scarp::run(&script, &mut out).unwrap();
    assert_eq!(out, b"0\n");
}
