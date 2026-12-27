use scarp::diagnostics::DiagnosticKind as Kind;

const DECLARATIONS: &str = r#"
    pure funcra empty_list<T>() -> list<T> { return [list: <T>]; }
    pure funcra empty_array<T>() -> array<T, 0> { return [array: <T>]; }
    pure funcra empty_map<K: MapKey, V>() -> map<K, V> { return [map: <K, V>]; }
    pure funcra left<T>(a: T, b: T) -> T { return a; }
"#;

fn run(body: &str) -> String {
    let mut out = Vec::new();
    scarp::run(&format!("{DECLARATIONS}{body}"), &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn a_typed_empty_list_witnesses_a_nested_generic_result() {
    let body = r#"
        bind result = left(empty_list(), [list: <integer>]);
        assert(result == [list: <integer>]);
        print(list_len(result));
    "#;
    assert_eq!(run(body), "0\n");
}

#[test]
fn a_typed_empty_array_witness_preserves_nominal_payload_and_zero_length() {
    let body = r#"
        record Entry { id: integer }
        bind result = left(empty_array(), [array: <record Entry>]);
        assert(result == [array: <record Entry>]);
        print(array_len(result));
    "#;
    assert_eq!(run(body), "0\n");
}

#[test]
fn an_empty_map_witness_supplies_both_arguments_inside_a_return() {
    let body = r#"
        pure funcra make() -> tuple<map<string, option<integer>>, integer> {
            bind map = left(empty_map(), [map: <string, option<integer>>]);
            return (map, map_len(map));
        }
        bind (map, size) = make();
        assert(map == [map: <string, option<integer>>]);
        print(size);
    "#;
    assert_eq!(run(body), "0\n");
}

#[test]
fn a_typed_empty_witness_does_not_override_an_explicit_argument() {
    let body = "bind result = left(empty_list::<boolean>(), [list: <integer>]);";
    let error = scarp::compile(&format!("{DECLARATIONS}{body}")).unwrap_err();
    assert_eq!(error.kind, Kind::GenericArguments);
    assert!(error.message.contains("conflicting types for T"));
}

#[test]
fn two_ungrounded_empty_producers_still_require_explicit_arguments() {
    let body = "bind result = left(empty_map(), empty_map());";
    let error = scarp::compile(&format!("{DECLARATIONS}{body}")).unwrap_err();
    assert_eq!(error.kind, Kind::GenericArguments);
    assert!(error.message.contains("cannot infer type parameter K"));
}
