use scarp::diagnostics::DiagnosticKind;

const DEFS: &str = r#"
pure funcra empty_list<T>() -> list<T> { return [list:<T>]; }
pure funcra empty_map<T>() -> map<string,T> { return [map:<string,T>]; }
pure funcra empty_array<T>() -> array<T,0> { return [array:<T>]; }
pure funcra pick<T>(values:list<T>=[list:<T>])->T { return values[0]; }
"#;

fn run(source: &str) -> String {
    let mut out = Vec::new();
    scarp::run(&format!("{DEFS}{source}"), &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

fn diagnostic(source: &str) -> DiagnosticKind {
    scarp::compile(&format!("{DEFS}{source}")).unwrap_err().kind
}

#[test]
fn fully_known_elements_can_infer_list_and_map_receivers() {
    assert_eq!(
        run(r#"
            bind pushed = list_push(empty_list(), "hi");
            bind updated = map_set(empty_map(), "new", 9);
            bind fallback = map_get_or(empty_map(), "missing", true);
            print(pushed[0], map_get_or(updated, "new", 0), fallback);
        "#),
        "hi 9 true\n"
    );
}

#[test]
fn concatenation_recovers_only_the_exact_complementary_length() {
    assert_eq!(
        run(r#"
            bind a: array<integer,2> = array_concat(empty_array(), [array: 4, 9]);
            bind b: array<string,1> = array_concat([array: "row"], empty_array());
            print(a[0], a[1], b[0]);
        "#),
        "4 9 row\n"
    );
}

#[test]
fn map_fallback_uses_a_known_result_only_if_the_key_is_also_known() {
    assert_eq!(
        run(r#"
            funcra hidden() -> unit {
                bind result: boolean = map_get_or(empty_map(), "key", pick());
                bind changed = list_set(empty_list(), pick(), 42);
            }
            print("checked");
        "#),
        "checked\n"
    );
    assert_eq!(
        diagnostic("bind result: boolean = map_get_or(empty_map(), pick(), pick());"),
        DiagnosticKind::GenericArguments,
    );
}

#[test]
fn underdetermined_types_and_impossible_lengths_stay_uninferred() {
    for source in [
        "print(map_remove(empty_map(), \"only a key\"));",
        "print(list_push(empty_list(), pick()));",
        "bind x: array<integer,0> = array_concat(empty_array(), empty_array());",
        "bind x: array<integer,1> = array_concat([array:1,2], empty_array());",
    ] {
        assert_eq!(
            diagnostic(source),
            DiagnosticKind::GenericArguments,
            "{source}"
        );
    }
}

#[test]
fn output_compatibility_and_eager_order_are_still_checked() {
    assert_eq!(
        run(r#"
            funcra key() -> string { print("key"); return "k"; }
            funcra fallback() -> string { print("fallback"); return "v"; }
            print(map_get_or(empty_map(), key(), fallback()));
        "#),
        "key\nfallback\nv\n"
    );
    assert_eq!(
        diagnostic("bind x: list<boolean> = list_push(empty_list(), 1);"),
        DiagnosticKind::TypeMismatch,
    );
}
