use scarp::diagnostics::DiagnosticKind;

const DEFS: &str = r#"
pure funcra vacant<T>() -> list<T> { return [list:<T>]; }
pure funcra pick<T>(values: list<T> = [list:<T>]) -> T { return values[0]; }
"#;

fn run(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(&format!("{DEFS}{source}"), &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn known_collection_receivers_select_exact_value_types_without_result_annotations() {
    assert_eq!(
        run(r#"
            bind rows = [list: [list:"old"]];
            bind appended = list_push(rows, vacant());
            bind replaced = list_set(rows, 0, vacant());
            bind fields = [array: [list:1]];
            bind fallback = array_get_or(fields, 4, vacant());
            bind updated = array_set(fields, 0, vacant());
            bind by_name = [map: "one": [list:true]];
            bind by_name_new = map_set(by_name, "none", vacant());
            bind defaulted = map_get_or(by_name, "none", vacant());
            print(list_len(appended), list_len(appended[1]), list_len(replaced[0]), list_len(rows[0]));
            print(list_len(fallback), list_len(updated[0]), list_len(fields[0]));
            print(map_len(by_name_new), list_len(defaulted), map_len(by_name));
        "#),
        "2 0 0 1\n0 0 1\n2 0 1\n"
    );
}

#[test]
fn known_receivers_project_index_and_key_lanes_independently() {
    assert_eq!(
        run(r#"
            funcra static_checks() -> unit {
                bind a = [array: 4, 9];
                bind l = [list: true];
                bind m = [map: "key": 8];
                bind a_get = array_get(a, pick());
                bind a_swap = array_swap(a, pick(), pick());
                bind l_get = list_get(l, pick());
                bind l_swap = list_swap(l, pick(), pick());
                bind l_remove = list_remove(l, pick());
                bind m_get = map_get(m, pick());
                bind m_contains = map_contains(m, pick());
                bind m_remove = map_remove(m, pick());
                bind m_set = map_set(m, pick(), pick());
            }
            print("checked");
        "#),
        "checked\n"
    );
}

#[test]
fn nested_partially_known_receiver_from_a_projection_supplies_its_value_type() {
    assert_eq!(
        run(r#"
            record Store { map: map<string, list<integer>> }
            bind s = new Store { map: [map: "one": [list:3]] };
            bind updated = map_set(s->map, "empty", vacant());
            print(list_len(map_get_or(updated, "empty", vacant())));
        "#),
        "0\n"
    );
}

#[test]
fn invalid_receivers_explicit_conflicts_and_user_shadowing_are_unchanged() {
    let kind = |source: &str| scarp::compile(&format!("{DEFS}{source}")).unwrap_err().kind;
    assert_eq!(
        kind("print(list_set([list:3], pick::<string>(), 9));"),
        DiagnosticKind::TypeMismatch,
    );
    assert_eq!(
        kind("print(array_get(5, 1));"),
        DiagnosticKind::TypeMismatch
    );
    assert_eq!(
        kind("print(array_get([array:5], position: 0));"),
        DiagnosticKind::CallArguments
    );
    assert_eq!(
        kind("print(list_push(pick(), vacant()));"),
        DiagnosticKind::GenericArguments
    );
    assert_eq!(
        run(r#"
            pure funcra list_push(seed: integer, xs: list<string>) -> integer {
                return seed + list_len(xs);
            }
            print(list_push(5, vacant()));
        "#),
        "5\n"
    );
}
