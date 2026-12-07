use scarp::{compile, interpreter::execute};

fn run(source: &str) -> String {
    let program = compile(source).unwrap();
    let mut output = Vec::new();
    execute(&program, &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn immutable_collection_aliases_compare_equal_without_changing_fallback() {
    assert_eq!(
        run(r#"
            bind a = [array: "old", "tail"];
            bind a_alias = a;
            print(a == a_alias, a != a_alias, a == [array: "old", "tail"]);
            print(a == array_set(a_alias, 0, "changed"));

            bind l = [list: [array: "old"], [array: "tail"]];
            bind l_alias = l;
            print(l == l_alias, l != l_alias, l == [list: [array: "old"], [array: "tail"]]);
            print(l == list_set(l_alias, 1, [array: "changed"]));

            bind m = [map: 1: "old", 2: "tail"];
            bind m_alias = m;
            print(m == m_alias, m != m_alias, m == [map: 2: "tail", 1: "old"]);
            print(m == map_set(m_alias, 2, "changed"));
        "#),
        "true false true\nfalse\ntrue false true\nfalse\ntrue false true\nfalse\n"
    );
}

#[test]
fn numeric_equality_uses_visible_windows_and_preserves_signed_zero() {
    assert_eq!(
        run(r#"
            bind base = [-0.0, 1.0, 0.0];
            bind first = window(base, 0, 1);
            bind second = window(base, 1, 1);
            bind third = window(base, 2, 1);
            print(first == second, first != second, first == third, first);
            print([array: -0.0] == [array: 0.0]);
            print([list: -0.0] == [list: 0.0]);
            print([map: 1: -0.0] == [map: 1: 0.0]);
        "#),
        "false true true [-0.0]\ntrue\ntrue\ntrue\n"
    );
}

#[test]
fn empty_collections_compare_by_structural_type_as_before() {
    use scarp::{
        diagnostics::DiagnosticKind,
        value::{ArrayValue, ListValue, ValueType},
    };

    let ints = ArrayValue::new(ValueType::Integer, Vec::new()).unwrap();
    assert_eq!(
        ints,
        ArrayValue::new(ValueType::Integer, Vec::new()).unwrap()
    );
    assert_ne!(
        ints,
        ArrayValue::new(ValueType::Boolean, Vec::new()).unwrap()
    );
    let lists = ListValue::new(ValueType::Integer, Vec::new()).unwrap();
    assert_eq!(
        lists,
        ListValue::new(ValueType::Integer, Vec::new()).unwrap()
    );
    assert_ne!(
        lists,
        ListValue::new(ValueType::Boolean, Vec::new()).unwrap()
    );
    let error =
        compile("print([map: <integer, string>] == [map: <string, integer>]);").unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TypeMismatch);
}
