use scarp::diagnostics::DiagnosticKind;

const PRELUDE: &str = r#"
pure funcra blank<T>() -> list<T> { return [list: <T>]; }
pure funcra missing<T>() -> option<T> { return new option<T>::None(); }
pure funcra id<T>(value: T) -> T { return value; }
pure funcra pair<A, B>(a: A, b: B) -> tuple<A, B> { return (a, b); }
pure funcra same<T>(a: T, b: T) -> T { return a; }
pure funcra make_list<T>(value: T) -> list<T> { return [list: value]; }
pure funcra count<T>(items: list<T>, example: T) -> integer { return list_len(items); }
pure funcra limited<T: Numeric>(value: T) -> T { return value; }
pure funcra keyed<T: MapKey>(key: T) -> T { return key; }
pure funcra takes_flag<T>(value: T, flag: boolean) -> T { return value; }
pure funcra defaulted<T>(value: T, flag: boolean) -> T { return value; }
record Receipt { value: integer }
pure funcra receipt() -> record Receipt { return new Receipt { value: 7 }; }
"#;

fn executes(body: &str, expected: &str) {
    let mut out = Vec::new();
    let source = format!("{PRELUDE}\n{body}");
    scarp::run(&source, &mut out).unwrap_or_else(|error| panic!("{body}: {error:?}"));
    assert_eq!(String::from_utf8(out).unwrap(), expected, "{body}");
}

fn rejects(body: &str) {
    let source = format!("{PRELUDE}\n{body}");
    let diagnostic = scarp::compile(&source).expect_err(body);
    assert!(
        matches!(
            diagnostic.kind,
            DiagnosticKind::GenericArguments
                | DiagnosticKind::TypeMismatch
                | DiagnosticKind::CallArguments
        ),
        "{body}: {diagnostic:?}"
    );
}

#[test]
fn bare_parameter_accepts_complete_literal_witnesses() {
    for body in [
        r#"print(list_len(same(blank(), [list: 1, 2])));"#,
        r#"print(list_len(same(blank(), [list: true, false])));"#,
        r#"print(list_len(same(blank(), [list: "a", "b"])));"#,
        r#"print(list_len(same(blank(), [list: [list: 1]])));"#,
        r#"print(list_len(same(blank(), [list: [array: 1, 2]])));"#,
        r#"print(list_len(same(blank(), [list: ("a", true)])));"#,
        r#"print(list_len(same(blank(), [list: [map: "a": 1]])));"#,
        r#"print(list_len(same(blank(), ([list: 1, 2]))));"#,
        r#"print(list_len(same(b: [list: 1, 2], a: blank())));"#,
        r#"print(list_len(same(blank(), [list: receipt()])));"#,
    ] {
        executes(body, "0\n");
    }
}

#[test]
fn implicit_generic_results_are_contextual_witnesses() {
    for body in [
        r#"print(count(blank(), id(1)));"#,
        r#"print(count(blank(), id(true)));"#,
        r#"print(count(blank(), id("word")));"#,
        r#"print(count(blank(), id(1.5)));"#,
        r#"print(count(blank(), id(id(1))));"#,
        r#"print(count(blank(), id(value: true)));"#,
        r#"print(count(blank(), pair(1, true)[1]));"#,
        r#"print(count(blank(), pair(b: "word", a: 1)[1]));"#,
        r#"print(list_len(same(blank(), make_list(1))));"#,
        r#"print(list_len(same(blank(), make_list(id("word")))));"#,
        r#"print(count(blank(), limited(1)));"#,
        r#"print(count(blank(), keyed("word")));"#,
        r#"print(count(blank(), takes_flag(1, true)));"#,
        r#"print(count(blank(), takes_flag(flag: true, value: 1)));"#,
        r#"print(count(blank(), defaulted(1, true)));"#,
        r#"print(count(blank(), id(receipt())->value));"#,
    ] {
        executes(body, "0\n");
    }
}

#[test]
fn independently_known_conditional_branches_ground_earlier_arguments() {
    for body in [
        r#"print(count(blank(), if true { 1 } else { 2 }));"#,
        r#"print(count(blank(), if false { true } else { false }));"#,
        r#"print(count(blank(), if true { id(1) } else { id(2) }));"#,
        r#"print(list_len(same(blank(), if true { [list: 1] } else { [list: 2] })));"#,
        r#"print(count(blank(), if true { id("a") } elif false { "b" } else { "c" }));"#,
        r#"print(count(blank(), (if false { 1 } else { 2 })));"#,
    ] {
        executes(body, "0\n");
    }
}

#[test]
fn unsupported_inference_never_makes_an_invalid_call_legal() {
    for body in [
        r#"print(count(blank(), limited(true)));"#,
        r#"print(count(blank(), takes_flag(1, "not a flag")));"#,
        r#"print(count(blank(), id::<integer>("wrong")));"#,
        r#"print(count(blank(), if true { 1 } else { false }));"#,
        r#"print(count(blank(), id(blank())));"#,
        r#"print(same(blank(), blank()));"#,
        r#"print(count(blank(), keyed([list: 1])));"#,
        r#"print(count(blank(), takes_flag(value: 1, value: 2)));"#,
        r#"print(count(blank(), id(unknown_variable)));"#,
    ] {
        rejects(body);
    }
}

#[test]
fn ordinary_type_checking_still_handles_a_late_error() {
    let source = format!(
        "{PRELUDE}\nprint(count(blank::<integer>(), takes_flag(1, false)));\n\
         print(count(blank(), id::<integer>(true)));"
    );
    let diagnostic = scarp::compile(&source).unwrap_err();
    assert_eq!(diagnostic.kind, DiagnosticKind::TypeMismatch);
    assert!(
        diagnostic.message.contains("expected integer"),
        "{diagnostic:?}"
    );
}
#[test]
fn list_mutators_propagate_receiver_and_element_types() {
    for body in [
        r#"print(list_len(list_push(blank(), 7)));"#,
        r#"print(list_len(list_push(blank(), id(true))));"#,
        r#"print(list_len(list_push(blank(), [list: "a"])));"#,
        r#"print(list_len(list_push([list: [list: 1]], blank())));"#,
        r#"bind x: list<integer> = list_reverse(blank()); print(list_len(x));"#,
        r#"bind x: list<integer> = list_push(blank(), 3); print(list_len(x));"#,
        r#"bind x: list<list<boolean>> = list_push(blank(), blank()); print(list_len(x));"#,
    ] {
        let expected = if body.contains("list_reverse") {
            "0\n"
        } else if body.contains("[list: [list: 1]]") {
            "2\n"
        } else {
            "1\n"
        };
        executes(body, expected);
    }
}

#[test]
fn map_mutators_propagate_key_and_value_types() {
    for body in [
        r#"pure funcra empty<K: MapKey, V>() -> map<K,V> { return [map: <K,V>]; }
           bind x = map_set(empty(), "a", 7); print(map_len(x));"#,
        r#"pure funcra empty<K: MapKey, V>() -> map<K,V> { return [map: <K,V>]; }
           bind x = map_set(empty(), 1, id(true)); print(map_len(x));"#,
        r#"pure funcra empty<K: MapKey, V>() -> map<K,V> { return [map: <K,V>]; }
           bind x: map<string, list<integer>> = map_set(empty(), "a", blank()); print(map_len(x));"#,
        r#"bind x = map_set([map: "a": [list: 1]], "b", blank()); print(map_len(x)-1);"#,
    ] {
        executes(body, "1\n");
    }
}

#[test]
fn lookup_can_infer_receiver_from_known_key_and_fallback() {
    for body in [
        r#"pure funcra empty<K: MapKey,V>() -> map<K,V> { return [map: <K,V>]; }
           print(map_get_or(empty(), "a", 7));"#,
        r#"pure funcra empty<K: MapKey,V>() -> map<K,V> { return [map: <K,V>]; }
           print(map_get_or(empty(), 1, id(7)));"#,
        r#"pure funcra empty<K: MapKey,V>() -> map<K,V> { return [map: <K,V>]; }
           bind x: integer = map_get_or(empty(), 1, 7); print(x);"#,
    ] {
        executes(body, "7\n");
    }
}
