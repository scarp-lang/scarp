use scarp::diagnostics::DiagnosticKind;

const HELPERS: &str = r#"
pure funcra blank<T>() -> list<T> { return [list: <T>]; }
pure funcra vacant<K: MapKey, V>() -> map<K,V> { return [map: <K,V>]; }
pure funcra empty<T>() -> array<T,0> { return [array: <T>]; }
pure funcra pass<T>(value: list<T>) -> list<T> { return value; }
"#;

fn source(body: &str) -> String {
    format!("{HELPERS}\n{body}")
}

#[test]
fn option_context_guides_nested_dynamic_list_and_map_lookups() {
    let script = source(
        r#"
        pure funcra absent<T>() -> option<T> {
            return list_get(blank(), 0);
        }
        pure funcra lookup<K: MapKey, V>(key:K) -> option<V> {
            return map_get(vacant(), key);
        }
        bind key = "Scarp";
        bind a: option<integer> = list_get(pass(blank()), 0);
        bind b: option<list<boolean>> = map_get(vacant(),((key)));
        bind c: option<float> = absent();
        bind d: option<string> = lookup(true);
        assert(a == new option<integer>::None());
        assert(b == new option<list<boolean>>::None());
        assert(c == new option<float>::None());
        assert(d == new option<string>::None());
        print(7);
    "#,
    );
    let mut out = Vec::new();
    scarp::run(&script, &mut out).unwrap();
    assert_eq!(out, b"7\n");
}

#[test]
fn known_map_result_types_both_receiver_and_generic_fallback() {
    let script = source(
        r#"
        bind yes = true;
        bind days: list<integer> = map_get_or(vacant(),yes,blank());
        bind flags = [map: "a": [list: true]];
        bind unchanged: list<boolean> = map_get_or(flags,"a"+"",blank());
        bind explicit: list<boolean> = map_get_or(vacant::<string,list<boolean>>(),"x",blank());
        print(list_len(days), list_len(unchanged), unchanged[0], list_len(explicit));
    "#,
    );
    let mut out = Vec::new();
    scarp::run(&script, &mut out).unwrap();
    assert_eq!(out, b"0 1 true 0\n");
}

#[test]
fn lookup_hints_never_guess_an_array_length_or_unknown_map_key() {
    for script in [
        "bind x: option<integer> = array_get(empty(),0);",
        "bind x: option<string> = map_get(vacant(),1+2);",
        "bind x: option<string> = map_get(vacant(),0.25);",
        "bind x: integer = list_get(blank(),0);",
    ] {
        let diagnostic = scarp::compile(&source(script)).unwrap_err();
        assert_eq!(
            diagnostic.kind,
            DiagnosticKind::GenericArguments,
            "{script}: {diagnostic:?}"
        );
    }
}

#[test]
fn normal_shadowing_explicit_kinds_and_invalid_call_checks_still_apply() {
    let script = source(
        r#"
         pure funcra list_get(words: list<string>, number:integer) -> integer {
             return list_len(words) + number;
         }
         bind count: integer = list_get(blank(),4);
         print(count);
    "#,
    );
    let mut out = Vec::new();
    scarp::run(&script, &mut out).unwrap();
    assert_eq!(out, b"4\n");

    for (script, kind) in [
        (
            "bind x: option<integer> = list_get(blank::<boolean>(),0);",
            DiagnosticKind::TypeMismatch,
        ),
        (
            "bind x: option<integer> = list_get(blank::<integer>());",
            DiagnosticKind::CallArguments,
        ),
        (
            "bind x: option<integer> = list_get(items: blank::<integer>(), at: 0);",
            DiagnosticKind::CallArguments,
        ),
    ] {
        let diagnostic = scarp::compile(&source(script)).unwrap_err();
        assert_eq!(diagnostic.kind, kind, "{diagnostic:?}");
    }
}
