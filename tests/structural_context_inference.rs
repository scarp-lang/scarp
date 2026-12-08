use scarp::diagnostics::DiagnosticKind as Kind;

const COMMON: &str = r#"
    pure funcra absent<T>(items: list<T> = [list: <T>]) -> T { return items[0]; }
    pure funcra blank<T>() -> list<T> { return [list: <T>]; }
    pure funcra accept<T>(value: T, items: list<T>) -> list<T> { return items; }
    pure funcra identity<T>(value: T) -> T { return value; }
"#;

fn source(fragment: &str) -> String {
    format!("{COMMON}\n{fragment}")
}

fn run(fragment: &str) -> String {
    let mut out = Vec::new();
    scarp::run(&source(fragment), &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn agreeing_conditional_peers_supply_a_type_in_any_source_position() {
    assert_eq!(
        run(r#"
            bind first = if false { absent() } else { 19 };
            bind middle = if false { "one" } elif true { "two" } else { absent() };
            bind last = if true { 0.1d } elif false { absent() } else { absent() };
            bind nested = if true { (if false { absent() } else { true }) } else { absent() };
            print(first, middle, last, nested);
        "#),
        "19 two 0.1 true\n",
    );
}

#[test]
fn composite_literals_supply_canonical_structural_expectations() {
    assert_eq!(
        run(r#"
            bind pair = if true { (1, "x") } else { identity(absent()) };
            bind array = if false { absent() } else { [array: 7, 9] };
            bind values = if true { [list: 3, 5] } else { identity(absent()) };
            bind mapping = if false { absent() } else { [map: "x": true] };
            print(pair, array[0], values[1], map_values(mapping)[0]);
        "#),
        "(1, \"x\") 7 5 true\n",
    );
}

#[test]
fn structural_sibling_arguments_and_concrete_call_results_are_type_evidence() {
    assert_eq!(
        run(r#"
            pure funcra tag() -> string { return "tag"; }
            print(accept(items: blank(), value: ([array: 1, 2], [map: true: "yes"])));
            print(accept(tag(), blank()));
            print(if false { absent() } else { tag() });
        "#),
        "[list: <tuple<array<integer, 2>, map<boolean, string>>>]\n[list: <string>]\ntag\n",
    );
}

#[test]
fn peer_types_preserve_runtime_order_purity_and_explicit_mismatches() {
    assert_eq!(
        run(r#"
            funcra trace() -> integer { print("executed"); return 7; }
            bind value = if false { absent() } else { trace() };
            print(value);
        "#),
        "executed\n7\n",
    );
    for (fragment, kind) in [
        (
            "bind x = if true { 1 } elif false { absent() } else { true };",
            Kind::GenericArguments,
        ),
        (
            "bind x = if true { absent() } else { absent() };",
            Kind::GenericArguments,
        ),
        (
            "bind x = if true { 1 } else { absent::<string>() };",
            Kind::TypeMismatch,
        ),
        (
            "bind x: boolean = if true { 1 } else { absent() };",
            Kind::TypeMismatch,
        ),
        (
            "bind x = accept([list: 1, true], blank());",
            Kind::TypeMismatch,
        ),
    ] {
        let error = scarp::compile(&source(fragment)).unwrap_err();
        assert_eq!(error.kind, kind, "{fragment}: {error:?}");
    }
}

#[test]
fn long_flat_conditionals_keep_one_context_without_evaluating_dead_branches() {
    let peers = "elif false { absent() } ".repeat(384);
    let program = format!("bind x = if false {{ absent() }} {peers} else {{ 29 }}; print(x);");
    assert_eq!(run(&program), "29\n");
}

#[test]
fn nested_peer_contexts_and_a_surrounding_annotation_agree() {
    let mut value = "absent()".to_owned();
    for _ in 0..24 {
        value = format!("if false {{ {value} }} else {{ [array: 3, 5] }}");
    }
    let program = format!("bind x: array<integer, 2> = {value}; print(x[1]);");
    assert_eq!(run(&program), "5\n");
}
