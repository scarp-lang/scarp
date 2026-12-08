use scarp::diagnostics::DiagnosticKind as Kind;

const COMMON: &str = r#"
    pure funcra blank<T>() -> list<T> { return [list: <T>]; }
    pure funcra absent<T>(items: list<T> = [list: <T>]) -> T { return items[0]; }
    pure funcra identity<T>(value: T) -> T { return value; }
"#;

fn source(fragment: &str) -> String {
    format!("{COMMON}\n{fragment}")
}

fn run(fragment: &str) -> String {
    let mut output = Vec::new();
    scarp::run(&source(fragment), &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn homogeneous_list_and_array_peers_have_exact_element_types() {
    assert_eq!(
        run(r#"
            bind numbers = [list: identity(blank()), [list: 3], blank()];
            bind flags = [array: [list: true], blank()];
            bind nested = [list: blank(), [list: ("नमस्ते", 0.5d)]];
            print(list_len(numbers[0]), numbers[1][0], list_len(numbers[2]));
            print(flags[0][0], list_len(flags[1]), list_len(nested[0]), nested[1][0]);
        "#),
        "0 3 0\ntrue 0 0 (\"नमस्ते\", 0.5)\n",
    );
}

#[test]
fn maps_infer_keys_and_values_in_separate_lanes() {
    assert_eq!(
        run(r#"
            bind table = [map: "zed": identity(blank()), "a": [list: 6]];
            bind first = map_values(table);
            print(first[0][0], list_len(first[1]));
        "#),
        "6 0\n",
    );
    let both = source(r#"bind pairs = [map: "known": blank(), absent(): [list: 4]];"#);
    assert_eq!(
        scarp::compile(&both)
            .unwrap()
            .generic_specialization_count(),
        2
    );

    for fragment in [
        "bind x = [map: absent(): [list: 4], absent(): blank()];",
        "bind x = [map: \"left\": blank(), \"right\": blank()];",
    ] {
        let error = scarp::compile(&source(fragment)).unwrap_err();
        assert_eq!(error.kind, Kind::GenericArguments, "{fragment}: {error:?}");
    }
}

#[test]
fn peer_hints_preserve_source_order_and_keyed_runtime_order() {
    assert_eq!(
        run(r#"
            funcra traced<T>() -> list<T> { print("first"); return blank(); }
            funcra witness() -> list<integer> { print("second"); return [list: 19]; }
            bind table = [map: "z": traced(), "a": witness()];
            print(map_values(table)[0][0], list_len(map_values(table)[1]));
        "#),
        "first\nsecond\n19 0\n",
    );
}

#[test]
fn peers_do_not_invent_types_or_relax_collection_shape_and_invariance() {
    for (fragment, kind) in [
        ("bind x = [list: blank(), blank()];", Kind::GenericArguments),
        (
            "bind x = [array: blank(), [list: 1], [list: true]];",
            Kind::GenericArguments,
        ),
        (
            "bind x = [map: \"a\": [list: 1], \"b\": blank::<boolean>()];",
            Kind::TypeMismatch,
        ),
        (
            "bind x: array<list<integer>, 1> = [array: [list: 1], blank()];",
            Kind::TypeMismatch,
        ),
        (
            "bind x = [map: [list: 4]: [list: 1], absent(): blank()];",
            Kind::MapLimit,
        ),
    ] {
        let error = scarp::compile(&source(fragment)).unwrap_err();
        assert_eq!(error.kind, kind, "{fragment}: {error:?}");
    }
}
