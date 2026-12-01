use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions};

fn run(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn collection_lookup_uses_canonical_option_types() {
    let source = r#"
        pure funcra lookup<T>(items: map<string, T>, key: string) -> option<T> {
            return map_get(items, key);
        }
        pure funcra at<T>(items: list<T>, index: integer) -> option<T> {
            return list_get(items, index);
        }
        bind result: option<integer> = lookup([map: "answer": 42], "answer");
        assert(result == new option<integer>::Some(42));
        assert(lookup([map: "name": "Scarp"], "missing") == new option<string>::None());
        assert(array_get([array: true, false], 1) == new option<boolean>::Some(false));
        assert(array_get([array: true, false], -1) == new option<boolean>::None());
        assert(at([list: "Scarp"], 0) == new option<string>::Some("Scarp"));
        assert(at([list: "Scarp"], 9) == new option<string>::None());
    "#;
    assert!(run(source).is_empty());
}

#[test]
fn collection_lookup_checks_all_small_index_boundaries() {
    for length in 0_i64..=8 {
        let values: Vec<i64> = (0..length).map(|n| n * 7 - 3).collect();
        let elements = values
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let elements = if elements.is_empty() {
            "<integer>".to_owned()
        } else {
            elements
        };
        for index in -2..=length + 2 {
            let expected = usize::try_from(index)
                .ok()
                .and_then(|index| values.get(index))
                .map_or_else(
                    || "new option<integer>::None()".to_owned(),
                    |value| format!("new option<integer>::Some({value})"),
                );
            let source = format!(
                "assert(array_get([array: {elements}], {index}) == {expected}); \
                 assert(list_get([list: {elements}], {index}) == {expected});"
            );
            assert!(run(&source).is_empty(), "{source}");
        }
    }
}

#[test]
fn collection_lookup_preserves_nominal_payload_budget() {
    let options = ExecutionOptions {
        max_tuple_bytes: 0,
        ..ExecutionOptions::default()
    };
    for source in [
        "print(array_get([array: 1], 0));",
        "print(list_get([list: 1], 0));",
        "print(map_get([map: 1: 2], 1));",
    ] {
        let mut output = Vec::new();
        let error = scarp::run_with_options(source, &mut output, options).unwrap_err();
        assert!(
            format!("{error:?}").contains("VariantAllocation"),
            "{error:?}"
        );
        assert!(output.is_empty());
    }
    for source in [
        "assert(array_get([array: 1], 9) == new option<integer>::None());",
        "assert(list_get([list: 1], -1) == new option<integer>::None());",
        "assert(map_get([map: 1: 2], 9) == new option<integer>::None());",
    ] {
        let mut output = Vec::new();
        scarp::run_with_options(source, &mut output, options).unwrap();
        assert!(output.is_empty());
    }
}

#[test]
fn collection_lookup_rejects_wrong_index_key_and_arity() {
    for source in [
        "print(array_get([array: 1], true));",
        "print(list_get([list: 1], \"0\"));",
        "print(map_get([map: 1: true], \"1\"));",
    ] {
        assert_eq!(scarp::compile(source).unwrap_err().kind, Kind::TypeMismatch);
    }
    for source in [
        "print(array_get([array: 1]));",
        "print(list_get([list: 1], 0, 2));",
        "print(map_get([map: 1: 2]));",
    ] {
        assert_eq!(
            scarp::compile(source).unwrap_err().kind,
            Kind::CallArguments
        );
    }
}

#[test]
fn collection_lookup_retains_option_identity_across_modules() {
    use scarp::modules::{self, MemorySourceLoader, ModuleLimits};

    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "lib.srp",
            r#"
        pub pure funcra fetch<T>(items: map<string, T>, key: string) -> option<T> {
            return map_get(items, key);
        }
        "#,
        )
        .unwrap();
    loader
        .insert(
            "main.srp",
            r#"
        import "lib.srp" as lib;
        bind result: option<integer> = lib.fetch([map: "n": 7], "n");
        assert(result == new option<integer>::Some(7));
        assert(lib.fetch([map: "s": "Scarp"], "missing") == new option<string>::None());
        "#,
        )
        .unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let mut output = Vec::new();
    let mut errors = Vec::new();
    program
        .execute(&mut output, &mut errors, ExecutionOptions::default())
        .unwrap();
    assert!(output.is_empty());
    assert!(errors.is_empty());
}

#[test]
fn generic_map_keys_and_option_queries_integrate() {
    let source = r#"
        pure funcra fetch<K: MapKey, V>(items: map<K, V>, key: K) -> option<V> {
            return map_get(items, key);
        }
        pure funcra vacant<K: MapKey, V>() -> map<K, V> {
            return [map: <K, V>];
        }
        bind empty: map<boolean, integer> = vacant();
        assert(fetch(empty, true) == new option<integer>::None());
        assert(fetch([map: 7: "seven"], 7) == new option<string>::Some("seven"));
        assert(fetch([map: "ready": true], "ready") == new option<boolean>::Some(true));
    "#;
    assert!(run(source).is_empty());
}
