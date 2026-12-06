use scarp::{
    diagnostics::DiagnosticKind,
    types::{SourceType, TypeKind},
    value::ValueType,
    ExecutionOptions,
};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn canonical_map_golden_is_executable() {
    assert_eq!(
        output(include_str!("../examples/typed_maps.srp")).as_bytes(),
        include_bytes!("../examples/typed_maps.stdout")
    );
}

#[test]
fn map_keys_are_sorted_independent_of_input_order_and_equality() {
    let source = r#"
        bind a = [map: 9: "z", -2: "minus", 0: "zero"];
        bind b = [map: 0: "zero", 9: "z", -2: "minus"];
        print(a == b);
        print(a);
        bind c = [map: false: 0, true: 1];
        print(c);
    "#;
    assert_eq!(
        output(source),
        "true\n[map: -2: \"minus\", 0: \"zero\", 9: \"z\"]\n[map: false: 0, true: 1]\n"
    );
}

#[test]
fn empty_typed_maps_preserve_distinct_key_and_value_types() {
    let program = scarp::compile(
        "bind a: map<integer, string> = [map: <integer, string>]; \
         bind b: map<boolean, string> = [map: <boolean, string>]; \
         bind c: map<integer, integer> = [map: <integer, integer>];",
    )
    .unwrap();
    let bindings = program.binding_types();
    assert_ne!(bindings[0], bindings[1]);
    assert_ne!(bindings[0], bindings[2]);
    let mapping_count = program
        .type_registry()
        .iter()
        .filter(|(_, kind)| matches!(kind, TypeKind::Mapping { .. }))
        .count();
    assert_eq!(mapping_count, 3);
    assert_eq!(
        bindings[0].as_map().unwrap().key(),
        &SourceType::from(ValueType::Integer)
    );
}

#[test]
fn map_values_support_nested_typed_composites_and_pure_functions() {
    let source = r#"
        record Item { title: string, done: boolean }
        pure funcra make() -> map<string, list<record Item>> {
            return [map:
                "first": [list: new Item { title: "A", done: true }],
                "second": [list: new Item { title: "B", done: false }]
            ];
        }
        bind result = make();
        print(result);
    "#;
    assert!(output(source).contains("new Item"));
}

#[test]
fn invalid_map_keys_and_inhomogeneous_entries_are_statically_rejected() {
    for source in [
        "bind bad = [map: 1.0: 2];",
        "bind bad = [map: [list: 1]: 3];",
        "bind bad: map<float, integer> = [map: <float, integer>];",
    ] {
        let error = scarp::compile(source).unwrap_err();
        assert!(
            matches!(
                error.kind,
                DiagnosticKind::MapLimit | DiagnosticKind::UnexpectedToken
            ),
            "{source}: {error:?}"
        );
    }
    for source in [
        "bind bad = [map: 1: 10, 2: \"text\"];",
        "bind bad = [map: 1: 10, \"two\": 20];",
    ] {
        let error = scarp::compile(source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::TypeMismatch, "{source}");
    }
}

#[test]
fn duplicate_keys_are_detected_after_expression_evaluation() {
    for source in [
        "bind m = [map: 2: \"first\", 1+1: \"second\"];",
        "bind m = [map: \"café\": 1, \"café\": 2];",
        "bind m = [map: true: 1, true: 2];",
    ] {
        let mut bytes = Vec::new();
        let error = scarp::run(source, &mut bytes).unwrap_err();
        assert!(format!("{error:?}").contains("MapKey"), "{error:?}");
        assert!(bytes.is_empty(), "no output on duplicate key");
    }
}

#[test]
fn map_allocation_consumes_the_shared_array_list_map_quota() {
    let source = "print(\"before\"); bind m = [map: 1: 2, 3: 4]; print(m);";
    let mut bytes = Vec::new();
    let error = scarp::run_with_options(
        source,
        &mut bytes,
        ExecutionOptions {
            max_array_bytes: 0,
            ..ExecutionOptions::default()
        },
    )
    .unwrap_err();
    assert!(format!("{error:?}").contains("MapAllocation"));
    assert!(bytes.is_empty());
}

#[test]
fn map_work_limit_fails_without_publishing_partial_output() {
    let source = r#"
        print("before");
        bind m = [map:
            "zzzz": 1,
            "yyyy": 2,
            "xxxx": 3,
            "wwww": 4
        ];
        print(m);
    "#;
    let mut bytes = Vec::new();
    let error = scarp::run_with_options(
        source,
        &mut bytes,
        ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps: 6,
                max_prints: 100,
            },
            ..ExecutionOptions::default()
        },
    );
    assert!(error.is_err());
    assert!(bytes.is_empty());
}

#[test]
fn utf8_map_keys_are_ordered_by_unicode_utf8_scalar_encoding() {
    let source = r#"
        bind m = [map: "न": 2, "a": 1, "é": 3];
        print(m);
    "#;
    assert_eq!(output(source), "[map: \"a\": 1, \"é\": 3, \"न\": 2]\n");
}

#[test]
fn bigint_keys_preserve_signed_order_and_immutable_snapshots() {
    let source = r#"
        bind high = bigint("123456789012345678901234567891");
        bind near = bigint("123456789012345678901234567890");
        bind low = bigint("-123456789012345678901234567890");
        bind zero = bigint("0");
        bind empty: map<bigint, string> = [map: <bigint, string>];
        bind original = [map: high: "high", zero: "zero", low: "low", near: "near"];
        bind reordered = [map: near: "near", low: "low", zero: "zero", high: "high"];
        bind changed = map_set(original, near, "updated");
        bind removed = map_remove(changed, low);
        print(map_len(empty), original == reordered);
        print(map_keys(original));
        print(map_values(original));
        print(map_get_or(original, near, "missing"), map_get_or(removed, near, "missing"));
        print(map_contains(removed, low), map_contains(original, low), map_contains(original, high));
    "#;
    assert_eq!(
        output(source),
        concat!(
            "0 true\n",
            "[list: -123456789012345678901234567890, 0, 123456789012345678901234567890, 123456789012345678901234567891]\n",
            "[list: \"low\", \"zero\", \"near\", \"high\"]\n",
            "near updated\n",
            "false true true\n"
        )
    );
}

#[test]
fn bigint_keys_specialize_generic_maps_without_numeric_coercion() {
    let source = r#"
        pure funcra lookup<K: MapKey,V>(m: map<K,V>, key: K, fallback: V) -> V {
            return map_get_or(m,key,fallback);
        }
        bind key=bigint("9223372036854775808");
        bind lookup_table=[map: key: 7];
        print(lookup(lookup_table,key,0), lookup(lookup_table,key+bigint("1"),-1));
    "#;
    assert_eq!(output(source), "7 -1\n");
    let mixed = "bind mixed = [map: bigint(\"1\"): 10, 1: 20];";
    assert_eq!(
        scarp::compile(mixed).unwrap_err().kind,
        DiagnosticKind::TypeMismatch
    );
}

#[test]
fn bigint_equal_keys_fail_atomically_even_when_written_differently() {
    for source in [
        r#"print("pending"); bind m=[map: bigint("-0"): 1, bigint("0"): 2];"#,
        r#"print("pending"); bind m=[map: bigint("999999999999999999999")+bigint("1"): 1, bigint("1000000000000000000000"): 2];"#,
    ] {
        let mut bytes = Vec::new();
        let scarp::RunError::Diagnostic(error) = scarp::run(source, &mut bytes).unwrap_err() else {
            panic!("expected a duplicate-key diagnostic");
        };
        assert_eq!(error.kind, DiagnosticKind::MapKey);
        assert!(bytes.is_empty());
        assert_eq!(scarp::check(source).unwrap_err(), error);
    }
}

#[test]
fn malformed_empty_map_requires_key_and_value_annotations() {
    let error = scarp::compile("bind x = [map: ];").unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
    let error = scarp::compile("bind x = [map: <integer>];").unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
}

#[test]
fn native_c_backend_reports_unsupported_map_aggregate() {
    let program = scarp::compile("bind m = [map: 2: 3]; print(m);").unwrap();
    assert_eq!(
        scarp::c_backend::emit_program(&program).unwrap_err().kind,
        DiagnosticKind::NativeUnsupported
    );
}
