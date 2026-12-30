use scarp::diagnostics::DiagnosticKind as Kind;

const PRELUDE: &str = r#"
    pure funcra blank<T>() -> list<T> { return [list: <T>]; }
    pure funcra identity<T>(value: T) -> T { return value; }
    pure funcra pair<A, B>(a: A, b: B) -> tuple<A, B> { return (a, b); }
    pure funcra count<T>(items: list<T>, example: T) -> integer {
        return list_len(items);
    }
    pure funcra same<T>(first: T, second: T) -> T { return first; }
    pure funcra tuple_count<T>(parts: tuple<list<T>, T>) -> integer {
        return list_len(parts[0]);
    }
    record Entry {
        key: integer,
        values: array<string, 2>,
        flags: tuple<boolean, list<integer>>
    }
    pure funcra entry() -> record Entry {
        return new Entry { key: 12, values: [array: "a", "b"],
                           flags: (true, [list: 3, 4]) };
    }
"#;

fn run(body: &str) -> String {
    let mut out = Vec::new();
    scarp::run(&format!("{PRELUDE}{body}"), &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

fn rejects(body: &str, kind: Kind, message: &str) {
    let diagnostic = scarp::compile(&format!("{PRELUDE}{body}")).unwrap_err();
    assert_eq!(diagnostic.kind, kind, "{diagnostic:?}");
    assert!(diagnostic.message.contains(message), "{diagnostic:?}");
}

#[test]
fn an_explicit_generic_result_can_ground_an_earlier_unresolved_argument() {
    assert_eq!(
        run(r#"print(count(blank(), identity::<integer>(7)),
                      count(blank(), identity::<string>("s")),
                      count(example: identity::<boolean>(true), items: blank()));"#),
        "0 0 0\n"
    );
}

#[test]
fn an_explicit_generic_result_can_ground_independent_collection_positions() {
    let body = r#"
        bind rows = [list: blank(), blank::<integer>()];
        bind grid = [array: blank(), blank::<boolean>()];
        bind choices = [map: "empty": blank(), "known": blank::<string>()];
        print(list_len(rows[0]), list_len(grid[0]), list_len(map_get_or(choices, "empty", [list: <string>])));
    "#;
    assert_eq!(run(body), "0 0 0\n");
}

#[test]
fn a_declared_record_field_can_ground_an_earlier_unresolved_generic() {
    let body = r#"
        bind row = entry();
        print(count(blank(), row->key),
              count(blank(), entry()->key));
    "#;
    assert_eq!(run(body), "0 0\n");
}

#[test]
fn a_nested_declared_projection_can_ground_generic_calls_in_the_same_tuple() {
    let body = r#"
        bind row = entry();
        print(tuple_count((blank(), (row->flags)[0])),
              count(blank(), (row->flags)[1][0]),
              count(blank(), (row->values)[1]));
    "#;
    assert_eq!(run(body), "0 0 0\n");
}

#[test]
fn a_projection_of_a_specialized_generic_result_is_a_witness() {
    let body = r#"
        print(count(blank(), pair::<integer, boolean>(8, true)[1]),
              count(blank(), identity::<array<string, 1>>([array: "word"])[0]));
    "#;
    assert_eq!(run(body), "0 0\n");
}

#[test]
fn a_declared_dynamic_array_index_does_not_need_to_be_a_literal() {
    let body = r#"
        bind row = entry();
        bind position = 0;
        print(count(blank(), row->values[position]));
    "#;
    assert_eq!(run(body), "0\n");
}

#[test]
fn explicitly_specialized_witness_does_not_skip_argument_validation() {
    rejects(
        r#"print(count(blank(), identity::<integer>("wrong")));"#,
        Kind::TypeMismatch,
        "expected integer, found string",
    );
}

#[test]
fn the_witness_does_not_make_a_dynamic_tuple_index_legal() {
    rejects(
        r#"bind row = entry(); bind index = 0; print(count(blank::<boolean>(), row->flags[index]));"#,
        Kind::TupleIndex,
        "tuple index must be a nonnegative integer literal",
    );
}

#[test]
fn an_invalid_array_index_still_reports_its_type_mismatch() {
    rejects(
        r#"bind row = entry(); print(count(blank(), row->values[false]));"#,
        Kind::TypeMismatch,
        "expected integer, found boolean",
    );
}

#[test]
fn declared_scalar_and_tensor_index_witnesses_keep_exact_element_types() {
    let body = r#"
        bind whole = [integer: 4, 5];
        bind floats = [1.0, 2.0];
        bind matrix = [tensor: <float, 2, 2> [[1.0, 2.0], [3.0, 4.0]]];
        print(count(blank(), whole[0]), count(blank(), floats[1]),
              count(blank(), matrix[0]), count(blank(), matrix[1][0]));
        print(count(blank(), [integer: 3][0]), count(blank(), [1.0][0]));
    "#;
    assert_eq!(run(body), "0 0 0 0\n0 0\n");
}

#[test]
fn tuple_projection_accepts_a_grouped_literal_but_not_a_computed_index() {
    assert_eq!(
        run("bind row = entry(); print(count(blank(), row->flags[(0)]));"),
        "0\n"
    );
    rejects(
        "bind row = entry(); print(count(blank::<boolean>(), row->flags[0 + 0]));",
        Kind::TupleIndex,
        "tuple index must be a nonnegative integer literal",
    );
    rejects(
        "bind row = entry(); print(count(blank::<boolean>(), row->flags[9]));",
        Kind::TupleIndex,
        "tuple index must be a nonnegative integer literal",
    );
}

#[test]
fn a_declared_receiver_expression_can_guide_a_generic_lookup_fallback() {
    let body = r#"
        pure funcra missing<T>() -> option<T> { return new option<T>::None(); }
        pure funcra choices() -> map<string, option<integer>> {
            return [map: "ready": new option<integer>::Some(9)];
        }
        bind absent = array_get_or(
            identity::<array<option<boolean>, 0>>([array: <option<boolean>>]),
            0, missing()
        );
        bind found = map_get_or(choices(), "ready", missing());
        bind unknown = map_get_or(choices(), "missing", missing());
        assert(absent == new option<boolean>::None());
        assert(found == new option<integer>::Some(9));
        assert(unknown == new option<integer>::None());
        print("lookup context");
    "#;
    assert_eq!(run(body), "lookup context\n");
}

#[test]
fn a_projected_index_receiver_guides_the_lookup_fallback() {
    let body = r#"
        pure funcra missing<T>() -> option<T> { return new option<T>::None(); }
        bind choices = [list:
            [map: "ready": new option<string>::Some("present")]
        ];
        bind selected = map_get_or(choices[0], "absent", missing());
        assert(selected == new option<string>::None());
        print("projected receiver");
    "#;
    assert_eq!(run(body), "projected receiver\n");
}

#[test]
fn an_explicit_generic_result_witness_can_be_nested_in_a_conditional_branch() {
    let body = r#"
        bind yes = if true { blank() } else { blank::<integer>() };
        bind no = if false { blank::<boolean>() } else { blank() };
        assert(yes == [list: <integer>]);
        assert(no == [list: <boolean>]);
        print(list_len(yes), list_len(no));
    "#;
    assert_eq!(run(body), "0 0\n");
}

#[test]
fn explicit_return_witness_preserves_rigid_caller_type_parameters() {
    let body = r#"
        pure funcra relay<T>(value: T) -> integer {
            return count(blank(), identity::<T>(value));
        }
        print(relay(2), relay("text"), relay(true));
    "#;
    assert_eq!(run(body), "0 0 0\n");
}

#[test]
fn witnesses_do_not_evaluate_calls_or_change_source_argument_order() {
    let body = r#"
        funcra producer<T>(value: T) -> T {
            print("producer");
            return value;
        }
        funcra emit_list<T>(example: T) -> list<T> {
            print("items");
            return [list: <T>];
        }
        print(count(emit_list(1), producer::<integer>(9)));
        print(count(blank(), producer::<boolean>(true)));
    "#;
    assert_eq!(run(body), "items\nproducer\n0\nproducer\n0\n");
}

#[test]
fn explicit_generic_type_constraints_are_not_bypassed_by_a_context_witness() {
    rejects(
        r#"
        pure funcra numeric<T: Numeric>(x: T) -> T { return x; }
        print(count(blank::<string>(), numeric::<string>("wrong")));
        "#,
        Kind::GenericArguments,
        "requires Numeric",
    );
}

#[test]
fn an_unknown_projection_still_does_not_guess_a_type() {
    rejects(
        "print(same(blank(), blank()));",
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
    rejects(
        "bind row = entry(); print(count(blank::<integer>(), row->unknown));",
        Kind::RecordField,
        "has no field",
    );
}

#[test]
fn incompatible_explicit_and_contextual_types_remain_errors() {
    rejects(
        "print(count::<integer>(blank(), identity::<boolean>(true)));",
        Kind::TypeMismatch,
        "expected integer, found boolean",
    );
    rejects(
        "print(count(blank::<string>(), identity::<integer>(1)));",
        Kind::GenericArguments,
        "conflicting types for T",
    );
}

#[test]
fn alias_qualified_explicit_result_preserves_nominal_identity() {
    use scarp::modules::{self, MemorySourceLoader};

    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "makers.srp",
            r#"
        pub pure funcra identity<T>(value: T) -> T { return value; }
    "#,
        )
        .unwrap();
    loader
        .insert(
            "entry.srp",
            r#"
        pub record Entry { text: string }
    "#,
        )
        .unwrap();
    loader
        .insert(
            "main.srp",
            r#"
        import "makers.srp" as makers;
        import "entry.srp" as one;
        import "entry.srp" as two;
        pure funcra absent<T>() -> option<T> { return new option<T>::None(); }
        pure funcra same<T>(a: T, b: T) -> T { return b; }
        bind item = same(absent(), makers.identity::<option<record two.Entry>>(
            new option<record one.Entry>::Some(new one.Entry { text: "one" })
        ));
        match on item {
            case Some(value) { print(value->text); }
            case None { print("wrong"); }
        }
    "#,
        )
        .unwrap();
    let program = modules::compile_with_loader("main.srp", &loader, Default::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, Default::default())
        .unwrap();
    assert!(err.is_empty());
    assert_eq!(out, b"one\n");
}

#[test]
fn structurally_identical_imports_do_not_become_interchangeable_witnesses() {
    use scarp::modules::{self, MemorySourceLoader};

    let mut loader = MemorySourceLoader::new();
    for (path, text) in [
        ("a.srp", "pub record Entry { text: string }"),
        ("b.srp", "pub record Entry { text: string }"),
        (
            "main.srp",
            r#"
            import "a.srp" as a;
            import "b.srp" as b;
            pure funcra blank<T>() -> list<T> { return [list: <T>]; }
            pure funcra identity<T>(value: T) -> T { return value; }
            pure funcra same<T>(first: T, second: T) -> T { return first; }
            bind both = same(blank::<record a.Entry>(), identity::<list<record b.Entry>>(
                [list: <record b.Entry>]
            ));
        "#,
        ),
    ] {
        loader.insert(path, text).unwrap();
    }
    let error = modules::compile_with_loader("main.srp", &loader, Default::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, Kind::GenericArguments);
    assert!(error.diagnostic.message.contains("conflicting types for T"));
}

#[test]
fn nested_explicit_conflict_preserves_ordinary_tuple_diagnostic() {
    rejects(
        r#"bind values = [list: (blank(), true), (blank::<boolean>(), true), ([list: 7], true)];"#,
        Kind::TypeMismatch,
        "list<boolean>",
    );
}

#[test]
fn projected_conflict_does_not_hide_an_ordinary_collection_witness() {
    rejects(
        r#"bind row = entry();
           bind values = [list: blank(), (row->flags)[1], [list: "ordinary"]];"#,
        Kind::TypeMismatch,
        "list<integer>",
    );
}

#[test]
fn conflicting_ordinary_witnesses_are_not_resolved_by_an_explicit_hint() {
    rejects(
        r#"bind values = [list: blank(), [list: 7], [list: true], blank::<integer>()];"#,
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
}

#[test]
fn conflicting_supplemental_witnesses_do_not_guess_an_unresolved_type() {
    rejects(
        r#"bind values = [list: blank(), blank::<boolean>(), blank::<integer>()];"#,
        Kind::GenericArguments,
        "cannot infer type parameter T",
    );
}
