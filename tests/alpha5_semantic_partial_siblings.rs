use scarp::diagnostics::DiagnosticKind as Kind;

const PRELUDE: &str = r#"
    pure funcra blank<T>() -> list<T> { return [list: <T>]; }
    pure funcra missing<T>() -> option<T> { return new option<T>::None(); }
    pure funcra zeroes<T>() -> array<T, 0> { return [array: <T>]; }
    pure funcra empty_map<K: MapKey, V>() -> map<K, V> { return [map: <K, V>]; }
    pure funcra identity<T>(value: T) -> T { return value; }
"#;

fn output(body: &str) -> String {
    let source = format!("{PRELUDE}{body}");
    let mut bytes = Vec::new();
    scarp::run(&source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn rejects(body: &str, expected: Kind) {
    let error = scarp::compile(&format!("{PRELUDE}{body}")).unwrap_err();
    assert_eq!(error.kind, expected, "{error:?}");
}

#[test]
fn complementary_conditional_tuple_positions_infer_without_result_annotation() {
    assert_eq!(
        output(
            r#"
            bind value = if true {
                (blank(), [list: "hello"])
            } else {
                ([list: 42], blank())
            };
            assert(value == ([list: <integer>], [list: "hello"]));
            print(value[1][0]);
        "#
        ),
        "hello\n"
    );
}

#[test]
fn complementary_tuple_positions_in_homogeneous_list_literal() {
    assert_eq!(
        output(
            r#"
            bind values = [list: (blank(), [list: true]), ([list: 3], blank())];
            assert(values[0][0] == [list: <integer>]);
            assert(values[1][1] == [list: <boolean>]);
            print(values[1][0][0], values[0][1][0]);
        "#
        ),
        "3 true\n"
    );
}

#[test]
fn nested_array_members_infer_from_complementary_siblings() {
    assert_eq!(
        output(
            r#"
            bind values = [array:
                [array: (blank(), [list: false])],
                [array: ([list: "text"], blank())]
            ];
            assert(values[0][0][0] == [list: <string>]);
            assert(values[1][0][1] == [list: <boolean>]);
            print(values[1][0][0][0]);
        "#
        ),
        "text\n"
    );
}

#[test]
fn nested_map_keys_and_values_are_independent_projection_groups() {
    assert_eq!(
        output(
            r#"
            bind values = [list:
                [map: "first": (blank(), new option<integer>::Some(8))],
                [map: "second": ([list: 4], missing())]
            ];
            bind first = map_get_or(values[0], "first",
                ([list: <integer>], new option<integer>::None()));
            bind second = map_get_or(values[1], "second",
                ([list: <integer>], new option<integer>::None()));
            assert(first[0] == [list: <integer>]);
            assert(second[1] == new option<integer>::None());
            print(second[0][0]);
        "#
        ),
        "4\n"
    );
}

#[test]
fn nested_conditionals_and_grouping_are_exposed_before_projection() {
    assert_eq!(
        output(
            r#"
            bind values = [list:
                ((if false { (blank(), [list: true]) } else { (blank(), blank()) })),
                (([list: 9], blank()))
            ];
            assert(values[0] == ([list: <integer>], [list: <boolean>]));
            print(values[1][0][0]);
        "#
        ),
        "9\n"
    );
}

#[test]
fn complete_ordinary_sibling_still_takes_precedence() {
    assert_eq!(
        output(
            r#"
            bind value = if false {
                (blank(), blank())
            } else {
                ([list: 12], [list: "ordinary"])
            };
            print(value[0][0], value[1][0]);
        "#
        ),
        "12 ordinary\n"
    );
}

#[test]
fn enclosing_annotation_can_supply_otherwise_unresolved_component() {
    assert_eq!(
        output(
            r#"
            bind value: tuple<list<integer>, option<boolean>> =
                if true { (blank(), missing()) } else { ([list: 5], missing()) };
            assert(value == ([list: <integer>], new option<boolean>::None()));
            print("typed");
        "#
        ),
        "typed\n"
    );
}

#[test]
fn unresolved_position_remains_unresolved_even_if_other_position_is_known() {
    rejects(
        "bind value = [list: (blank(), blank()), ([list: 1], blank())];",
        Kind::GenericArguments,
    );
}

#[test]
fn incompatible_aggregate_shapes_do_not_establish_partial_context() {
    rejects(
        "bind value = [list: (blank(), [list: 1]), [array: [list: 1], blank()]];",
        Kind::GenericArguments,
    );
}

#[test]
fn incompatible_array_lengths_do_not_share_member_context() {
    rejects(
        "bind value = [list: [array: blank()], [array: [list: 1], blank()]];",
        Kind::GenericArguments,
    );
}

#[test]
fn mismatching_tuple_arity_does_not_share_member_context() {
    rejects(
        "bind value = if true { (blank(), [list: 1]) } else { ([list: 1], blank(), 3) };",
        Kind::GenericArguments,
    );
}

#[test]
fn conflicting_complete_witnesses_do_not_guess_a_type() {
    rejects(
        r#"bind value = [list: ([list: 1], 2), ([list: true], 2), (blank(), 2)];"#,
        Kind::GenericArguments,
    );
}

#[test]
fn explicit_nested_generic_types_remain_authoritative() {
    rejects(
        r#"bind value = [list: (blank::<boolean>(), blank()), ([list: 1], [list: "x"])];"#,
        Kind::TypeMismatch,
    );
}

#[test]
fn explicit_nominal_payload_is_still_validated() {
    rejects(
        r#"bind value = [list: (blank(), new option<integer>::Some("wrong")),
                                  ([list: 1], missing())];"#,
        Kind::TypeMismatch,
    );
}

#[test]
fn result_branch_guard_is_checked_even_if_its_type_is_not_a_witness() {
    rejects(
        "bind value = if 1 { (blank(), [list: true]) } else { ([list: 2], blank()) };",
        Kind::TypeMismatch,
    );
}

#[test]
fn conflicting_fully_typed_siblings_remain_type_mismatch() {
    rejects(
        "bind value = [list: ([list: 1], 2), ([list: true], 2)];",
        Kind::TypeMismatch,
    );
}

#[test]
fn repeated_bare_callee_parameter_groups_complementary_tuple_arguments() {
    assert_eq!(
        output(
            r#"
            pure funcra first<T>(a: T, b: T) -> T { return a; }
            bind value = first((blank(), [list: "known"]), ([list: 4], blank()));
            assert(value == ([list: <integer>], [list: "known"]));
            print(value[1][0]);
        "#
        ),
        "known\n"
    );
}

#[test]
fn reordered_named_arguments_share_only_their_declared_type_parameter() {
    assert_eq!(
        output(
            r#"
            pure funcra select<T, U>(a: T, b: U, c: T) -> tuple<T, U> {
                return (a, b);
            }
            bind value = select(
                c: (blank(), new option<boolean>::Some(true)),
                b: 42,
                a: ([list: "found"], missing())
            );
            assert(value[0][1] == new option<boolean>::None());
            print(value[0][0][0], value[1]);
        "#
        ),
        "found 42\n"
    );
}

#[test]
fn different_bare_parameters_cannot_share_complementary_argument_types() {
    rejects(
        r#"
            pure funcra pair<T, U>(a: T, b: U) -> tuple<T, U> { return (a, b); }
            bind value = pair((blank(), [list: true]), ([list: 4], blank()));
        "#,
        Kind::GenericArguments,
    );
}

#[test]
fn explicit_outer_result_context_still_wins_over_partial_sibling_hints() {
    assert_eq!(
        output(
            r#"
            pure funcra first<T>(a: T, b: T) -> T { return a; }
            bind selected: tuple<list<integer>, option<boolean>> =
                first((blank(), missing()), ([list: 4], missing()));
            assert(selected == ([list: <integer>], new option<boolean>::None()));
            print("context");
        "#
        ),
        "context\n"
    );
}
