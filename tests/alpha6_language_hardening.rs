use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    RunError,
};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn diagnostic(source: &str) -> Diagnostic {
    let expected = scarp::check(source).unwrap_err();
    let mut bytes = Vec::new();
    let RunError::Diagnostic(actual) = scarp::run(source, &mut bytes).unwrap_err() else {
        panic!("expected source diagnostic");
    };
    assert!(bytes.is_empty());
    assert_eq!(actual, expected);
    actual
}

#[test]
fn generic_identity_preserves_records_variants_lists_maps_and_tuples() {
    let source = r#"
        record Point { x: integer, y: integer }
        variant MaybePoint { Missing, Present(record Point) }
        pure funcra identity<T>(value: T) -> T { return value; }
        bind point = identity(new Point { x: 3, y: 4 });
        bind variant = identity(new MaybePoint::Present(point));
        bind list = identity([list: 1, 2, 3]);
        bind map = identity([map: "b": 2, "a": 1]);
        bind tuple = identity((point, list, map));
        print(point->x, point->y);
        match on variant {
            case Missing { print("missing"); }
            case Present(value) { print(value->x + value->y); }
        }
        print(tuple[1][2], map_get_or(tuple[2], "a", 0));
    "#;
    assert_eq!(output(source), "3 4\n7\n3 1\n");
}

#[test]
fn nested_generic_expected_types_flow_through_record_fields() {
    let source = r#"
        record Box { values: list<integer> }
        pure funcra empty<T>() -> list<T> { return [list: <T>]; }
        pure funcra keep<T>(value: T) -> T { return value; }
        bind boxed = new Box { values: empty() };
        bind nested: tuple<record Box, list<string>> = (boxed, empty());
        print(list_len(nested[0]->values), list_len(nested[1]));
        print(keep::<record Box>(boxed) == boxed);
    "#;
    assert_eq!(output(source), "0 0\ntrue\n");
}

#[test]
fn generic_defaults_reuse_the_concrete_specialization() {
    let source = r#"
        pure funcra choose<T>(first: T, second: T = first) -> T {
            return second;
        }
        print(choose(7), choose(7, 9));
        print(choose("alpha"), choose("alpha", "beta"));
        print(choose([list: 1, 2]));
    "#;
    assert_eq!(output(source), "7 9\nalpha beta\n[list: 1, 2]\n");
    let program = scarp::compile(source).unwrap();
    assert_eq!(program.generic_specialization_count(), 3);
}

#[test]
fn generic_constraints_compose_across_nested_calls() {
    let source = r#"
        pure funcra square<T: Numeric>(value: T) -> T { return value * value; }
        pure funcra larger<T: Comparable>(left: T, right: T) -> T {
            if left > right { return left; }
            return right;
        }
        pure funcra squared_max<T: Numeric>(left: T, right: T) -> T {
            return larger(square(left), square(right));
        }
        print(squared_max(3, -4));
        print(squared_max(1.5, -2.0));
        print(squared_max(0.1d, 0.2d));
    "#;
    assert_eq!(output(source), "16\n4.0\n0.04\n");
}

#[test]
fn generic_conflicts_are_diagnosed_at_the_call_boundary() {
    let source = "pure funcra same<T>(a:T,b:T)->T{return a;} print(same(1,2.0));";
    let error = diagnostic(source);
    assert_eq!(error.kind, Kind::GenericArguments);
    assert!(error.message.contains("conflicting types"));
}

#[test]
fn explicit_generic_type_mismatch_does_not_coerce() {
    let source = "pure funcra same<T>(a:T,b:T)->T{return a;} print(same::<float>(1,2.0));";
    let error = diagnostic(source);
    assert_eq!(error.kind, Kind::TypeMismatch);
    assert!(error.message.contains("expected float"));
}

#[test]
fn option_and_result_payloads_survive_generic_roundtrip() {
    let source = r#"
        pure funcra keep<T>(value: T) -> T { return value; }
        bind some = keep::<option<integer>>(new option<integer>::Some(42));
        bind none = keep::<option<integer>>(new option<integer>::None());
        bind ok = keep::<result<string, integer>>(new result<string, integer>::Ok("ready"));
        bind err = keep::<result<string, integer>>(new result<string, integer>::Err(9));
        match on some { case None { print(0); } case Some(value) { print(value); } }
        match on none { case None { print("none"); } case Some(value) { print(value); } }
        match on ok { case Ok(value) { print(value); } case Err(code) { print(code); } }
        match on err { case Ok(value) { print(value); } case Err(code) { print(code); } }
    "#;
    assert_eq!(output(source), "42\nnone\nready\n9\n");
}

#[test]
fn result_propagation_retypes_success_without_losing_failure() {
    let source = r#"
        pure funcra parse(enabled: boolean) -> result<integer, string> {
            if enabled { return new result<integer, string>::Ok(7); }
            return new result<integer, string>::Err("disabled");
        }
        pure funcra twice(enabled: boolean) -> result<integer, string> {
            bind value = parse(enabled)?;
            return new result<integer, string>::Ok(value * 2);
        }
        match on twice(true) {
            case Ok(value) { print(value); }
            case Err(message) { print(message); }
        }
        match on twice(false) {
            case Ok(value) { print(value); }
            case Err(message) { print(message); }
        }
    "#;
    assert_eq!(output(source), "14\ndisabled\n");
}

#[test]
fn record_snapshots_remain_immutable_after_variable_replacement() {
    let source = r#"
        record Item { name: string, count: integer }
        var current = new Item { name: "old", count: 1 };
        bind snapshot = current;
        current = new Item { name: "new", count: 2 };
        print(snapshot->name, snapshot->count);
        print(current->name, current->count);
    "#;
    assert_eq!(output(source), "old 1\nnew 2\n");
}

#[test]
fn nested_record_array_and_list_snapshots_share_values_safely() {
    let source = r#"
        record Item { name: string }
        record State { fixed: array<record Item, 2>, dynamic: list<record Item> }
        bind a = new Item { name: "A" };
        bind b = new Item { name: "B" };
        var state = new State { fixed: [array: a, b], dynamic: [list: a, b] };
        bind old = state;
        state = new State {
            fixed: [array: b, a],
            dynamic: [list: b, a, b],
        };
        print(old->fixed[0]->name, old->dynamic[1]->name);
        print(state->fixed[0]->name, state->dynamic[2]->name);
    "#;
    assert_eq!(output(source), "A B\nB B\n");
}

#[test]
fn variant_payload_scope_does_not_escape_match_arm() {
    let source = r#"
        variant Message { Empty, Text(string) }
        bind message = new Message::Text("hello");
        match on message {
            case Empty { print("empty"); }
            case Text(value) { print(value); }
        }
    "#;
    assert_eq!(output(source), "hello\n");
    let invalid = r#"
        variant Message { Empty, Text(string) }
        bind message = new Message::Text("hello");
        match on message {
            case Empty { print("empty"); }
            case Text(value) { print(value); }
        }
        print(value);
    "#;
    assert_eq!(scarp::compile(invalid).unwrap_err().kind, Kind::UnknownName);
}

#[test]
fn persistent_list_updates_preserve_original_values() {
    let source = r#"
        bind original = [list: 1, 2, 3];
        bind pushed = list_push(original, 4);
        bind changed = list_set(pushed, 1, 20);
        bind removed = list_remove(changed, 0);
        print(original);
        print(pushed);
        print(changed);
        print(removed);
    "#;
    assert_eq!(
        output(source),
        "[list: 1, 2, 3]\n[list: 1, 2, 3, 4]\n[list: 1, 20, 3, 4]\n[list: 20, 3, 4]\n"
    );
}

#[test]
fn persistent_map_updates_preserve_order_and_original_snapshot() {
    let source = r#"
        bind original = [map: "z": 9, "a": 1];
        bind changed = map_set(original, "z", 10);
        bind added = map_set(changed, "m", 5);
        bind removed = map_remove(added, "a");
        print(original);
        print(changed);
        print(map_keys(added));
        print(map_values(removed));
    "#;
    assert_eq!(
        output(source),
        "[map: \"a\": 1, \"z\": 9]\n[map: \"a\": 1, \"z\": 10]\n[list: \"a\", \"m\", \"z\"]\n[list: 5, 10]\n"
    );
}

#[test]
fn generic_functions_accept_nested_dynamic_collections() {
    let source = r#"
        pure funcra keep<T>(value: T) -> T { return value; }
        bind nested = keep::<map<string, list<integer>>>(
            [map: "b": [list: 3], "a": [list: 1, 2]]
        );
        print(nested);
        print(map_get_or(nested, "a", [list: <integer>])[1]);
    "#;
    assert_eq!(
        output(source),
        "[map: \"a\": [list: 1, 2], \"b\": [list: 3]]\n2\n"
    );
}

#[test]
fn exact_scalar_conversions_do_not_introduce_implicit_coercion() {
    let source = r#"
        bind integer_value: integer = to_integer(42.0);
        bind float_value: float = to_float(integer_value);
        print(integer_value, float_value, to_integer(-0.0));
    "#;
    assert_eq!(output(source), "42 42.0 0\n");
    for source in [
        "print(to_integer(1));",
        "print(to_float(1.0));",
        "bind x: float = 1;",
        "bind x: integer = 1.0;",
    ] {
        assert_eq!(scarp::compile(source).unwrap_err().kind, Kind::TypeMismatch);
    }
}

#[test]
fn conversion_rejects_rounding_fractional_and_out_of_range_values() {
    for source in [
        "print(to_integer(1.5));",
        "print(to_float(9007199254740993));",
        "print(to_integer(9223372036854775808.0));",
    ] {
        let error = scarp::check(source).unwrap_err();
        assert_eq!(error.kind, Kind::NumericConversion, "{source}: {error:?}");
    }
}

#[test]
fn short_circuit_skips_function_side_effects_and_failures() {
    let source = r#"
        funcra explode() -> boolean {
            assert(false, "must remain skipped");
            return true;
        }
        print(false and explode());
        print(true or explode());
    "#;
    assert_eq!(output(source), "false\ntrue\n");
}

#[test]
fn short_circuit_skips_input_capabilities_completely() {
    let source = r#"
        print(false and read_line() == "unreachable");
        print(true or read_line() == "unreachable");
    "#;
    let mut stdout = Vec::new();
    scarp::run(source, &mut stdout).unwrap();
    assert_eq!(stdout, b"false\ntrue\n");
}

#[test]
fn selected_logical_rhs_still_reports_input_unavailable() {
    for source in [
        "print(true and read_line() == \"x\");",
        "print(false or read_line() == \"x\");",
    ] {
        assert_eq!(
            scarp::check(source).unwrap_err().kind,
            Kind::InputUnavailable
        );
    }
}

#[test]
fn logical_words_do_not_alias_bitwise_integer_operators() {
    assert_eq!(
        output("print(true and false, true or false); print(6 & 3, 4 | 1, 7 ^ 3);"),
        "false true\n2 5 4\n"
    );
    assert_eq!(
        scarp::compile("print(1 and 2);").unwrap_err().kind,
        Kind::TypeMismatch
    );
}

#[test]
fn boolean_short_circuit_precedence_remains_and_before_or() {
    assert_eq!(
        output("print(true or false and false); print((true or false) and false);"),
        "true\nfalse\n"
    );
}

#[test]
fn nested_generic_records_retain_semantic_type_identity() {
    let source = r#"
        record Node { value: integer }
        pure funcra pair<T>(left: T, right: T) -> tuple<T, T> { return (left, right); }
        bind a = new Node { value: 1 };
        bind b = new Node { value: 2 };
        bind values = pair(a, b);
        print(values[0]->value, values[1]->value);
    "#;
    scarp::compile(source).unwrap();
    assert_eq!(output(source), "1 2\n");
}

#[test]
fn incompatible_nominal_records_do_not_unify_through_generics() {
    let source = r#"
        record Left { value: integer }
        record Right { value: integer }
        pure funcra same<T>(a: T, b: T) -> T { return a; }
        print(same(new Left { value: 1 }, new Right { value: 1 }));
    "#;
    assert_eq!(
        scarp::compile(source).unwrap_err().kind,
        Kind::GenericArguments
    );
}

#[test]
fn collection_element_types_are_invariant_under_generic_calls() {
    let source = r#"
        pure funcra same<T>(a: T, b: T) -> T { return a; }
        print(same([list: 1], [list: 2.0]));
    "#;
    assert_eq!(
        scarp::compile(source).unwrap_err().kind,
        Kind::GenericArguments
    );
}

#[test]
fn tuple_record_variant_collection_graph_survives_repeated_calls() {
    let source = r#"
        record Item { value: integer }
        variant Wrapped { None, Some(record Item) }
        pure funcra wrap(n: integer) -> variant Wrapped {
            return new Wrapped::Some(new Item { value: n });
        }
        repeat 50 as i {
            bind current = (wrap(i), [list: i], [map: i: i * i]);
            match on current[0] {
                case None { print(-1); }
                case Some(item) { assert(item->value == i); }
            }
            assert(current[1][0] == i);
            assert(map_get_or(current[2], i, -1) == i * i);
        }
        print("ok");
    "#;
    assert_eq!(output(source), "ok\n");
}
