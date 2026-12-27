use scarp::diagnostics::DiagnosticKind as Kind;

const PRODUCERS: &str = r#"
    pure funcra missing<T>() -> option<T> { return new option<T>::None(); }
    pure funcra rejected<T, E>(reason: E) -> result<T, E> {
        return new result<T, E>::Err(reason);
    }
    pure funcra identity<T>(value: T) -> T { return value; }
"#;

fn output(body: &str) -> String {
    let mut output = Vec::new();
    scarp::run(&format!("{PRODUCERS}{body}"), &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

fn rejects(body: &str, kind: Kind, message: &str) {
    let diagnostic = scarp::compile(&format!("{PRODUCERS}{body}")).unwrap_err();
    assert_eq!(diagnostic.kind, kind, "{diagnostic:?}");
    assert!(diagnostic.message.contains(message), "{diagnostic:?}");
}

#[test]
fn map_fallback_keeps_the_payload_type_after_match_extraction() {
    let source = r#"
        bind payload = new option<map<string, option<integer>>>::Some(
            [map: "ready": new option<integer>::Some(27)]
        );
        match on payload {
            case Some(values) {
                bind selected = map_get_or((values), "next", missing());
                match on selected {
                    case None { print("missing"); }
                    case Some(value) { print(value); }
                }
                bind ready = map_get_or(values, "ready", missing());
                match on ready {
                    case None { print("unexpected"); }
                    case Some(value) { print(value); }
                }
            }
            case None { print("unexpected"); }
        }
    "#;
    assert_eq!(output(source), "missing\n27\n");
}

#[test]
fn array_fallback_guides_nested_generics_through_declared_record_fields() {
    let source = r#"
        record Slots { values: array<result<integer, string>, 1> }
        record Dashboard { slots: record Slots }
        pure funcra read(board: record Dashboard, index: integer) -> result<integer, string> {
            return array_get_or((board->slots)->values, index, identity(rejected("out of bounds")));
        }
        bind board = new Dashboard {
            slots: new Slots { values: [array: new result<integer, string>::Ok(9)] }
        };
        match on read(board, 0) {
            case Ok(value) { print(value); }
            case Err(reason) { print(reason); }
        }
        match on read(board, 1) {
            case Ok(value) { print(value); }
            case Err(reason) { print(reason); }
        }
    "#;
    assert_eq!(output(source), "9\nout of bounds\n");
}

#[test]
fn an_annotation_guides_the_fallback_when_receiver_is_not_a_binding() {
    let source = r#"
        bind zero: option<integer> = array_get_or(
            [array: <option<integer>>], 0, identity(missing())
        );
        bind one: option<integer> = map_get_or(
            [map: <string, option<integer>>], "absent", missing()
        );
        assert(zero == one);
        print("annotated");
    "#;
    assert_eq!(output(source), "annotated\n");
}

#[test]
fn locally_shadowing_functions_use_their_own_parameter_shapes() {
    let source = r#"
        pure funcra map_get_or(
            source: map<string, option<integer>>, index: integer, fallback: option<boolean>
        ) -> option<boolean> {
            return fallback;
        }
        bind values = [map: <string, option<integer>>];
        bind selected = map_get_or(values, 0, missing());
        assert(selected == new option<boolean>::None());
        print("user function");
    "#;
    assert_eq!(output(source), "user function\n");
}

#[test]
fn known_receiver_type_wins_over_the_outer_result_annotation() {
    rejects(
        r#"
            bind values = [map: <string, option<integer>>];
            bind result: option<boolean> = map_get_or(values, "absent", missing());
        "#,
        Kind::TypeMismatch,
        "expected variant option<boolean>, found variant option<integer>",
    );
}

#[test]
fn key_index_and_explicit_fallback_types_are_still_checked() {
    let invalid = [
        (
            r#"bind source = [map: <string, option<integer>>];
               bind result = map_get_or(source, 1, missing());"#,
            "expected string, found integer",
        ),
        (
            r#"bind source = [array: <option<integer>>];
               bind result = array_get_or(source, false, missing());"#,
            "expected integer, found boolean",
        ),
        (
            r#"bind source = [array: <option<integer>>];
               bind result = array_get_or(source, 0, missing::<boolean>());"#,
            "expected variant option<integer>, found variant option<boolean>",
        ),
    ];
    for (source, message) in invalid {
        rejects(source, Kind::TypeMismatch, message);
    }
}
