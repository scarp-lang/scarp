use scarp::diagnostics::DiagnosticKind as Kind;

const DECLARATIONS: &str = r#"
    pure funcra blank<T>() -> list<T> { return [list: <T>]; }
    pure funcra absent<T>(items: list<T> = [list: <T>]) -> T { return items[0]; }
    pure funcra pick<T>(seed: T, items: list<T>) -> list<T> { return items; }
    pure funcra pair<T, U>(a: T, b: U, trailing: list<U>) -> tuple<T, list<U>> {
        return (a, trailing);
    }
    pure funcra accept<T>(items: list<T>, other: list<T>) -> list<T> { return other; }
    pure funcra identity<T>(value: T) -> T { return value; }
"#;

fn source(fragment: &str) -> String {
    format!("{DECLARATIONS}\n{fragment}")
}

#[test]
fn a_concrete_sibling_infers_a_nested_return_only_call_in_either_order() {
    let program = source(
        r#"
        bind flags = pick(items: (identity(blank())), seed: true);
        bind words = pick("word", blank());
        bind ids = pick((7), blank());
        bind fraction = pick((0.1d), blank());
        print(flags, words, ids, fraction);
        print(pair(trailing: blank(), b: 2.0, a: "separate binding"));
    "#,
    );
    let mut out = Vec::new();
    scarp::run(&program, &mut out).unwrap();
    assert_eq!(out, b"[list: <boolean>] [list: <string>] [list: <integer>] [list: <decimal>]\n(\"separate binding\", [list: <float>])\n");
}

#[test]
fn lexical_names_supply_structural_types_inside_generic_functions() {
    let program = source(
        r#"
        pure funcra forward<T>(seed: T) -> list<T> {
            bind items = pick(items: blank(), seed: (seed));
            return items;
        }
        bind initial = [list: true];
        bind saved = accept(other: blank(), items: (initial));
        print(forward(8), saved);
        {
            bind initial = [list: "shadow"];
            print(accept(initial, blank()));
        }
    "#,
    );
    let mut out = Vec::new();
    scarp::run(&program, &mut out).unwrap();
    assert_eq!(
        out,
        b"[list: <integer>] [list: <boolean>]\n[list: <string>]\n"
    );
}

#[test]
fn sibling_inference_does_not_change_source_evaluation_order() {
    let program = source(
        r#"
        funcra trace<T>(value: T, items: list<T>) -> list<T> { print("call"); return items; }
        funcra reported_blank<T>() -> list<T> { print("blank"); return blank(); }
        bind original = "read only";
        bind items = trace(items: reported_blank(), value: original);
        print(items);
    "#,
    );
    let mut out = Vec::new();
    scarp::run(&program, &mut out).unwrap();
    assert_eq!(out, b"blank\ncall\n[list: <string>]\n");
}

#[test]
fn contextual_hints_cannot_override_checks_or_invent_unknown_types() {
    for (fragment, kind) in [
        (
            "bind wrong: list<boolean> = pick(4, blank());",
            Kind::TypeMismatch,
        ),
        (
            "bind wrong = pick::<boolean>(4, blank());",
            Kind::TypeMismatch,
        ),
        (
            "bind wrong = pick(4, blank::<boolean>());",
            Kind::GenericArguments,
        ),
        (
            "bind unknown = accept(blank(), blank());",
            Kind::GenericArguments,
        ),
        ("bind missing = pick(unbound, blank());", Kind::UnknownName),
        ("bind wrong = pick(seed: 1, seed: 2);", Kind::CallArguments),
    ] {
        let error = scarp::compile(&source(fragment)).unwrap_err();
        assert_eq!(error.kind, kind, "{fragment}: {error:?}");
    }
}

#[test]
fn io_and_bigint_tuple_signatures_infer_arguments_only_when_unshadowed() {
    let program = source(
        r#"
        print(if true { "done" } else { ask_or(identity(absent()), "") });
        bind result = if true { (bigint("1"), bigint("2")) }
            else { bigint_divmod(identity(absent()), absent()) };
        print(result);
    "#,
    );
    let mut out = Vec::new();
    scarp::run(&program, &mut out).unwrap();
    assert_eq!(out, b"done\n(1, 2)\n");

    let shadowed = source(
        r#"
        pure funcra bigint_divmod(flag: boolean) -> boolean { return flag; }
        print(false and bigint_divmod(absent()));
    "#,
    );
    out.clear();
    scarp::run(&shadowed, &mut out).unwrap();
    assert_eq!(out, b"false\n");

    for fragment in [
        "bind x = bigint_divmod(absent());",
        "bind x = ask_or(fallback: absent());",
    ] {
        let error = scarp::compile(&source(fragment)).unwrap_err();
        assert_eq!(error.kind, Kind::GenericArguments, "{fragment}: {error:?}");
    }
}
