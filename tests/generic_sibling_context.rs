use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
    ExecutionOptions,
};

const PREAMBLE: &str = r#"
pure funcra blank<T>() -> list<T> { return [list: <T>]; }
pure funcra choose<T>(fallback:list<T>, known:list<T>) -> list<T> { return known; }
"#;

fn run(body: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let source = format!("{PREAMBLE}\n{body}");
    scarp::run(&source, &mut out).unwrap();
    out
}

#[test]
fn a_later_binding_guides_a_nested_call_without_result_annotation() {
    let out = run(r#"
            bind known: list<integer> = [list: 7, 9];
            bind values = choose(blank(), ((known)));
            print(list_len(values), values[0], values[1]);
            "#);
    assert_eq!(out, b"2 7 9\n");
}

#[test]
fn sibling_hints_walk_nested_calls_and_honor_scope_shadowing() {
    let out = run(r#"
            bind known: list<integer> = [list: 21];
            if true {
                bind known: list<string> = [list: "inner"];
                bind result = choose(choose(blank(), blank()), known);
                print(result[0]);
            }
            bind result = choose(choose(blank(), blank()), known);
            print(result[0]);
            "#);
    assert_eq!(out, b"inner\n21\n");
}

#[test]
fn scalar_known_argument_and_constrained_abstract_parameter_guide_generic_result() {
    let out = run(r#"
            pure funcra prepare<T>(scalar:T, fallback:list<T>) -> list<T> {
                return list_push(fallback, scalar);
            }
            pure funcra abstract<T: Numeric>(scalar:T) -> list<T> {
                return prepare(scalar, blank());
            }
            bind parsed = prepare(0.125d, blank());
            bind wrapped = abstract::<integer>(17);
            print(parsed[0], wrapped[0]);
            "#);
    assert_eq!(out, b"0.125 17\n");
}

#[test]
fn named_siblings_use_declared_slots_not_source_positions() {
    let out = run(r#"
            pure funcra select<V, K>(fallback:list<V>, unrelated:K, known:list<V>) -> list<V> {
                return known;
            }
            bind words: list<string> = [list: "right"];
            bind result = select(known:words, unrelated:false, fallback:blank());
            print(result[0]);
            "#);
    assert_eq!(out, b"right\n");
}

#[test]
fn conflicts_and_missing_anchors_do_not_invent_arguments() {
    let source = |body| format!("{PREAMBLE}\n{body}");
    let no_anchor = scarp::compile(&source("bind result = choose(blank(), blank());")).unwrap_err();
    assert_eq!(no_anchor.kind, DiagnosticKind::GenericArguments);
    assert!(no_anchor.message.contains("cannot infer type parameter"));

    let conflict_source =
        source("bind a = [list: 1]; bind b = [list: true]; bind result = choose(a, b);");
    let conflict = scarp::compile(&conflict_source).unwrap_err();
    assert_eq!(conflict.kind, DiagnosticKind::GenericArguments);
    assert!(conflict.message.contains("conflicting types"));
    assert_eq!(
        &conflict_source[conflict.span.start..conflict.span.end],
        "b"
    );

    let explicit = scarp::compile(&source(
        "bind a = [list: true]; bind result = choose::<integer>(blank(), a);",
    ))
    .unwrap_err();
    assert_eq!(explicit.kind, DiagnosticKind::TypeMismatch);

    let invalid_label = scarp::compile(&source(
        "bind a = [list: true]; bind result = choose(other:a, fallback:blank::<boolean>());",
    ))
    .unwrap_err();
    assert_eq!(invalid_label.kind, DiagnosticKind::CallArguments);
}

#[test]
fn separately_linked_named_calls_infer_from_rigid_module_local_bindings() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "lib.srp",
            "pub pure funcra blank<T>() -> list<T> { return [list: <T>]; }
             pub pure funcra choose<T>(fallback:list<T>, known:list<T>) -> list<T> { return known; }",
        )
        .unwrap();
    loader
        .insert(
            "main.srp",
            r#"
            import "lib.srp" as lib;
            bind known: list<boolean> = [list: false, true];
            bind result = lib.choose(known: known, fallback: lib.blank());
            print(result[1]);
            "#,
        )
        .unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, b"true\n");
    assert!(err.is_empty());
}
