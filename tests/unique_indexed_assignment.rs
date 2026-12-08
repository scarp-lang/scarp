use scarp::{
    diagnostics::DiagnosticKind,
    limits::ExecutionUsage,
    resolver::{CallableCatalog, HostArguments},
    ExecutionOptions, RunError,
};

#[test]
fn indexed_updates_reuse_unshared_values_without_changing_retained_snapshots() {
    let source = r#"
        funcra choose(old: string) -> string { print(old); return "世界♫"; }
        var rows = [array: "α", "previous", "δ"];
        var pair = ("α", "previous", "δ");
        print(rows, pair);
        bind recorded_rows = rows;
        bind recorded_pair = pair;
        rows[1] = choose(rows[1]);
        pair[1] = choose(pair[1]);
        print(rows, pair);
        print(recorded_rows, recorded_pair);
        var independent_rows = [array: "β", "changing"];
        var independent_pair = ("β", "changing");
        independent_rows[0] = choose(independent_rows[0]);
        independent_pair[0] = choose(independent_pair[0]);
        independent_rows[1] = "";
        independent_pair[1] = "";
        print(independent_rows, independent_pair);
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        concat!(
            "[array: \"α\", \"previous\", \"δ\"] (\"α\", \"previous\", \"δ\")\n",
            "previous\nprevious\n",
            "[array: \"α\", \"世界♫\", \"δ\"] (\"α\", \"世界♫\", \"δ\")\n",
            "[array: \"α\", \"previous\", \"δ\"] (\"α\", \"previous\", \"δ\")\n",
            "β\nβ\n",
            "[array: \"世界♫\", \"\"] (\"世界♫\", \"\")\n",
        )
    );
}

#[test]
fn logical_indexed_update_receipts_and_last_value_match_with_an_alias() {
    for (kind, literal) in [
        ("array<string, 2>", r#"[array: "α", "original"]"#),
        ("tuple<string, string>", r#"("α", "original")"#),
    ] {
        let invoke = |shared: bool| {
            let alias = if shared { "bind prior=t;" } else { "" };
            let use_alias = if shared {
                "assert(prior[1]==\"original\");"
            } else {
                ""
            };
            let src = format!(
                "pure funcra update() -> {kind} {{
                    var t={literal};
                    {alias}
                    t[1]=\"Ω🎧\";
                    {use_alias}
                    return t;
                }}"
            );
            let compiled = scarp::compile(&src).unwrap();
            let signature = compiled.function_type_id(0).unwrap();
            let catalog = CallableCatalog::from_program(compiled);
            let slot = catalog.slot_bound(signature, 0).unwrap();
            let mut usage = ExecutionUsage::default();
            let value = slot
                .invoke_with_usage_and_options(
                    HostArguments::positional(vec![]),
                    &mut std::io::sink(),
                    &mut std::io::sink(),
                    ExecutionOptions::default(),
                    &mut usage,
                )
                .unwrap();
            (value, usage)
        };
        let ((unique, unique_usage), (shared, shared_usage)) = (invoke(false), invoke(true));
        assert_eq!(unique, shared);
        assert_ne!((unique_usage.tuple_bytes, unique_usage.array_bytes), (0, 0));
        assert_eq!(unique_usage.tuple_bytes, shared_usage.tuple_bytes);
        assert_eq!(unique_usage.array_bytes, shared_usage.array_bytes);
        // The explicit retained alias adds source operations, not storage charges.
        assert!(shared_usage.steps > unique_usage.steps);
    }
}

#[test]
fn array_index_validation_precedes_a_failing_rhs_and_keeps_output_atomic() {
    let src = r#"funcra failing() -> integer { return 1/0; }
                 print("pending"); var v=[array: 1, 2]; var index=-1; v[index]=failing();"#;
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let Err(RunError::Diagnostic(error)) = scarp::run_with_io(src, &mut out, &mut err) else {
        panic!("expected a bounds failure")
    };
    assert_eq!(error.kind, DiagnosticKind::ArrayIndex);
    assert_eq!(&src[error.span.start..error.span.end], "index");
    assert!(out.is_empty() && err.is_empty());
}
