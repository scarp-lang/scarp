use scarp::{diagnostics::DiagnosticKind, ExecutionOptions, RunError};

#[test]
fn immutable_set_retains_old_snapshots_and_updates_nested_output() {
    let source = r#"
        pure funcra a() -> array<list<string>, 2> {
            return [array: [list: "Ω"], [list: "foo", "世界"]];
        }
        pure funcra l() -> list<list<string>> {
            return [list: [list: "Ω"], [list: "foo", "世界"]];
        }
        bind old_a = a();
        bind old_l = l();
        print(array_set(old_a, 0, [list: "must not alias"]));
        eprint(list_set(old_l, 0, [list: "must not alias"]));
        print(array_set(array_set(a(), 0, [list: "🎼", "Καλημέρα"]), 1, [list: ""]));
        eprint(list_set(list_set(l(), 0, [list: "🎼", "Καλημέρα"]), 1, [list: ""]));
        print(old_a);
        eprint(old_l);
    "#;
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_io(source, &mut out, &mut err).unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "[array: [list: \"must not alias\"], [list: \"foo\", \"世界\"]]\n[array: [list: \"🎼\", \"Καλημέρα\"], [list: \"\"]]\n[array: [list: \"Ω\"], [list: \"foo\", \"世界\"]]\n"
    );
    assert_eq!(
        String::from_utf8(err).unwrap(),
        "[list: [list: \"must not alias\"], [list: \"foo\", \"世界\"]]\n[list: [list: \"🎼\", \"Καλημέρα\"], [list: \"\"]]\n[list: [list: \"Ω\"], [list: \"foo\", \"世界\"]]\n"
    );
}

#[test]
fn logical_snapshot_and_output_thresholds_do_not_depend_on_uniqueness() {
    for kind in ["array", "list"] {
        let literal = format!("[{kind}: \"short\", \"東西\", \"🎧\"]");
        let expression = format!("{kind}_set({literal}, 1, \"longer ♫ value\")");
        let unique = format!("print({expression});");
        let shared =
            format!("bind input={literal}; print({kind}_set(input, 1, \"longer ♫ value\"));");
        let threshold = |source: &str, options: fn(usize) -> ExecutionOptions| {
            let (mut low, mut high) = (0, 10_000);
            assert!(scarp::check_with_options(source, options(high)).is_ok());
            while low < high {
                let middle = low + (high - low) / 2;
                if scarp::check_with_options(source, options(middle)).is_ok() {
                    high = middle;
                } else {
                    low = middle + 1;
                }
            }
            low
        };
        let bytes = |max_array_bytes| ExecutionOptions {
            max_array_bytes,
            ..ExecutionOptions::default()
        };
        let capture = |max_capture_bytes| ExecutionOptions {
            max_capture_bytes,
            ..ExecutionOptions::default()
        };
        assert_eq!(threshold(&unique, bytes), threshold(&shared, bytes));
        assert_eq!(threshold(&unique, capture), threshold(&shared, capture));
    }
}

#[test]
fn invalid_set_index_reports_its_span_before_any_output_is_committed() {
    for (kind, expected) in [
        ("array", DiagnosticKind::ArrayIndex),
        ("list", DiagnosticKind::ListIndex),
    ] {
        for index in ["-1", "2", "9223372036854775807"] {
            let source = format!(
                "print(\"staged\"); eprint(\"discard\"); print({kind}_set([{kind}: 7, 8], {index}, 0));"
            );
            let (mut out, mut err) = (Vec::new(), Vec::new());
            let result = scarp::run_with_io(&source, &mut out, &mut err);
            let Err(RunError::Diagnostic(error)) = result else {
                panic!("expected bounds")
            };
            assert_eq!(error.kind, expected);
            assert_eq!(&source[error.span.start..error.span.end], index);
            assert!(out.is_empty() && err.is_empty());
        }
    }
}
