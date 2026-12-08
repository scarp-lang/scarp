use scarp::{diagnostics::DiagnosticKind, ExecutionOptions, RunError};

#[test]
fn captured_aliases_and_composite_metrics_survive_nested_permutations() {
    let source = r#"
        pure funcra a() -> array<array<string, 1>, 3> {
            return [array: [array: "α"], [array: "東京"], [array: ""]];
        }
        pure funcra l() -> list<list<string>> {
            return [list: [list: "α"], [list: "東京"], [list: ""]];
        }
        bind shared_a = a();
        bind shared_l = l();
        print(shared_a);
        eprint(shared_l);
        print(array_swap(array_reverse(a()), 1, 2));
        eprint(list_swap(list_reverse(l()), 1, 2));
        print(array_swap(array_reverse(shared_a), 1, 2));
        eprint(list_swap(list_reverse(shared_l), 1, 2));
        print(shared_a[0][0], shared_l[0][0]);
    "#;
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_io(source, &mut out, &mut err).unwrap();
    assert_eq!(
        out,
        concat!(
            "[array: [array: \"α\"], [array: \"東京\"], [array: \"\"]]\n",
            "[array: [array: \"\"], [array: \"α\"], [array: \"東京\"]]\n",
            "[array: [array: \"\"], [array: \"α\"], [array: \"東京\"]]\n",
            "α α\n",
        )
        .as_bytes()
    );
    assert_eq!(
        err,
        concat!(
            "[list: [list: \"α\"], [list: \"東京\"], [list: \"\"]]\n",
            "[list: [list: \"\"], [list: \"α\"], [list: \"東京\"]]\n",
            "[list: [list: \"\"], [list: \"α\"], [list: \"東京\"]]\n",
        )
        .as_bytes()
    );
}

#[test]
fn unique_permutations_spend_exactly_the_same_snapshot_bytes_as_shared() {
    for (kind, diagnostic) in [
        ("array", DiagnosticKind::ArrayAllocation),
        ("list", DiagnosticKind::ListAllocation),
    ] {
        let value = format!("[{kind}: \"red\", \"青\", \"green\"]");
        let unique = format!("print({kind}_swap({kind}_reverse({value}), 0, 1));");
        let shared = format!(
            "bind v={value}; bind reversed={kind}_reverse(v); print({kind}_swap(reversed,0,1));"
        );
        let threshold = |source: &str| {
            let passes = |max_array_bytes| {
                scarp::check_with_options(
                    source,
                    ExecutionOptions {
                        max_array_bytes,
                        ..ExecutionOptions::default()
                    },
                )
                .is_ok()
            };
            let (mut low, mut high) = (0, 10_000);
            assert!(passes(high));
            while low < high {
                let middle = low + (high - low) / 2;
                if passes(middle) {
                    high = middle;
                } else {
                    low = middle + 1;
                }
            }
            low
        };
        let units = threshold(&unique);
        assert_eq!(units, threshold(&shared));
        assert!(units > 0);
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let error = scarp::run_with_io_and_options(
            &unique,
            &mut out,
            &mut err,
            ExecutionOptions {
                max_array_bytes: units - 1,
                ..ExecutionOptions::default()
            },
        )
        .unwrap_err();
        let RunError::Diagnostic(error) = error else {
            panic!("expected allocation diagnostic");
        };
        assert_eq!(error.kind, diagnostic);
        assert!(out.is_empty() && err.is_empty());
    }
}
