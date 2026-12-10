//! Existing-key edits may reuse private backing, never mutate aliases.

use scarp::{diagnostics::DiagnosticKind, ExecutionOptions, RunError};

const SOURCE: &str = r#"
    pure funcra make() -> map<string, list<string>> {
        return [map: "z": [list: "last"], "a": [list: "first"],
                     "λ": [list: "𝄞 sound"]];
    }
    bind original = make();
    bind sharing = original;
    bind edited = map_remove(map_set(make(), "λ", [list: "replaced"]), "z");
    bind snapshot = map_remove(map_set(sharing, "λ", [list: "replaced"]), "z");
    assert(edited == snapshot);
    print(map_keys(edited));
    print(map_values(edited));
    print(map_keys(original));
    print(map_values(original));
"#;

#[test]
fn temporary_existing_edits_keep_canonical_order_and_snapshots() {
    let mut out = Vec::new();
    scarp::check(SOURCE).unwrap();
    scarp::run(SOURCE, &mut out).unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "[list: \"a\", \"λ\"]\n[list: [list: \"first\"], [list: \"replaced\"]]\n\
         [list: \"a\", \"z\", \"λ\"]\n[list: [list: \"first\"], [list: \"last\"], [list: \"𝄞 sound\"]]\n"
    );
}

#[test]
fn unique_existing_edits_keep_allocation_and_capture_checks_atomic() {
    let source = r#"
        bind make = [map: 2: "b", 1: "a"];
        print("discarded on failure");
        print(map_set(make, 2, "new"));
        print(map_remove([map: 2: "b", 1: "a"], 1));
    "#;
    let mut plain = Vec::new();
    scarp::run(source, &mut plain).unwrap();
    for kind in [DiagnosticKind::MapAllocation, DiagnosticKind::CaptureLimit] {
        let run = |bound: usize| {
            let options = if kind == DiagnosticKind::MapAllocation {
                ExecutionOptions {
                    max_array_bytes: bound,
                    ..ExecutionOptions::default()
                }
            } else {
                ExecutionOptions {
                    max_capture_bytes: bound,
                    ..ExecutionOptions::default()
                }
            };
            let (mut out, mut err) = (Vec::new(), Vec::new());
            let result = scarp::run_with_io_and_options(source, &mut out, &mut err, options);
            (result, out, err)
        };
        let (mut low, mut high) = (0, 4_096);
        assert!(run(high).0.is_ok());
        while high - low > 1 {
            let middle = (low + high) / 2;
            if run(middle).0.is_ok() {
                high = middle;
            } else {
                low = middle;
            }
        }
        let (result, out, err) = run(low);
        let RunError::Diagnostic(error) = result.unwrap_err() else {
            panic!("expected accounting diagnostic");
        };
        assert_eq!(error.kind, kind);
        assert!(out.is_empty() && err.is_empty());
        let (result, out, err) = run(high);
        result.unwrap();
        assert_eq!(out, plain);
        assert!(err.is_empty());
    }
}
