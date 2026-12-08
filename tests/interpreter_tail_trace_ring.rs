use scarp::{diagnostics::DiagnosticKind, RunError};

#[test]
fn wrapped_tail_trace_reports_distinct_callsites_in_newest_first_order() {
    let source = r#"
        pure funcra descend(n: integer, total: integer) -> integer {
            if n == 0 {
                bind zero = 0;
                return total / zero;
            }
            if n % 2 == 0 {
                return descend(n - 1, total + 1);
            }
            return descend(n - 1, total + 2);
        }
        print("pending");
        print(descend(80, 0));
    "#;
    let mut stdout = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut stdout).unwrap_err() else {
        panic!("expected division-by-zero diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::DivisionByZero);
    assert!(stdout.is_empty());
    assert_eq!(error.related.len(), 16);
    for (index, related) in error.related.iter().enumerate() {
        let expected = if index % 2 == 0 {
            "descend(n - 1, total + 2)"
        } else {
            "descend(n - 1, total + 1)"
        };
        assert_eq!(&source[related.span.start..related.span.end], expected);
    }
    assert_eq!(scarp::check(source).unwrap_err(), error);
}

#[test]
fn mutual_tail_trace_keeps_the_alternating_sites_in_logical_order() {
    let source = r#"
        pure funcra first(n: integer) -> integer {
            if n == 0 { return 1 / n; }
            return second(n - 1);
        }
        pure funcra second(n: integer) -> integer { return first(n - 1); }
        print("already queued");
        print(first(60));
    "#;
    let options = scarp::ExecutionOptions {
        max_call_depth: 1,
        ..scarp::ExecutionOptions::default()
    };
    let mut stdout = Vec::new();
    let RunError::Diagnostic(error) =
        scarp::run_with_options(source, &mut stdout, options).unwrap_err()
    else {
        panic!("expected original arithmetic diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::DivisionByZero);
    assert!(stdout.is_empty());
    assert_eq!(error.related.len(), 16);
    for (index, related) in error.related.iter().enumerate() {
        let expected = if index % 2 == 0 {
            "first(n - 1)"
        } else {
            "second(n - 1)"
        };
        assert_eq!(&source[related.span.start..related.span.end], expected);
    }
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
}
