use scarp::{diagnostics::DiagnosticKind, RunError};

#[test]
fn postconditions_with_nested_calls_preserve_shared_inputs_until_their_last_read() {
    let source = r#"
        pure funcra same(s: string, t: string) -> boolean { return s == t; }
        pure funcra check(a: string, b: string) -> string
            needs text_len(a) > 0;
            ensures same(a, b);
            ensures same(a, result);
            ensures same(b, result);
            { return b; }
        print(check("payload", "payload"));
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"payload\n");
    assert!(scarp::check(source).is_ok());
}

#[test]
fn contract_retirement_preserves_first_failure_and_atomic_output() {
    let source = r#"
        pure funcra same(s: string, t: string) -> boolean { return s == t; }
        pure funcra check(a: string, b: string) -> string
            ensures same(a, "a");
            ensures same(b, "other");
            ensures result == "never";
            { return b; }
        print("pending");
        print(check("a", "b"));
    "#;
    let mut out = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut out).unwrap_err() else {
        panic!("expected contract diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::ContractViolation);
    assert!(source[error.span.start..error.span.end].contains("same(b, \"other\")"));
    assert!(out.is_empty());
    assert_eq!(scarp::check(source).unwrap_err(), error);
}
