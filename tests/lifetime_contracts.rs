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

#[test]
fn precondition_retirement_preserves_default_aliases_and_nested_checks() {
    let source = r#"
        pure funcra same(a: string, b: string) -> boolean { return a == b; }
        pure funcra f(unused: string, first: string, second: string, body: string,
                      alias: string = unused) -> string
            needs same(first, "one");
            ensures same(body, result);
            needs same(alias, "also") and same(second, "two");
            needs text_len(second) > 0;
            { return body; }
        print(f(first: "one", body: "returned", second: "two", unused: "also"));
    "#;
    let mut out = Vec::new();
    scarp::check(source).unwrap();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"returned\n");
}

#[test]
fn precondition_retirement_preserves_failure_order_and_discarded_output() {
    for (first, second, failed_clause) in [
        ("wrong", "two", "same(first, \"one\")"),
        ("one", "wrong", "same(second, \"two\")"),
    ] {
        let source = format!(
            r#"
                pure funcra same(a: string, b: string) -> boolean {{ return a == b; }}
                pure funcra f(first: string, second: string) -> integer
                    needs same(first, "one");
                    ensures result == 0;
                    needs same(second, "two");
                    needs 1 / 0 == 0;
                    {{ return 0; }}
                print("pending");
                print(f("{first}", "{second}"));
            "#,
        );
        let mut out = Vec::new();
        let RunError::Diagnostic(error) = scarp::run(&source, &mut out).unwrap_err() else {
            panic!("expected contract diagnostic");
        };
        assert_eq!(error.kind, DiagnosticKind::ContractViolation);
        assert!(source[error.span.start..error.span.end].contains(failed_clause));
        assert!(out.is_empty());
        assert_eq!(scarp::check(&source).unwrap_err(), error);
    }
}

#[test]
fn last_default_read_and_named_skip_preserve_aliases_and_contracts() {
    let source = r#"
        pure funcra copied(x: string) -> string { return x; }
        pure funcra check_first(a: string) -> boolean { return text_len(a) > 0; }
        pure funcra f(unused: string, seed: string, guard: string,
                      alias: string = copied(seed),
                      scratch: string = copied(alias),
                      answer: integer = text_len(scratch)) -> integer
            needs check_first(guard);
            ensures answer == result;
            { return answer; }
        print(f("dead", "long seed", "guard"));
        print(f("dead", "long seed", "guard", scratch: "supplied"));
        print(f(seed: "long seed", unused: "dead", guard: "guard", alias: "other"));
    "#;
    let mut out = Vec::new();
    scarp::check(source).unwrap();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"9\n8\n5\n");
}

#[test]
fn default_diagnostic_precedes_needs_without_publishing_output() {
    let source = r#"
        pure funcra divide_by_length(s: string) -> integer { return 4 / text_len(s); }
        pure funcra f(unused: string, seed: string, divisor: string = seed,
                      broken: integer = divide_by_length(divisor)) -> integer
            needs false;
            { return broken; }
        print("pending");
        print(f("dead", ""));
    "#;
    let mut out = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut out).unwrap_err() else {
        panic!("expected checked arithmetic diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::DivisionByZero);
    assert!(out.is_empty());
    assert_eq!(scarp::check(source).unwrap_err(), error);
}
