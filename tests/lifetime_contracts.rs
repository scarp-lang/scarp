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
fn needs_retirement_preserves_defaults_and_interleaved_future_ensures() {
    let source = r#"
        pure funcra same(s: string, t: string) -> boolean { return s == t; }
        pure funcra choose(default_only: string, first: string, shared: string,
                           result_text: string = default_only) -> string
            ensures same(shared, result);
            needs same(first, "first");
            needs same(shared, result_text);
            { return result_text; }
        print(choose("kept by default alias", "first", "kept by default alias"));
        print(choose("unused in this call", "first", "explicit", "explicit"));
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"kept by default alias\nexplicit\n");
    assert!(scarp::check(source).is_ok());
}

#[test]
fn needs_retirement_keeps_the_first_failed_precondition_and_atomic_output() {
    let source = r#"
        pure funcra same(s: string, t: string) -> boolean { return s == t; }
        pure funcra validate(one: string, two: string, three: string) -> string
            ensures same(result, three);
            needs same(one, "OK");
            needs same(two, "expected");
            needs same(three, "later");
            { return "unreachable"; }
        print("buffered");
        print(validate("OK", "wrong", "also wrong"));
    "#;
    let mut out = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut out).unwrap_err() else {
        panic!("expected contract diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::ContractViolation);
    assert!(source[error.span.start..error.span.end].contains("same(two, \"expected\")"));
    assert!(out.is_empty());
    assert_eq!(scarp::check(source).unwrap_err(), error);
}

#[test]
fn default_retirement_preserves_aliases_and_skipped_default_order() {
    let source = r#"
        pure funcra checked(s: string) -> string {
            assert(text_len(s) > 0);
            return s;
        }
        pure funcra f(seed: string, transient: string = seed,
                      used: string = checked(transient)) -> string
            needs text_len(used) > 0;
            ensures text_len(result) > 0;
            { return used; }
        print(f("computed twice"));
        print(f("", "", "provided instead"));
        print(f("", "provided intermediate"));
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(
        out,
        b"computed twice\nprovided instead\nprovided intermediate\n"
    );
    assert!(scarp::check(source).is_ok());
}

#[test]
fn failed_nested_default_preserves_its_original_diagnostic_and_atomic_output() {
    let source = r#"
        pure funcra checked(s: string) -> string {
            assert(text_len(s) > 3);
            return s;
        }
        pure funcra f(seed: string, default_only: string = seed,
                      checked_default: string = checked(default_only)) -> string
            needs text_len(checked_default) > 0;
            { return checked_default; }
        print("buffered");
        print(f("bad"));
    "#;
    let mut out = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut out).unwrap_err() else {
        panic!("expected failed nested default");
    };
    assert_eq!(error.kind, DiagnosticKind::AssertionFailure);
    assert!(source[error.span.start..error.span.end].contains("text_len(s) > 3"));
    assert!(out.is_empty());
    assert_eq!(scarp::check(source).unwrap_err(), error);
}

#[test]
fn large_postcondition_masks_preserve_inline_and_owned_arguments() {
    let clauses = std::iter::repeat("text_len(result) > minimum and text_len(keep) == minimum")
        .take(100)
        .collect::<Vec<_>>()
        .join("; ensures ");
    let source = format!(
        "pure funcra qualified(body: string, keep: string, minimum: integer) -> string
            ensures {clauses};
            {{ return body + \"!\"; }}
        print(qualified(\"long\", \"abc\", 3));"
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"long!\n");
    assert!(scarp::check(&source).is_ok());
}
