use scarp::{diagnostics::DiagnosticKind, RunError};

#[test]
fn named_supplied_runs_leave_only_omitted_defaults_to_evaluate() {
    let source = r#"
        pure funcra nonempty(source: string) -> string {
            assert(text_len(source) > 0);
            return source;
        }
        pure funcra label(base: string, a: string = base,
                          b: string = nonempty(a), c: string = nonempty(""),
                          d: string = nonempty(c), e: string = nonempty("")) -> string
            ensures result == b + d + e;
            needs text_len(d) > 0;
            { return b + d + e; }
        print(label(e: "!", c: "हिंदी", base: "discarded", a: "right"));
        print(label(e: "!", c: "हिंदी", base: "with default "));
    "#;
    let mut stdout = Vec::new();
    scarp::run(source, &mut stdout).unwrap();
    assert_eq!(stdout, "rightहिंदी!\nwith default हिंदी!\n".as_bytes());
    scarp::check(source).unwrap();
}

#[test]
fn omitted_defaults_preserve_the_first_nested_error_around_supplied_slots() {
    let source = r#"
        pure funcra reject_early() -> string {
            assert(false, "first omitted default");
            return "";
        }
        pure funcra reject_late() -> string {
            assert(false, "second omitted default");
            return "";
        }
        pure funcra f(required: string, a: string = required,
                      b: string = reject_early(), c: string = a,
                      d: string = reject_late()) -> string { return d; }
        print("hidden");
        print(f(required: "seed", a: "supplied", c: "supplied"));
    "#;
    let mut stdout = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut stdout).unwrap_err() else {
        panic!("expected a default-expression diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::AssertionFailure);
    assert!(error.message.contains("first omitted default"));
    assert!(!error.message.contains("second omitted default"));
    assert_eq!(error, scarp::check(source).unwrap_err());
    assert!(stdout.is_empty());
}
