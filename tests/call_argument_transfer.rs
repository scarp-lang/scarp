use scarp::{diagnostics::DiagnosticKind, ExecutionOptions, RunError};

#[test]
fn nested_argument_suffixes_do_not_displace_earlier_values_or_named_slots() {
    let source = r#"
        funcra trace(n: integer) -> integer {
            print(n);
            return n;
        }
        funcra named(first: integer, second: integer, third: integer = 9) -> integer {
            return 100*first + 10*second + third;
        }
        print(5000 + named(second: trace(2), first: named(trace(1), trace(0), 3), third: trace(4)));
        print(named(second: 3, first: 2));
    "#;
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(
        output,
        b"2
1
0
4
15324
239
"
    );
}

#[test]
fn terminal_transfer_keeps_outgoing_aliases_but_reopens_omitted_defaults() {
    let source = r#"
        pure funcra copy(n: integer, first: string, second: string, suffix: string = "default") -> string
            needs text_len(first) > 0;
            needs text_len(second) > 0;
        {
            if n == 0 { return first + ":" + second + ":" + suffix; }
            return copy(second: first, n: n - 1, first: second);
        }
        print(copy(first: "क", second: "🐈", n: 19, suffix: "supplied"));
    "#;
    let opts = ExecutionOptions {
        max_call_depth: 1,
        max_calls: 30,
        ..ExecutionOptions::default()
    };
    let mut output = Vec::new();
    scarp::run_with_options(source, &mut output, opts).unwrap();
    assert_eq!(
        output,
        "🐈:क:default
"
        .as_bytes()
    );
}

#[test]
fn caller_argument_evaluation_order_and_quota_failures_still_rollback() {
    let source = r#"
        funcra trace(value: integer) -> integer {
            print("argument", value);
            return value;
        }
        funcra flag(a: integer, b: integer) -> integer
            needs a < b;
        { return a; }
        print("queued");
        print(flag(b: trace(3), a: trace(4)));
    "#;
    let mut output = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut output).unwrap_err() else {
        panic!("expected a contract diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::ContractViolation);
    assert!(output.is_empty());
    for steps in 0..85 {
        let mut opts = ExecutionOptions::default();
        opts.limits.max_steps = steps;
        let RunError::Diagnostic(error) =
            scarp::run_with_options(source, &mut output, opts).unwrap_err()
        else {
            panic!("expected an execution diagnostic");
        };
        assert!(matches!(
            error.kind,
            DiagnosticKind::ExecutionLimit | DiagnosticKind::ContractViolation
        ));
        assert!(output.is_empty());
    }
}
