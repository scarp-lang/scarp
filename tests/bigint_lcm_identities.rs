use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

#[test]
fn lcm_with_units_or_shared_magnitude_needs_no_extra_bigint_bytes() {
    let digits = format!("123456789{}", "012345678".repeat(199));
    let expected = format!("queued\n{digits}\n");
    for (setup, call, bytes) in [
        ("bind one=bigint(\"1\");", "bigint_lcm(one,x)", 804),
        ("bind one=bigint(\"-1\");", "bigint_lcm(x,one)", 804),
        ("bind y=bigint_abs(x);", "bigint_lcm(x,y)", 800),
        ("", "bigint_lcm(x,x)", 800),
    ] {
        let source =
            format!("print(\"queued\"); bind x=bigint(\"-{digits}\"); {setup} print({call});");
        let mut options = ExecutionOptions {
            max_bigint_bytes: bytes,
            ..ExecutionOptions::default()
        };
        let (mut out, mut err) = (Vec::new(), Vec::new());
        scarp::run_with_io_and_options(&source, &mut out, &mut err, options).unwrap();
        assert_eq!(out, expected.as_bytes());
        assert!(err.is_empty());

        out.clear();
        options.max_bigint_bytes -= 1;
        let RunError::Diagnostic(error) =
            scarp::run_with_io_and_options(&source, &mut out, &mut err, options).unwrap_err()
        else {
            panic!("expected BigInt allocation diagnostic");
        };
        assert_eq!(error.kind, Kind::BigIntLimit);
        assert!(out.is_empty() && err.is_empty());
    }
}

#[test]
fn zero_precedes_identities_and_unrelated_nonunit_inputs_still_reduce() {
    let source = r#"
        bind zero=bigint("0");
        bind one=bigint("-1");
        print(bigint_lcm(zero,one), bigint_lcm(one,zero), bigint_lcm(zero,zero));
        bind a=bigint("-42");
        print(bigint_lcm(a,bigint("-42")), bigint_lcm(a,bigint("15")));
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"0 0 0\n42 210\n");
}
