use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

#[test]
fn exact_overshifts_of_decimal_limbs_need_no_magnitude_scratch() {
    let digits = format!("9{}", "7".repeat(1799));
    for (sign, answer, result_bytes) in [("", "0", 0), ("-", "-1", 4)] {
        let source = format!(
            "print(\"queued\"); print(bigint_shr(bigint(\"{sign}{digits}\"),9223372036854775807));"
        );
        let mut options = ExecutionOptions {
            max_bigint_bytes: 800 + result_bytes,
            ..ExecutionOptions::default()
        };
        options.limits.max_steps = 20_000;
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        scarp::run_with_io_and_options(&source, &mut stdout, &mut stderr, options).unwrap();
        assert_eq!(stdout, format!("queued\n{answer}\n").as_bytes());
        assert!(stderr.is_empty());

        options.max_bigint_bytes -= 1;
        stdout.clear();
        let RunError::Diagnostic(error) =
            scarp::run_with_io_and_options(&source, &mut stdout, &mut stderr, options).unwrap_err()
        else {
            panic!("expected a BigInt quota diagnostic")
        };
        assert_eq!(error.kind, Kind::BigIntLimit);
        assert!(stdout.is_empty() && stderr.is_empty());
    }
}

#[test]
fn uncertain_wide_counts_still_use_the_exact_width_and_signed_floor() {
    // 10^18+3 has three decimal limbs, actual width 60, conservative bound 61.
    let source = [
        "bind p=bigint(\"1000000000000000003\");",
        "bind n=bigint(\"-1000000000000000003\");",
        "print(bigint_shr(p,58),bigint_shr(p,59),bigint_shr(p,60),bigint_shr(p,61));",
        "print(bigint_shr(n,58),bigint_shr(n,59),bigint_shr(n,60),bigint_shr(n,61));",
    ]
    .join("\n");
    let mut output = Vec::new();
    scarp::run(&source, &mut output).unwrap();
    assert_eq!(output, b"3 1 0 0\n-4 -2 -1 -1\n");
}
