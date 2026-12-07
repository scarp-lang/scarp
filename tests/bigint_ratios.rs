use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};

fn run(source: &str, digits: usize) -> String {
    let mut output = Vec::new();
    scarp::run_with_options(
        source,
        &mut output,
        ExecutionOptions {
            max_bigint_digits: digits,
            ..ExecutionOptions::default()
        },
    )
    .unwrap();
    String::from_utf8(output).unwrap()
}

#[test]
fn signed_ratios_match_exact_scaled_integer_oracle() {
    let mut source = String::new();
    let mut expected = String::new();
    for a in -3_i64..=3 {
        for b in [-4_i64, -1, 1, 2, 5] {
            for c in -3_i64..=3 {
                for d in [-3_i64, -2, 1, 4] {
                    let cross = (a * d - c * b) * (b * d).signum();
                    source.push_str(&format!(
                        "print(bigint_ratio_cmp(bigint(\"{a}\"),bigint(\"{b}\"),bigint(\"{c}\"),bigint(\"{d}\")));\n"
                    ));
                    expected.push_str(&format!("{}\n", cross.signum()));
                }
            }
        }
    }
    assert_eq!(run(&source, 1), expected);
}

#[test]
fn ratio_ordering_works_at_input_digit_limit() {
    let base = "9".repeat(100);
    let source = format!(
        r#"
        bind n=bigint("{base}");
        bind one=bigint("1");
        bind two=bigint("2");
        print(bigint_ratio_cmp(n-one,n,n-two,n-one));
        print(bigint_ratio_cmp(n-two,n-one,n-one,n));
        print(bigint_ratio_cmp(n-one,-n,n-two,-(n-one)));
        print(bigint_ratio_cmp(n,n,-n,-n));
        "#
    );
    assert_eq!(run(&source, 100), "1\n-1\n-1\n0\n");
}

#[test]
fn invalid_denominators_have_precise_locations_and_do_not_publish_output() {
    for (call, needle) in [
        (
            r#"bigint_ratio_cmp(bigint("3"),bigint("0"),bigint("4"),bigint("1"))"#,
            r#"bigint("0")"#,
        ),
        (
            r#"bigint_ratio_cmp(bigint("3"),bigint("1"),bigint("4"),bigint("-0"))"#,
            r#"bigint("-0")"#,
        ),
    ] {
        let source = format!("print(\"before\"); print({call});");
        let mut output = Vec::new();
        let RunError::Diagnostic(error) = scarp::run(&source, &mut output).unwrap_err() else {
            panic!("expected a diagnostic");
        };
        assert_eq!(error.kind, Kind::NumericDomain);
        assert_eq!(&source[error.span.start..error.span.end], needle);
        assert!(output.is_empty());
    }
}

#[test]
fn ratio_comparison_is_typed_and_metered() {
    for call in [
        r#"bigint_ratio_cmp(bigint("1"),bigint("2"))"#,
        r#"bigint_ratio_cmp(1,bigint("2"),bigint("3"),bigint("4"))"#,
    ] {
        assert!(scarp::compile(&format!("print({call});")).is_err());
    }
    let source = r#"print("before"); print(bigint_ratio_cmp(bigint("165580141"),bigint("102334155"),bigint("102334155"),bigint("63245986")));"#;
    let mut output = Vec::new();
    let RunError::Diagnostic(error) = scarp::run_with_options(
        source,
        &mut output,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 100,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
    )
    .unwrap_err() else {
        panic!("expected a diagnostic");
    };
    assert_eq!(error.kind, Kind::ExecutionLimit);
    assert!(output.is_empty());
}

#[test]
fn shared_and_dominating_ratio_parts_obey_exact_cross_product_oracle() {
    use std::fmt::Write;
    let mut source = String::new();
    let mut expected = String::new();
    let magnitudes = [1_i128, 999_999_999, 1_000_000_000, 100_000_000_000_000_001];
    for pair in magnitudes.windows(2) {
        let (low, high) = (pair[0], pair[1]);
        for (a, b, c, d) in [
            (high, high, low, high),
            (high, high, high, low),
            (high, low, low, high),
            (low, high, high, low),
            (high, low, high, low),
            (high, high, low, low),
            (high + 1, high, low + 1, low),
        ] {
            for (sign_a, sign_b, sign_c, sign_d) in [
                (1, 1, 1, 1),
                (-1, 1, 1, -1),
                (1, -1, -1, -1),
                (-1, -1, 1, 1),
            ] {
                let (a, b, c, d) = (sign_a * a, sign_b * b, sign_c * c, sign_d * d);
                writeln!(source, "print(bigint_ratio_cmp(bigint(\"{a}\"),bigint(\"{b}\"),bigint(\"{c}\"),bigint(\"{d}\")));").unwrap();
                writeln!(
                    expected,
                    "{}",
                    ((a * d - c * b) * (b * d).signum()).signum()
                )
                .unwrap();
            }
        }
    }
    assert_eq!(run(&source, 24), expected);
}

#[test]
fn wide_ratios_with_equal_denominators_need_no_bigint_scratch() {
    let prefix = "982071643".repeat(999);
    let smaller = format!("{prefix}982071641");
    let larger = format!("{prefix}982071642");
    let denominator = format!("7{prefix}11000000");
    let source = format!("print(\"pending\"); print(bigint_ratio_cmp(bigint(\"{larger}\"),bigint(\"-{denominator}\"),bigint(\"-{smaller}\"),bigint(\"{denominator}\")));");
    let options = ExecutionOptions {
        max_bigint_bytes: 4
            * (larger.len().div_ceil(9)
                + smaller.len().div_ceil(9)
                + 2 * denominator.len().div_ceil(9)),
        limits: ExecutionLimits {
            max_steps: 39_000,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    let mut output = Vec::new();
    scarp::run_with_options(&source, &mut output, options).unwrap();
    assert_eq!(String::from_utf8(output).unwrap(), "pending\n-1\n");

    let mut output = Vec::new();
    let too_low = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 37_000,
            ..options.limits
        },
        ..options
    };
    let Err(RunError::Diagnostic(error)) = scarp::run_with_options(&source, &mut output, too_low)
    else {
        panic!("must prepay the full comparisons")
    };
    assert_eq!(error.kind, Kind::ExecutionLimit);
    assert!(output.is_empty());
    assert_eq!(
        scarp::check_with_options(&source, too_low).unwrap_err(),
        error
    );
}
