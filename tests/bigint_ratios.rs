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
