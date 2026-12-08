use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind},
    ExecutionLimits, ExecutionOptions, RunError,
};

fn execute(source: &str, options: ExecutionOptions) -> String {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap();
    assert!(err.is_empty());
    String::from_utf8(out).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: DiagnosticKind) -> Diagnostic {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap_err()
    else {
        panic!("expected an atomic diagnostic");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert!(out.is_empty() && err.is_empty());
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    error
}

#[test]
fn wide_binomial_uses_ordinary_integer_types_and_is_pure() {
    let source = r#"
        pure funcra choose(n: bigint, k: integer) -> bigint {
            return bigint_binomial_big(n,k);
        }
        print(choose(bigint("18446744073709551617"),5));
    "#;
    assert_eq!(
        execute(source, ExecutionOptions::default()),
        "17799891966007584015133843833191426145968625883251221954179767028705499416508921664820276625408\n"
    );
}

#[test]
fn cancellation_and_rising_factor_carries_cross_decimal_limbs() {
    // A factor begins below the power of 10 and grows to the top
    // across three full base-10^9 decimal limbs.
    let source = r#"print(bigint_binomial_big(bigint("1000000000000000000000000000"),3));"#;
    assert_eq!(
        execute(source, ExecutionOptions::default()),
        "166666666666666666666666666166666666666666666666666667000000000000000000000000000\n"
    );
}

#[test]
fn wide_binomial_complements_remain_word_bounded_near_i64_max() {
    let source = r#"
        print(bigint_binomial_big(bigint("9223372036854775808"),9223372036854775807));
        print(bigint_binomial_big(bigint("9223372036854775809"),9223372036854775807));
        print(bigint_binomial_big(bigint("9223372036854775810"),9223372036854775807));
        print(bigint_binomial_big(bigint("18446744073709551616"),0));
    "#;
    let n = (i64::MAX as u128) + 2;
    let third = "130772952820555849289114242181943691604795355034256670720";
    assert_eq!(
        execute(source, ExecutionOptions::default()),
        format!("9223372036854775808\n{}\n{third}\n1\n", n * (n - 1) / 2)
    );
}

#[test]
fn scalar_delegation_checks_every_entry_against_additive_pascal() {
    let mut row = vec![1_u128];
    let mut source = String::new();
    let mut expected = String::new();
    for n in 0..=35 {
        for (k, exact) in row.iter().enumerate() {
            source.push_str(&format!(
                "print(bigint_binomial_big(bigint(\"{n}\"),{k}));\n"
            ));
            expected.push_str(&format!("{exact}\n"));
        }
        let mut next = vec![1];
        next.extend(row.windows(2).map(|pair| pair[0] + pair[1]));
        next.push(1);
        row = next;
    }
    assert_eq!(execute(&source, ExecutionOptions::default()), expected);
}

#[test]
fn exact_digit_and_allocation_limits_remain_atomic() {
    let source =
        r#"print("pending"); print(bigint_binomial_big(bigint("100000000000000000000"),2));"#;
    let options = ExecutionOptions {
        max_bigint_digits: 40,
        ..ExecutionOptions::default()
    };
    assert_eq!(
        execute(source, options),
        "pending\n4999999999999999999950000000000000000000\n"
    );
    for too_small in [
        ExecutionOptions {
            max_bigint_digits: 39,
            ..options
        },
        ExecutionOptions {
            max_bigint_bytes: 12,
            ..options
        },
    ] {
        reject(source, too_small, DiagnosticKind::BigIntLimit);
    }
}

#[test]
fn huge_selections_fail_in_preflight_without_stepping_the_range() {
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 128,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    for source in [
        r#"print("pending"); print(bigint_binomial_big(bigint("18446744073709551616"),9223372036854775807));"#,
        r#"print("pending"); print(bigint_binomial_big(bigint("1000000000000000000000000000000000000000000000"),1000000));"#,
    ] {
        reject(source, options, DiagnosticKind::BigIntLimit);
    }
}

#[test]
fn invalid_domains_are_attributed_to_the_exact_argument() {
    for (source, argument) in [
        (
            r#"print("pending"); print(bigint_binomial_big(bigint("-1"),0));"#,
            r#"bigint("-1")"#,
        ),
        (
            r#"print("pending"); print(bigint_binomial_big(bigint("0"),-1));"#,
            "-1",
        ),
        (
            r#"print("pending"); print(bigint_binomial_big(bigint("100"),101));"#,
            "101",
        ),
    ] {
        let error = reject(
            source,
            ExecutionOptions::default(),
            DiagnosticKind::NumericDomain,
        );
        assert_eq!(&source[error.span.start..error.span.end], argument);
    }
}
