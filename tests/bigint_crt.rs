use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};

fn run(src: &str, digits: usize) -> String {
    let mut output = Vec::new();
    scarp::run_with_options(
        src,
        &mut output,
        ExecutionOptions {
            max_bigint_digits: digits,
            ..ExecutionOptions::default()
        },
    )
    .unwrap();
    String::from_utf8(output).unwrap()
}

fn reject(expr: &str, options: ExecutionOptions, kind: Kind) {
    let src = format!("print(\"pending\"); print({expr});");
    let mut output = Vec::new();
    let RunError::Diagnostic(error) =
        scarp::run_with_options(&src, &mut output, options).unwrap_err()
    else {
        panic!("expected a diagnostic");
    };
    assert_eq!(error.kind, kind);
    assert_eq!(scarp::check_with_options(&src, options).unwrap_err(), error);
    assert!(output.is_empty());
}

#[test]
fn canonical_congruences_include_shared_factors_negative_residues_and_units() {
    let source = r#"
        pure funcra combine(a:bigint,m:bigint,b:bigint,n:bigint)->tuple<bigint,bigint> {
            return bigint_crt(a,m,b,n);
        }
        print(combine(bigint("2"),bigint("3"),bigint("3"),bigint("5")));
        print(combine(bigint("-2"),bigint("6"),bigint("4"),bigint("8")));
        print(combine(bigint("4"),bigint("8"),bigint("-2"),bigint("6")));
        print(combine(bigint("-11"),bigint("12"),bigint("5"),bigint("4")));
        print(combine(bigint("2"),bigint("3"),bigint("999"),bigint("1")));
        print(combine(bigint("-9"),bigint("1"),bigint("999"),bigint("1")));
    "#;
    assert_eq!(
        run(source, 3),
        "(8, 15)\n(4, 24)\n(4, 24)\n(1, 12)\n(2, 3)\n(0, 1)\n"
    );
}

#[test]
fn small_congruences_match_independent_enumeration() {
    let mut source = String::new();
    let mut expected = String::new();
    for (m, n) in (1..=8).flat_map(|m| (1..=8).map(move |n| (m, n))) {
        let period = (1..=m * n).find(|k| k % m == 0 && k % n == 0).unwrap();
        for a in -2_i32..=2 {
            for b in -2_i32..=2 {
                if let Some(x) =
                    (0..period).find(|x| *x % m == a.rem_euclid(m) && *x % n == b.rem_euclid(n))
                {
                    source.push_str(&format!(
                        "print(bigint_crt(bigint(\"{a}\"),bigint(\"{m}\"),bigint(\"{b}\"),bigint(\"{n}\")));\n"
                    ));
                    expected.push_str(&format!("({x}, {period})\n"));
                }
            }
        }
    }
    assert_eq!(run(&source, 2), expected);
}

#[test]
fn intermediate_products_need_no_more_digits_than_the_canonical_period() {
    let factor = "9".repeat(34);
    // Consecutive coprime moduli, both residues -1, hence x = period - 1.
    let source = format!(
        r#"bind m=bigint("{factor}"); bind n=m+bigint("1");
        bind pair=bigint_crt(bigint("-1"),m,bigint("-1"),n);
        print(pair[1]==m*n,pair[0]==pair[1]-bigint("1"));"#
    );
    assert_eq!(run(&source, 68), "true true\n");
}

#[test]
fn rejects_invalid_inputs_and_resource_exhaustion_atomically() {
    for expr in [
        r#"bigint_crt(bigint("0"),bigint("6"),bigint("1"),bigint("8"))"#,
        r#"bigint_crt(bigint("0"),bigint("0"),bigint("1"),bigint("8"))"#,
        r#"bigint_crt(bigint("0"),bigint("6"),bigint("1"),bigint("-8"))"#,
    ] {
        reject(expr, ExecutionOptions::default(), Kind::NumericDomain);
    }
    let expr = r#"bigint_crt(bigint("0"),bigint("97"),bigint("1"),bigint("53"))"#;
    reject(
        expr,
        ExecutionOptions {
            max_bigint_digits: 2,
            ..ExecutionOptions::default()
        },
        Kind::BigIntLimit,
    );
    reject(
        expr,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 40,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
        Kind::ExecutionLimit,
    );
    reject(
        expr,
        ExecutionOptions {
            max_tuple_bytes: 0,
            ..ExecutionOptions::default()
        },
        Kind::TupleAllocation,
    );
    for expr in [
        r#"bigint_crt(bigint("1"),bigint("2"))"#,
        r#"bigint_crt(1,bigint("2"),bigint("3"),bigint("5"))"#,
        r#"bigint_crt(a:bigint("1"),m:bigint("2"),b:bigint("3"),n:bigint("5"))"#,
    ] {
        assert!(scarp::compile(&format!("print({expr});")).is_err());
    }
}

#[test]
fn redundant_wide_congruences_do_not_build_intermediate_magnitudes() {
    let magnitude = format!("2{}", "0".repeat(8999));
    let period = format!("8{}", "0".repeat(8999));
    let source = format!(
        "print(\"pending\"); bind a=bigint(\"{magnitude}\"); bind m=bigint(\"{period}\"); print(bigint_crt(a,m,a,m));"
    );
    let options = ExecutionOptions {
        max_bigint_bytes: 8_000,
        limits: ExecutionLimits {
            max_steps: 42_000,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut output = Vec::new();
    scarp::run_with_options(&source, &mut output, options).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        format!("pending\n({magnitude}, {period})\n")
    );
    let mut output = Vec::new();
    let too_low = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 21_500,
            ..options.limits
        },
        ..options
    };
    let Err(RunError::Diagnostic(error)) = scarp::run_with_options(&source, &mut output, too_low)
    else {
        panic!("expected prepaid comparison error");
    };
    assert_eq!(error.kind, Kind::ExecutionLimit);
    assert!(output.is_empty());
    assert_eq!(
        scarp::check_with_options(&source, too_low).unwrap_err(),
        error
    );
}

#[test]
fn redundant_periods_keep_order_signs_inconsistency_and_unit_semantics() {
    for (m, n) in [
        (97_i128, 97_i128),
        (97 * 5, 97),
        (97, 97 * 5),
        (97, 1),
        (1, 97),
    ] {
        for value in [-600_i128, -1, 0, 88, 600] {
            let period = m.max(n);
            let a = value - 12 * m;
            let b = value + 21 * n;
            let source = format!("print(bigint_crt(bigint(\"{a}\"),bigint(\"{m}\"),bigint(\"{b}\"),bigint(\"{n}\")));");
            assert_eq!(
                run(&source, 6),
                format!("({}, {period})\n", value.rem_euclid(period))
            );
            if m.min(n) > 1 {
                let inconsistent = format!(
                    "bigint_crt(bigint(\"{a}\"),bigint(\"{m}\"),bigint(\"{}\"),bigint(\"{n}\"))",
                    b + 1
                );
                reject(
                    &inconsistent,
                    ExecutionOptions::default(),
                    Kind::NumericDomain,
                );
            }
        }
    }
}

#[test]
fn adjacent_u64_maximum_moduli_need_only_the_canonical_output_allocation() {
    let expression = r#"bigint_crt(bigint("-1"), bigint("18446744073709551615"), bigint("-1"), bigint("18446744073709551614"))"#;
    let source = format!("print({expression});");
    let options = ExecutionOptions {
        max_bigint_digits: 39,
        max_bigint_bytes: 72,
        ..ExecutionOptions::default()
    };
    let mut output = Vec::new();
    scarp::run_with_options(&source, &mut output, options).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "(340282366920938463408034375210639556609, 340282366920938463408034375210639556610)\n"
    );
    reject(
        expression,
        ExecutionOptions {
            max_bigint_bytes: 71,
            ..options
        },
        Kind::BigIntLimit,
    );
    reject(
        expression,
        ExecutionOptions {
            max_bigint_digits: 38,
            ..options
        },
        Kind::BigIntLimit,
    );
}
