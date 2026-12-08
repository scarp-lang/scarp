use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    ExecutionLimits, ExecutionOptions, RunError,
};

fn run(source: &str, options: ExecutionOptions) -> String {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap();
    assert!(err.is_empty());
    String::from_utf8(out).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: Kind) -> Diagnostic {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap_err()
    else {
        panic!("expected a diagnostic");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert!(out.is_empty() && err.is_empty(), "failure must be atomic");
    error
}

#[test]
fn exact_small_families_match_enumeration() {
    for m in 1_i32..=17 {
        let mut source = String::new();
        let mut expected = String::new();
        for a in -12_i32..=12 {
            for b in -11_i32..=11 {
                // Recover both the first solution and period by enumerating
                // all candidates in two complete periods of the input modulus.
                let mut hits = (0..2 * m).filter(|&x| (a * x - b).rem_euclid(m) == 0);
                if let Some(first) = hits.next() {
                    let period = hits.next().unwrap() - first;
                    source.push_str(&format!(
                        "print(bigint_solve_linear_congruence(bigint(\"{a}\"),bigint(\"{b}\"),bigint(\"{m}\")));\n"
                    ));
                    expected.push_str(&format!("({first}, {period})\n"));
                }
            }
        }
        assert_eq!(run(&source, ExecutionOptions::default()), expected);
    }
}

#[test]
fn signed_word_residue_reduces_arbitrary_width_arguments() {
    let source = r#"
        pure funcra solve(a:bigint, b:bigint, m:bigint)->tuple<bigint,bigint> {
            return bigint_solve_linear_congruence(a,b,m);
        }
        bind pair=solve(
            bigint("10000000000000000000000000000000000000000000000000000000000000000000123"),
            bigint("-1000000000000000000000000000000000000000000000000000000000000000000000055"),
            bigint("18446744073709551557"));
        print(pair[0],pair[1]);
    "#;
    let options = ExecutionOptions {
        // Inputs have 8, 9 and 3 limbs; period aliases m, result is 3 limbs.
        max_bigint_bytes: 92,
        ..Default::default()
    };
    assert_eq!(
        run(source, options),
        "2198708625376082501 18446744073709551557\n"
    );
    reject(
        source,
        ExecutionOptions {
            max_bigint_bytes: 91,
            ..options
        },
        Kind::BigIntLimit,
    );
}

#[test]
fn wide_non_coprime_and_tight_digit_cap() {
    let source = r#"
        print(bigint_solve_linear_congruence(
            bigint("3"),
            bigint("1000000000000000000000000000000000000000000000000000000000002"),
            bigint("1000000000000000000000000000000000000000000000000000000000007")));
        print(bigint_solve_linear_congruence(bigint("-30"),bigint("-228"),
              bigint("600000000000000000000000000000000000018")));
        print(bigint_solve_linear_congruence(bigint("0"),bigint("-600000000000000000000000000000000000018"),
              bigint("600000000000000000000000000000000000018")));
    "#;
    let options = ExecutionOptions {
        max_bigint_digits: 61,
        ..Default::default()
    };
    assert_eq!(run(source, options), concat!(
        "(333333333333333333333333333333333333333333333333333333333334, 1000000000000000000000000000000000000000000000000000000000007)\n",
        "(80000000000000000000000000000000000010, 100000000000000000000000000000000000003)\n",
        "(0, 1)\n",
    ));
}

#[test]
fn invalid_moduli_point_at_third_operand_and_nonsolutions_point_at_call() {
    let source = r#"print("queued"); print(bigint_solve_linear_congruence(bigint("2"),bigint("5"),bigint("-7")));"#;
    let diagnostic = reject(source, ExecutionOptions::default(), Kind::NumericDomain);
    assert_eq!(
        &source[diagnostic.span.start..diagnostic.span.end],
        r#"bigint("-7")"#
    );

    for args in [
        r#"bigint("2"),bigint("5"),bigint("10")"#,
        r#"bigint("0"),bigint("1"),bigint("99999999999999999999999")"#,
        r#"bigint("8"),bigint("5"),bigint("88888888888888888888888")"#,
        r#"bigint("14"),bigint("21"),bigint("18446744073709551614")"#,
    ] {
        let expr = format!("bigint_solve_linear_congruence({args})");
        let source = format!("print(\"queued\"); print({expr});");
        let diagnostic = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert!(diagnostic.message.contains("no integer solution"));
        assert_eq!(&source[diagnostic.span.start..diagnostic.span.end], expr);
    }
}

#[test]
fn typing_shadowing_and_budgets_are_independent() {
    for expr in [
        r#"bigint_solve_linear_congruence(bigint("1"),bigint("2"))"#,
        r#"bigint_solve_linear_congruence(1,bigint("2"),bigint("3"))"#,
        r#"bigint_solve_linear_congruence(a:bigint("1"),b:bigint("2"),m:bigint("3"))"#,
    ] {
        assert!(scarp::compile(&format!("print({expr});")).is_err());
    }
    assert_eq!(
        run(
            r#"
        pure funcra bigint_solve_linear_congruence(n:integer)->integer { return n+1; }
        print(bigint_solve_linear_congruence(4));
    "#,
            ExecutionOptions::default()
        ),
        "5\n"
    );
    let source = r#"print("queued"); print(bigint_solve_linear_congruence(bigint("73"),bigint("92"),bigint("479")));"#;
    reject(
        source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 35,
                ..Default::default()
            },
            ..Default::default()
        },
        Kind::ExecutionLimit,
    );
    reject(
        source,
        ExecutionOptions {
            max_tuple_bytes: 0,
            ..Default::default()
        },
        Kind::TupleAllocation,
    );
}
