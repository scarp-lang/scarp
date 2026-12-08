use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write;

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut bytes = Vec::new();
    scarp::run_with_options(source, &mut bytes, options).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn call(a: &str, n: &str) -> String {
    format!(r#"bigint_kronecker(bigint("{a}"), bigint("{n}"))"#)
}

// Independent small reference: denominator prime factors from trial division,
// odd-prime symbols from enumerating squares, and (a/2) by the integer formula.
fn factor_reference(a: i64, n: i64) -> i64 {
    if n == 0 {
        return i64::from(a.abs() == 1);
    }
    let mut left = n.abs();
    let mut sign = if a < 0 && n < 0 { -1 } else { 1 };
    let mut p = 2;
    while left > 1 {
        if left % p != 0 {
            p += 1;
            continue;
        }
        let residue = a.rem_euclid(p);
        let local = if residue == 0 {
            0
        } else if p == 2 {
            // For odd a, (a/2) = (-1)^((a*a-1)/8).
            1 - 2 * (((a * a - 1) / 8) % 2)
        } else if (1..p).any(|x| x * x % p == residue) {
            1
        } else {
            -1
        };
        while left % p == 0 {
            sign *= local;
            left /= p;
        }
    }
    sign
}

#[test]
fn actual_language_matches_independent_small_factorization() {
    for start in (-96_i64..=96).step_by(13) {
        let mut source = String::new();
        let mut expected = String::new();
        for n in start..=(start + 12).min(96) {
            for a in -18_i64..=18 {
                writeln!(source, "print({});", call(&a.to_string(), &n.to_string())).unwrap();
                writeln!(expected, "{}", factor_reference(a, n)).unwrap();
            }
        }
        assert_eq!(
            run(&source, ExecutionOptions::default()),
            expected,
            "at n={start}"
        );
    }
}

#[test]
fn large_signed_denominators_cross_three_limb_dyadic_windows() {
    let mut source = String::from(
        "pure funcra symbol(a:bigint,n:bigint)->integer { return bigint_kronecker(a,n); }",
    );
    let mut expected = String::new();
    // The odd-part symbols here are (a / 315), independently factored.
    // Keeping the numeric result constant-size should preserve saved inputs.
    for (id, power) in [1, 8, 9, 10, 18, 25, 26, 27, 28, 53, 54, 55, 400, 901]
        .into_iter()
        .enumerate()
    {
        writeln!(
            source,
            r#"bind d{id} = bigint_pow(bigint("2"), {power}) * bigint("315");"#
        )
        .unwrap();
        for a in [-15_i64, -13, -7, -5, -1, 0, 2, 3, 7, 11, 17, 23] {
            let base = factor_reference(a, 315);
            let two = factor_reference(a, 2);
            let expected_positive = base * two.pow(power as u32);
            let expected_negative = if a < 0 {
                -expected_positive
            } else {
                expected_positive
            };
            writeln!(
                source,
                r#"print(symbol(bigint("{a}"),d{id}), symbol(bigint("{a}"),-d{id}));"#
            )
            .unwrap();
            writeln!(expected, "{expected_positive} {expected_negative}").unwrap();
        }
        writeln!(
            source,
            r#"print(d{id} == bigint_pow(bigint("2"), {power}) * bigint("315"));"#
        )
        .unwrap();
        writeln!(expected, "true").unwrap();
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn zero_and_unit_denominators_preserve_integer_signature_and_signed_conventions() {
    let source = r#"
        bind huge = bigint("100000000000000000000000000000000000000000000000003");
        bind no_symbol: integer = bigint_kronecker(-huge,bigint("0"));
        print(no_symbol, bigint_kronecker(bigint("-1"),bigint("0")),
              bigint_kronecker(bigint("1"),bigint("0")), bigint_kronecker(bigint("0"),bigint("0")));
        print(bigint_kronecker(-huge,bigint("-1")),
              bigint_kronecker(huge,bigint("-1")), bigint_kronecker(bigint("0"),bigint("-1")));
        print(bigint_kronecker(-huge,bigint("1")), bigint_kronecker(huge,bigint("1")));
        print(bigint_kronecker(huge,huge), huge == bigint("100000000000000000000000000000000000000000000000003"));
    "#;
    assert_eq!(
        run(source, ExecutionOptions::default()),
        "0 1 1 0\n-1 1 1\n1 1\n0 true\n"
    );
}

#[test]
fn negative_and_positive_wide_odd_denominators_agree_with_existing_jacobi() {
    let source = r#"
        bind n = bigint("170141183460469231731687303715884105727");
        bind a = bigint("999999999999999999999999999999999999999999999999997");
        print(bigint_kronecker(a,n) == bigint_jacobi(a,n));
        print(bigint_kronecker(-a,-n) == -bigint_jacobi(-a,n));
        print(bigint_kronecker(a,-n) == bigint_jacobi(a,n));
        print(bigint_kronecker(n,n) == 0);
    "#;
    assert_eq!(
        run(source, ExecutionOptions::default()),
        "true\ntrue\ntrue\ntrue\n"
    );
}

fn reject(source: &str, options: ExecutionOptions, kind: Kind) -> scarp::diagnostics::Diagnostic {
    let mut bytes = Vec::new();
    let RunError::Diagnostic(error) =
        scarp::run_with_options(source, &mut bytes, options).unwrap_err()
    else {
        panic!("expected a language diagnostic");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert!(bytes.is_empty());
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    error
}

#[test]
fn quota_preflight_is_atomic_and_attributes_denominator_work() {
    let denominator = "bigint(\"1267650600228229401496703205376\")"; // 2^100
    let source =
        format!("print(\"pending\"); print(bigint_kronecker(bigint(\"3\"), {denominator}));");
    let limits = |max_steps, max_bigint_bytes| ExecutionOptions {
        limits: ExecutionLimits {
            max_steps,
            ..ExecutionLimits::default()
        },
        max_bigint_bytes,
        ..ExecutionOptions::default()
    };
    assert_eq!(run(&source, limits(500, 1_000)), "pending\n1\n");
    let failure = reject(&source, limits(500, 35), Kind::BigIntLimit);
    assert_eq!(&source[failure.span.start..failure.span.end], denominator);
    assert_eq!(run(&source, limits(500, 36)), "pending\n1\n");
    let digit_cut = ExecutionOptions {
        max_bigint_digits: 30,
        ..ExecutionOptions::default()
    };
    let digit_failure = reject(&source, digit_cut, Kind::BigIntLimit);
    assert_eq!(
        &source[digit_failure.span.start..digit_failure.span.end],
        "\"1267650600228229401496703205376\""
    );

    // Both inputs share the same immutable value. When both are even the
    // symbol is already zero; an unnecessary denominator copy would fail.
    let both_even = format!("bind n={denominator}; print(bigint_kronecker(n,n));");
    assert_eq!(run(&both_even, limits(500, 16)), "0\n");
    let work_failure = reject(&source, limits(55, 1_000), Kind::ExecutionLimit);
    assert_eq!(
        &source[work_failure.span.start..work_failure.span.end],
        denominator
    );
}

#[test]
fn arity_and_non_bigint_arguments_fail_before_execution() {
    for args in [
        "bigint(\"1\")",
        "bigint(\"1\"),2",
        "2,bigint(\"1\")",
        "bigint(\"1\"),bigint(\"1\"),bigint(\"1\")",
    ] {
        let source = format!("print(bigint_kronecker({args}));");
        let error = scarp::compile(&source).unwrap_err();
        assert!(
            matches!(error.kind, Kind::CallArguments | Kind::TypeMismatch),
            "{args}: {error:?}"
        );
    }
}
