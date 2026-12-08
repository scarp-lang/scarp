use std::fmt::Write;

use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    ExecutionLimits, ExecutionOptions, RunError,
};

fn call(
    residue: impl std::fmt::Display,
    modulus: impl std::fmt::Display,
    a: impl std::fmt::Display,
    b: impl std::fmt::Display,
) -> String {
    format!(
        r#"bigint_reconstruct_ratio(bigint("{residue}"),bigint("{modulus}"),bigint("{a}"),bigint("{b}"))"#
    )
}

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut out = Vec::new();
    scarp::run_with_options(source, &mut out, options).unwrap();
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
    assert!(out.is_empty() && err.is_empty());
    error
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[test]
fn small_prime_and_composite_domains_match_enumerated_reduced_pairs() {
    let mut accepted = 0;
    let mut rejected = 0;
    for m in 3..=34 {
        let mut source = String::new();
        let mut expected = String::new();
        for a in 1..=4_i64 {
            for b in 1..=5_i64 {
                if 2 * a * b >= m {
                    continue;
                }
                for x in 0..m {
                    let oracle: Vec<_> = (1..=b)
                        .flat_map(|d| (-a..=a).map(move |n| (n, d)))
                        .filter(|&(n, d)| gcd(n.abs(), d) == 1 && (n - x * d) % m == 0)
                        .collect();
                    let expression = call(x - 2 * m, m, a, b);
                    match oracle.as_slice() {
                        [(n, d)] => {
                            writeln!(source, "print({expression});").unwrap();
                            writeln!(expected, "({n}, {d})").unwrap();
                            accepted += 1;
                        }
                        [] => {
                            // Exercise absent pairs across every modulus and bound
                            // shape without spawning a process for every residue.
                            if (x + a + b) % 4 == 0 {
                                let error = reject(
                                    &format!(r#"print("pending"); print({expression});"#),
                                    ExecutionOptions::default(),
                                    Kind::NumericDomain,
                                );
                                assert!(error.message.contains("no reduced rational"));
                                rejected += 1;
                            }
                        }
                        _ => panic!("uniqueness precondition did not hold"),
                    }
                }
            }
        }
        assert_eq!(
            run(&source, ExecutionOptions::default()),
            expected,
            "modulus {m}"
        );
    }
    assert!(accepted > 1_000 && rejected > 100);
}

#[test]
fn exact_digit_cap_and_signed_wide_residue_return_a_typed_tuple() {
    let source = r#"
        pure funcra recover(x:bigint,m:bigint,a:bigint,b:bigint)->tuple<bigint,bigint> {
            return bigint_reconstruct_ratio(x,m,a,b);
        }
        bind result=recover(
            bigint("-7727446276112843519914683184607077973645466330601604448966925398070875904383404745281022482752812772"),
            bigint("10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000039"),
            bigint("1000000000000000000000000000000000000000177"),
            bigint("100000000000000000000000000000000000000000701"));
        print(result[0],result[1]);
    "#;
    assert_eq!(
        run(source, ExecutionOptions { max_bigint_digits: 101, ..Default::default() }),
        "-1000000000000000000000000000000000000000177 100000000000000000000000000000000000000000701\n"
    );
}

#[test]
fn uniqueness_boundary_and_nonprimitive_rows_are_not_accepted() {
    let mut source = String::new();
    for expression in [call(9, 11, 1, 5), call(7, 9, 2, 2), call(-9, 9, 2, 2)] {
        writeln!(source, "print({expression});").unwrap();
    }
    assert_eq!(
        run(&source, ExecutionOptions::default()),
        "(1, 5)\n(-2, 1)\n(0, 1)\n"
    );
    for expression in [
        call(1, 10, 1, 5),
        call(1, 9, 1, 5),
        call(1, 1, 1, 1),
        call(1, "9".repeat(88), "7".repeat(88), "6".repeat(88)),
    ] {
        let error = reject(
            &format!("print({expression});"),
            ExecutionOptions {
                max_bigint_digits: 88,
                ..Default::default()
            },
            Kind::NumericDomain,
        );
        assert!(error.message.contains("2 * numerator_bound"));
    }
    for expression in [call(7, 21, 3, 3), call(5, 35, 1, 6), call(5, 25, 2, 6)] {
        let error = reject(
            &format!("print({expression});"),
            ExecutionOptions::default(),
            Kind::NumericDomain,
        );
        assert!(error.message.contains("no reduced rational"));
    }
}

#[test]
fn diagnostics_identify_nonpositive_arguments_and_respect_existing_budgets() {
    for (m, a, b, expected, role) in [
        (0, 1, 2, 0, "modulus"),
        (11, -1, 2, -1, "numerator bound"),
        (11, 1, -2, -2, "denominator bound"),
    ] {
        let source = format!("print({});", call(2, m, a, b));
        let error = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(
            &source[error.span.start..error.span.end],
            format!(r#"bigint("{expected}")"#)
        );
        assert!(error.message.contains(role));
    }
    let source = format!(r#"print("pending"); print({});"#, call(9, 11, 1, 5));
    reject(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 30,
                ..Default::default()
            },
            ..Default::default()
        },
        Kind::ExecutionLimit,
    );
    reject(
        &source,
        ExecutionOptions {
            max_tuple_bytes: 0,
            ..Default::default()
        },
        Kind::TupleAllocation,
    );
}

#[test]
fn positional_call_contract_and_user_shadowing_are_preserved() {
    for expression in [
        "bigint_reconstruct_ratio(bigint(1),bigint(11),bigint(2))",
        "bigint_reconstruct_ratio(bigint(1),11,bigint(2),bigint(2))",
        "bigint_reconstruct_ratio(x:bigint(1),m:bigint(11),a:bigint(2),b:bigint(2))",
    ] {
        assert!(
            scarp::compile(&format!("print({expression});")).is_err(),
            "{expression}"
        );
    }
    assert_eq!(run(
        "pure funcra bigint_reconstruct_ratio(n:integer)->integer { return n+1; } print(bigint_reconstruct_ratio(4));",
        ExecutionOptions::default()
    ), "5\n");
}
