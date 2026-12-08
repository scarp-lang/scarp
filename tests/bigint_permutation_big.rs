use std::fmt::Write;

use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    ExecutionLimits, ExecutionOptions, RunError,
};

fn run(src: &str, opts: ExecutionOptions) -> String {
    let mut out = Vec::new();
    scarp::run_with_options(src, &mut out, opts).unwrap();
    String::from_utf8(out).unwrap()
}

fn fail(src: &str, opts: ExecutionOptions, kind: Kind) -> Diagnostic {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(diag) =
        scarp::run_with_io_and_options(src, &mut out, &mut err, opts).unwrap_err()
    else {
        panic!("expected a Scarp diagnostic");
    };
    assert_eq!(diag.kind, kind, "{diag:?}");
    assert_eq!(scarp::check_with_options(src, opts).unwrap_err(), diag);
    assert!(out.is_empty() && err.is_empty());
    diag
}

fn selection(n: &str, k: i64) -> String {
    format!("bigint_permutation_big(bigint(\"{n}\"),{k})")
}

#[test]
fn legacy_range_matches_an_independent_integer_oracle() {
    let (mut source, mut expected) = (String::new(), String::new());
    for (n, k) in (0..=24).flat_map(|n| (0..=n).map(move |k| (n, k))) {
        let reference = ((n - k + 1)..=n).map(|word| word as u128).product::<u128>();
        writeln!(source, "print({});", selection(&n.to_string(), k)).unwrap();
        writeln!(expected, "{reference}").unwrap();
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn wide_values_do_not_narrow_to_signed_or_unsigned_words() {
    let src = r#"
        pure funcra arrange(n:bigint,k:integer)->bigint { return bigint_permutation_big(n,k); }
        print(arrange(bigint("9223372036854775808"),3));
        print(arrange(bigint("18446744073709551615"),2));
        print(arrange(bigint("1000000000000000000000000000000000001"),4));
    "#;
    // Python math.perm independently supplies all exact fixtures.
    assert_eq!(run(src, ExecutionOptions::default()), concat!(
        "784637716923335095224261902710254454433710219057887707136\n",
        "340282366920938463408034375210639556610\n",
        "999999999999999999999999999999999997999999999999999999999999999999999999000000000000000000000000000000000002000000000000000000000000000000000000\n",
    ));
}

#[test]
fn carry_across_limbs_and_exact_result_digit_budget() {
    let src = format!(
        "print(\"queued\"); print({});",
        selection("1000000000000000000000000000", 3)
    );
    let opts = ExecutionOptions {
        max_bigint_digits: 81,
        ..Default::default()
    };
    assert_eq!(run(&src, opts),
        "queued\n999999999999999999999999997000000000000000000000000002000000000000000000000000000\n");
    fail(
        &src,
        ExecutionOptions {
            max_bigint_digits: 80,
            ..opts
        },
        Kind::BigIntLimit,
    );

    let all_nines = "9".repeat(36);
    let src = format!("print({});", selection(&all_nines, 3));
    assert_eq!(run(&src, ExecutionOptions { max_bigint_digits: 108, ..opts }),
        "999999999999999999999999999999999994000000000000000000000000000000000010999999999999999999999999999999999994\n");
}

#[test]
fn identity_shares_the_only_materialized_magnitude() {
    let n = "7".repeat(180);
    let source = format!("print({});", selection(&n, 1));
    let opts = ExecutionOptions {
        max_bigint_bytes: 80,
        ..Default::default()
    };
    assert_eq!(run(&source, opts), format!("{n}\n"));
    fail(
        &source,
        ExecutionOptions {
            max_bigint_bytes: 79,
            ..opts
        },
        Kind::BigIntLimit,
    );
    assert_eq!(
        run(
            &format!("print({},{});", selection("0", 0), selection(&n, 0)),
            ExecutionOptions::default()
        ),
        "1 1\n"
    );
}

#[test]
fn huge_output_rejected_without_enumerating_a_single_factor() {
    let src = format!(
        "print(\"queued\"); print({});",
        selection("18446744073709551616", i64::MAX)
    );
    fail(
        &src,
        ExecutionOptions {
            max_bigint_digits: 40,
            limits: ExecutionLimits {
                max_steps: 100,
                ..Default::default()
            },
            ..Default::default()
        },
        Kind::BigIntLimit,
    );
}

#[test]
fn invalid_values_have_precise_diagnostics_and_no_partial_output() {
    for (n, k, span) in [
        ("-1", 0, r#"bigint("-1")"#),
        ("1000000000000000000045", -1, "-1"),
        ("2", 3, "3"),
        ("0", 1, "1"),
    ] {
        let src = format!("print(\"queued\"); print({});", selection(n, k));
        let diag = fail(&src, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(&src[diag.span.start..diag.span.end], span);
    }
    assert!(scarp::compile("print(bigint_permutation_big(3,2));").is_err());
    assert!(scarp::compile("print(bigint_permutation_big(bigint(\"3\"),bigint(\"2\")));").is_err());
}
