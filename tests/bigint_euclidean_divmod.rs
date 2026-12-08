use std::fmt::Write;

use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

fn call(a: &str, b: &str) -> String {
    format!("bigint_divmod_euclidean(bigint(\"{a}\"),bigint(\"{b}\"))")
}

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut out = Vec::new();
    scarp::run_with_options(source, &mut out, options).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn canonical_remainders_match_an_independent_signed_word_oracle() {
    let vals = [
        i128::MIN,
        -(1_i128 << 96),
        -1000000001,
        -1000000000,
        -29,
        -4,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        4,
        29,
        1000000000,
        1000000001,
        1_i128 << 110,
        i128::MAX,
    ];
    for b in [
        -170141183460469231731687303715884105727_i128,
        -1000000001,
        -31,
        -2,
        -1,
        1,
        2,
        31,
        1000000001,
        1_i128 << 96,
    ] {
        let mut source = String::new();
        let mut expected = String::new();
        for a in vals {
            if a == i128::MIN && b == -1 {
                // This exact positive quotient is outside the signed
                // oracle but tested separately below.
                continue;
            }
            let r = a.rem_euclid(b);
            let q = a.div_euclid(b);
            writeln!(source, "print({});", call(&a.to_string(), &b.to_string())).unwrap();
            writeln!(expected, "({q}, {r})").unwrap();
        }
        assert_eq!(run(&source, ExecutionOptions::default()), expected);
    }
    assert_eq!(
        run(
            &format!("print({});", call(&i128::MIN.to_string(), "-1")),
            ExecutionOptions::default()
        ),
        "(170141183460469231731687303715884105728, 0)\n"
    );
}

#[test]
fn sparse_divisor_carry_and_dense_wide_borrow_are_exact() {
    let source = r#"
        print(bigint_divmod_euclidean(bigint("-999999999999999999999999999"),bigint("1000000000000000000")));
        print(bigint_divmod_euclidean(bigint("-999999999999999999999999999"),bigint("-1000000000000000000")));
        print(bigint_divmod_euclidean(bigint("-20000000000000000000000000000000000000000000075"),
                                     bigint("10000000000000000000000000000000000000000000037")));
        print(bigint_divmod_euclidean(bigint("-1"),bigint("99999999999999999999999999999999999999999999999")));
    "#;
    assert_eq!(
        run(
            source,
            ExecutionOptions {
                max_bigint_digits: 47,
                ..Default::default()
            }
        ),
        concat!(
            "(-1000000000, 1)\n",
            "(1000000000, 1)\n",
            "(-3, 10000000000000000000000000000000000000000000036)\n",
            "(-1, 99999999999999999999999999999999999999999999998)\n",
        )
    );
}

#[test]
fn quotient_and_remainder_adjustment_never_mutate_shared_input_limbs() {
    let source = r#"
        bind a=bigint("-10000000000000000000000000000000000000000000037");
        bind b=bigint("-10000000000000000000000000000000000000000000039");
        bind saved=(a,b);
        bind pair=bigint_divmod_euclidean(a,b);
        print(pair[0],pair[1],saved[0]==a,saved[1]==b);
        print(bigint_divmod(a,b));
    "#;
    assert_eq!(
        run(source, ExecutionOptions::default()),
        "1 2 true true\n(0, -10000000000000000000000000000000000000000000037)\n"
    );
}

#[test]
fn invalid_zero_divisor_and_tuple_limits_preserve_atomicity() {
    for (divisor, limit, kind) in [
        ("0", usize::MAX, Kind::DivisionByZero),
        ("3", 0, Kind::TupleAllocation),
    ] {
        let source = format!("print(\"queued\"); print({});", call("-10", divisor));
        let mut out = Vec::new();
        let options = ExecutionOptions {
            max_tuple_bytes: limit,
            ..Default::default()
        };
        let RunError::Diagnostic(diag) =
            scarp::run_with_options(&source, &mut out, options).unwrap_err()
        else {
            panic!("expected diagnostic");
        };
        assert_eq!(diag.kind, kind, "{diag:?}");
        assert_eq!(
            scarp::check_with_options(&source, options).unwrap_err(),
            diag
        );
        assert!(out.is_empty());
        if divisor == "0" {
            assert_eq!(&source[diag.span.start..diag.span.end], r#"bigint("0")"#);
        }
    }
    assert!(scarp::compile("print(bigint_divmod_euclidean(bigint(\"3\"),2));").is_err());
}
