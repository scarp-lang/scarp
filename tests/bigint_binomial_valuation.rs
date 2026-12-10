use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write;

fn call(n: &str, k: &str, p: i64) -> String {
    format!(r#"bigint_binomial_prime_valuation(bigint("{n}"), bigint("{k}"), {p})"#)
}

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut bytes = Vec::new();
    scarp::run_with_options(source, &mut bytes, options).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: Kind) -> scarp::diagnostics::Diagnostic {
    let mut bytes = Vec::new();
    let RunError::Diagnostic(err) =
        scarp::run_with_options(source, &mut bytes, options).unwrap_err()
    else {
        panic!("expected a language diagnostic");
    };
    assert_eq!(err.kind, kind, "{err:?}");
    assert!(bytes.is_empty());
    assert_eq!(scarp::check_with_options(source, options).unwrap_err(), err);
    err
}

// Small independent oracle expands the exact coefficient, then divides it.
fn exact_coefficient(n: u64, k: u64) -> u128 {
    (1..=k).fold(1_u128, |product, i| {
        product * u128::from(n - k + i) / u128::from(i)
    })
}

fn exponent(mut value: u128, prime: u128) -> u64 {
    let mut out = 0;
    while value % prime == 0 {
        value /= prime;
        out += 1;
    }
    out
}

#[test]
fn exact_small_expansion_agrees_for_every_selection_and_prime() {
    for start in (0_u64..=58).step_by(5) {
        let mut source = String::new();
        let mut expected = String::new();
        for n in start..=(start + 4).min(58) {
            for k in 0..=n {
                let coefficient = exact_coefficient(n, k);
                for p in [2, 3, 5, 7, 19, 61] {
                    writeln!(
                        source,
                        "print({});",
                        call(&n.to_string(), &k.to_string(), p)
                    )
                    .unwrap();
                    writeln!(expected, "{}", exponent(coefficient, p as u128)).unwrap();
                }
            }
        }
        assert_eq!(
            run(&source, ExecutionOptions::default()),
            expected,
            "from n={start}"
        );
    }
}

#[test]
fn chunk_boundaries_and_wide_primes_preserve_exact_borrow_counts() {
    // For a prime p and 0 <= s < d, the valuation of C(p^d, p^s)
    // equals d-s. Subtracting from p^d-1 needs no borrow at any place.
    let mut source = String::from(
        "pure funcra v(n:bigint,k:bigint,p:integer)->integer { return bigint_binomial_prime_valuation(n,k,p); }",
    );
    let mut expected = String::new();
    for (i, (p, d, s)) in [
        (2_i64, 62, 61),
        (2, 63, 1),
        (2, 64, 0),
        (2, 127, 63),
        (2, 128, 64),
        (2, 129, 127),
        (3, 39, 1),
        (3, 40, 1),
        (3, 41, 40),
        (3, 704, 601),
        (5, 999, 627),
        (97, 27, 22),
        (9223372036854775783, 4, 1),
    ]
    .into_iter()
    .enumerate()
    {
        writeln!(
            source,
            r#"bind p{i} = bigint("{p}"); bind n{i} = bigint_pow(p{i},{d});
               bind k{i} = bigint_pow(p{i},{s}); bind z{i} = bigint("1");
               print(v(n{i},k{i},{p}), v(n{i},n{i}-k{i},{p}), v(n{i}-z{i},k{i},{p}));
               print(n{i} == bigint_pow(p{i},{d}), k{i} == bigint_pow(p{i},{s}));"#
        )
        .unwrap();
        writeln!(expected, "{} {} 0\ntrue true", d - s, d - s).unwrap();
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn no_binomial_expansion_or_large_payload_is_needed() {
    let n = format!("1{}", "0".repeat(56));
    let k = format!("5{}", "0".repeat(55));
    let source = format!("print(\"pending\"); print({});", call(&n, &k, 2));
    let limits = |bytes, steps| ExecutionOptions {
        max_bigint_bytes: bytes,
        max_bigint_digits: 57,
        limits: ExecutionLimits {
            max_steps: steps,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    // 7 limbs each for each input and its own mutable cursor.
    let failure = reject(&source, limits(111, 10_000), Kind::BigIntLimit);
    assert_eq!(
        &source[failure.span.start..failure.span.end],
        format!(r#"bigint("{k}")"#)
    );
    // Independently known from s_2(k) (doubling k does not change its popcount).
    assert_eq!(run(&source, limits(112, 10_000)), "pending\n61\n");
    reject(&source, limits(112, 120), Kind::ExecutionLimit);

    let word_source = format!("print({});", call("1000000000", "3", 2));
    // Exact word conversion uses only the two input payloads: 2+1 limbs.
    assert_eq!(run(&word_source, limits(12, 400)), "9\n");
}

#[test]
fn neutral_selection_still_checks_the_radix_and_rejects_composites() {
    let source = r#"
        bind n = bigint("100000000000000000000000000000000000000000000000000000000");
        bind zero = bigint("0");
        print(bigint_binomial_prime_valuation(n,n,2));
        print(bigint_binomial_prime_valuation(n,zero,3));
        print(bigint_binomial_prime_valuation(zero,zero,5));
    "#;
    assert_eq!(run(source, ExecutionOptions::default()), "0\n0\n0\n");
    for p in [
        -3,
        0,
        1,
        49,
        561,
        2047,
        341550071728321,
        3825123056546413051,
    ] {
        let source = format!("print(\"pending\"); print({});", call("98", "0", p));
        let err = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(&source[err.span.start..err.span.end], p.to_string());
    }
}

#[test]
fn signed_and_oversized_selections_report_the_offending_operand() {
    for (n, k, bad) in [("-5", "4", "-5"), ("8", "-2", "-2"), ("8", "9", "9")] {
        let source = format!("print(\"pending नमस्ते\"); print({});", call(n, k, 3));
        let err = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(
            &source[err.span.start..err.span.end],
            format!(r#"bigint("{bad}")"#)
        );
    }
}

#[test]
fn arguments_are_statically_typed() {
    for args in [
        r#"bigint("1"),2,3"#,
        r#"1,bigint("2"),3"#,
        r#"bigint("1"),bigint("0"),bigint("2")"#,
        r#"bigint("1"),bigint("2")"#,
    ] {
        let source = format!("print(bigint_binomial_prime_valuation({args}));");
        let err = scarp::compile(&source).unwrap_err();
        assert!(
            matches!(err.kind, Kind::CallArguments | Kind::TypeMismatch),
            "{err:?}"
        );
    }
}
