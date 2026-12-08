use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write as _;

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut bytes = Vec::new();
    scarp::run_with_options(source, &mut bytes, options).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: Kind) -> scarp::diagnostics::Diagnostic {
    let mut bytes = Vec::new();
    let RunError::Diagnostic(diag) =
        scarp::run_with_options(source, &mut bytes, options).unwrap_err()
    else {
        panic!("expected a language diagnostic");
    };
    assert_eq!(diag.kind, kind, "{diag:?}");
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        diag
    );
    assert!(bytes.is_empty());
    diag
}

#[test]
fn small_values_match_explicit_factorial_expansion() {
    let mut program = String::from(
        "pure funcra v(n:bigint,p:integer)->bigint { return bigint_factorial_prime_valuation(n,p); }",
    );
    let mut expected = String::new();
    let mut product = 1_u128;
    for n in 0_u128..=34 {
        product *= n.max(1);
        for p in [2, 3, 5, 7, 13, 29, 37, 53, 65537] {
            let mut reduced = product;
            let mut count = 0;
            while reduced % p == 0 {
                reduced /= p;
                count += 1;
            }
            writeln!(program, r#"print(v(bigint("{n}"),{p}));"#).unwrap();
            writeln!(expected, "{count}").unwrap();
        }
    }
    assert_eq!(run(&program, ExecutionOptions::default()), expected);
}

#[test]
fn word_and_wide_progressions_match_geometric_sum() {
    let mut source = String::new();
    for (i, (p, d)) in [
        (2_i64, 64),
        (2, 127),
        (2, 128),
        (2, 129),
        (2, 530),
        (3, 39),
        (3, 40),
        (3, 41),
        (3, 609),
        (97, 150),
        (9223372036854775783, 6),
    ]
    .into_iter()
    .enumerate()
    {
        writeln!(
            source,
            r#"
             bind p{i}=bigint("{p}");
             bind n{i}=bigint_pow(p{i},{d});
             bind one{i}=bigint("1");
             bind v{i}:bigint=bigint_factorial_prime_valuation(n{i},{p});
             print(v{i}==(n{i}-one{i})/(p{i}-one{i}));
             bind below{i}=n{i}-one{i};
             print(bigint_factorial_prime_valuation(below{i},{p}) ==
                   v{i}-bigint_from_integer({d}));
             print(n{i}==bigint_pow(p{i},{d}));
        "#
        )
        .unwrap();
    }
    assert_eq!(
        run(&source, ExecutionOptions::default()),
        "true\n".repeat(33)
    );
}

#[test]
fn wide_factorial_valuations_agree_with_separate_binomial_valuations() {
    let mut source = String::new();
    let mut expected = String::new();
    for (i, (p, n, k)) in [
        (
            2_i64,
            "100000000000000000000000000000000000000000000000000000000",
            "12345678901928374650123456789091283746501234567890912345",
        ),
        (
            3,
            "989898989898989898989898989898989898989898989898989898989898989",
            "8765476549765434567678989898989898989898989898989898989",
        ),
        (
            65537,
            "25000000000000000000000000000000000000000000000000000000000000000",
            "123456789123456789123456789123456789123456789123456789",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        writeln!(source,r#"
             bind n{i}=bigint("{n}"); bind k{i}=bigint("{k}");
             bind vn{i}=bigint_factorial_prime_valuation(n{i},{p});
             bind vk{i}=bigint_factorial_prime_valuation(k{i},{p});
             bind vr{i}=bigint_factorial_prime_valuation(n{i}-k{i},{p});
             print(vn{i}-vk{i}-vr{i}==bigint_from_integer(bigint_binomial_prime_valuation(n{i},k{i},{p})));
        "#).unwrap();
        expected.push_str("true\n");
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn exact_scratch_quotas_need_only_one_mutable_payload_for_wide_inputs() {
    let n = format!("1{}", "0".repeat(56));
    for p in [2, 17] {
        let argument = format!(r#"bigint("{n}")"#);
        let source =
            format!("print(\"pending\"); print(bigint_factorial_prime_valuation({argument},{p}));");
        let options = |max_bigint_bytes, max_steps| ExecutionOptions {
            max_bigint_bytes,
            max_bigint_digits: 57,
            limits: ExecutionLimits {
                max_steps,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        };
        // 7 initial limbs plus exactly one 7-limb scratch/result vector.
        let failure = reject(&source, options(55, 20_000), Kind::BigIntLimit);
        assert_eq!(&source[failure.span.start..failure.span.end], argument);
        assert_eq!(run(&source, options(56, 20_000)).lines().count(), 2);
        reject(&source, options(56, 100), Kind::ExecutionLimit);
    }
    let source = r#"print(bigint_factorial_prime_valuation(bigint("340282366920938463463374607431768211455"),2));"#;
    let admission = ExecutionOptions {
        max_bigint_bytes: 40,
        ..ExecutionOptions::default()
    };
    assert_eq!(
        run(source, admission),
        "340282366920938463463374607431768211327\n"
    );
    reject(
        source,
        ExecutionOptions {
            max_bigint_bytes: 39,
            ..admission
        },
        Kind::BigIntLimit,
    );
}

#[test]
fn invalid_operands_report_precise_domains_even_when_the_result_would_be_zero() {
    for (expression, expected) in [
        (
            r#"bigint_factorial_prime_valuation(bigint("-2"),2)"#,
            r#"bigint("-2")"#,
        ),
        (r#"bigint_factorial_prime_valuation(bigint("0"),-2)"#, "-2"),
        (r#"bigint_factorial_prime_valuation(bigint("1"),1)"#, "1"),
        (
            r#"bigint_factorial_prime_valuation(bigint("0"),3825123056546413051)"#,
            "3825123056546413051",
        ),
    ] {
        let source = format!("print(\"queued नमस्ते\"); print({expression});");
        let err = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(&source[err.span.start..err.span.end], expected);
    }
    for args in [
        r#"10,2"#,
        r#"bigint("10"),bigint("2")"#,
        r#"bigint("10")"#,
        r#"bigint("10"),2,3"#,
    ] {
        let err = scarp::compile(&format!("print(bigint_factorial_prime_valuation({args}));"))
            .unwrap_err();
        assert!(
            matches!(err.kind, Kind::CallArguments | Kind::TypeMismatch),
            "{err:?}"
        );
    }
}
