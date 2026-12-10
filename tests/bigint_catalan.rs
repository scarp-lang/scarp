use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write as _;

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut bytes = Vec::new();
    scarp::run_with_options(source, &mut bytes, options).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: Kind) -> scarp::diagnostics::Diagnostic {
    let mut bytes = Vec::new();
    let RunError::Diagnostic(error) =
        scarp::run_with_options(source, &mut bytes, options).unwrap_err()
    else {
        panic!("expected a language diagnostic");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert!(bytes.is_empty());
    error
}

// Independent Catalan definition: count walks with balanced opening and
// closing tokens, never dropping below zero, by dynamic programming.
fn dyck_walks(pairs: usize) -> u128 {
    let mut previous = vec![0; pairs + 2];
    previous[0] = 1_u128;
    let mut current = previous.clone();
    for _ in 0..pairs * 2 {
        current.fill(0);
        for depth in 0..=pairs {
            if depth > 0 {
                current[depth - 1] += previous[depth];
            }
            if depth < pairs {
                current[depth + 1] += previous[depth];
            }
        }
        std::mem::swap(&mut current, &mut previous);
    }
    previous[0]
}

#[test]
fn actual_language_matches_balanced_walk_oracle_through_sixty_terms() {
    let mut source = String::from("pure funcra c(n:integer)->bigint { return bigint_catalan(n); }");
    let mut expected = String::new();
    for n in 0..=60 {
        writeln!(source, "print(c({n}));").unwrap();
        writeln!(expected, "{}", dyck_walks(n)).unwrap();
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn large_catalan_matches_binomial_identity_through_source_calls() {
    let mut source = String::new();
    for n in [75, 112, 163, 288, 501, 720] {
        writeln!(
            source,
            "print(bigint_catalan({n}) * bigint_from_integer({n} + 1) == bigint_binomial(2 * {n}, {n}));",
        ).unwrap();
    }
    assert_eq!(
        run(&source, ExecutionOptions::default()),
        "true\n".repeat(6)
    );
}

#[test]
fn exact_digit_limit_can_be_smaller_than_the_central_coefficient() {
    let source = r#"print("pending"); bind n: bigint = bigint_catalan(75); print(n);"#;
    let limit = |max_bigint_digits| ExecutionOptions {
        max_bigint_digits,
        ..ExecutionOptions::default()
    };
    assert_eq!(
        run(source, limit(43)),
        "pending\n1221395654430378811828760722007962130791020\n"
    );
    let err = reject(source, limit(42), Kind::BigIntLimit);
    assert_eq!(&source[err.span.start..err.span.end], "75");
    reject(
        "print(bigint_binomial(150,75));",
        limit(43),
        Kind::BigIntLimit,
    );

    let allocation = |max_bigint_bytes| ExecutionOptions {
        max_bigint_bytes,
        ..limit(43)
    };
    assert_eq!(
        run(source, allocation(48)),
        "pending\n1221395654430378811828760722007962130791020\n"
    );
    let err = reject(source, allocation(47), Kind::BigIntLimit);
    assert_eq!(&source[err.span.start..err.span.end], "75");
}

#[test]
fn improbable_indices_fail_resource_preflight_without_expansion() {
    let source = r#"print("pending"); print(bigint_catalan(9223372036854775807));"#;
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 60,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    let err = reject(source, options, Kind::BigIntLimit);
    assert_eq!(&source[err.span.start..err.span.end], "9223372036854775807");
    let source = r#"print("pending"); print(bigint_catalan(500));"#;
    let low_payload = ExecutionOptions {
        max_bigint_bytes: 32,
        ..options
    };
    reject(source, low_payload, Kind::BigIntLimit);
    reject(source, options, Kind::ExecutionLimit);
}

#[test]
fn negative_and_untyped_indices_fail_precisely() {
    for index in ["-1", "-9223372036854775808"] {
        let source = format!("print(\"pending नमस्ते\"); print(bigint_catalan({index}));");
        let err = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(&source[err.span.start..err.span.end], index);
    }
    for args in [r#"bigint("9")"#, "9.0", "2,3", ""] {
        let source = format!("print(bigint_catalan({args}));");
        let err = scarp::compile(&source).unwrap_err();
        assert!(
            matches!(err.kind, Kind::CallArguments | Kind::TypeMismatch),
            "{err:?}"
        );
    }
}
