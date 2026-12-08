use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind},
    ExecutionLimits, ExecutionOptions, RunError,
};

fn run(source: &str, options: ExecutionOptions) -> String {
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
        panic!("expected atomic failure");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert_eq!((out, err), (vec![], vec![]));
    error
}

#[test]
fn word_products_match_independent_signed_multiplication_and_remainders() {
    let mut source = String::new();
    let mut expected = String::new();
    for a in [-116_i128, -17, -1, 0, 1, 19, 137] {
        for b in [-104_i128, -19, -1, 0, 1, 37, 113] {
            for m in [1_i128, 2, 4, 17, 32, 115, 137, i64::MAX.into()] {
                source.push_str(&format!(
                    "print(bigint_mul_mod(bigint(\"{a}\"),bigint(\"{b}\"),bigint(\"{m}\")));\n"
                ));
                expected.push_str(&format!("{}\n", (a * b).rem_euclid(m)));
            }
        }
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn word_near_unsigned_max_materializes_only_inputs_and_canonical_output() {
    let source = r#"
        print(bigint_mul_mod(
            bigint("18446744073709551555"),bigint("18446744073709551554"),bigint("18446744073709551557")
        ));
    "#;
    let options = ExecutionOptions {
        max_bigint_digits: 20,
        max_bigint_bytes: 40, // three 12-byte inputs and a 4-byte result
        ..ExecutionOptions::default()
    };
    assert_eq!(run(source, options), "6\n");
    reject(
        source,
        ExecutionOptions {
            max_bigint_bytes: 39,
            ..options
        },
        DiagnosticKind::BigIntLimit,
    );
}

#[test]
fn wide_accumulator_reduces_carry_and_borrow_at_exact_digit_limit() {
    // The modulus almost fills three decimal limbs; doubling near its
    // ceiling exercises an extra carry that cannot fit the declared cap.
    let source = r#"
        pure funcra mul(a:bigint,b:bigint,m:bigint)->bigint { return bigint_mul_mod(a,b,m); }
        print(mul(bigint("999999999999999999999999992"),bigint("999999999999999999999999990"),bigint("999999999999999999999999995")));
        print(mul(bigint("-999999999999999999999999992"),bigint("999999999999999999999999990"),bigint("999999999999999999999999995")));
    "#;
    assert_eq!(
        run(
            source,
            ExecutionOptions {
                max_bigint_digits: 27,
                ..ExecutionOptions::default()
            }
        ),
        "15\n999999999999999999999999980\n"
    );
}

#[test]
fn oversized_operands_are_individually_reduced_before_the_signed_product() {
    let source = r#"
        print(bigint_mul_mod(bigint("1000000000000000000000000000000090872831923"),bigint("-9999999999999999999999999999999999991802764"),bigint("1000000000000000000000000000000000174039")));
    "#;
    let reference = "158594751625764930828\n";
    for limit in [43, 64, 256] {
        assert_eq!(
            run(
                source,
                ExecutionOptions {
                    max_bigint_digits: limit,
                    ..ExecutionOptions::default()
                }
            ),
            reference
        );
    }
}

#[test]
fn zero_and_invalid_domains_leave_no_partial_output() {
    for text in ["0", "-18446744073709551629"] {
        let argument = format!("bigint(\"{text}\")");
        let source = format!(
            "print(\"pending\"); print(bigint_mul_mod(bigint(\"-2\"),bigint(\"3\"),{argument}));"
        );
        let error = reject(
            &source,
            ExecutionOptions::default(),
            DiagnosticKind::NumericDomain,
        );
        assert_eq!(&source[error.span.start..error.span.end], argument);
    }
    let source = r#"print("pending"); print(bigint_mul_mod(bigint("999999999999999999999999992"),bigint("999999999999999999999999990"),bigint("999999999999999999999999995")));"#;
    reject(
        source,
        ExecutionOptions {
            max_bigint_digits: 27,
            limits: ExecutionLimits {
                max_steps: 250,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
        DiagnosticKind::ExecutionLimit,
    );
}
