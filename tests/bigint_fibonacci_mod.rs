use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write;

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut output = Vec::new();
    scarp::run_with_options(source, &mut output, options).unwrap();
    String::from_utf8(output).unwrap()
}

fn reject(
    source: &str,
    options: ExecutionOptions,
    expected: Kind,
) -> scarp::diagnostics::Diagnostic {
    let mut output = Vec::new();
    let error = match scarp::run_with_options(source, &mut output, options).unwrap_err() {
        RunError::Diagnostic(error) => error,
        error => panic!("expected Scarp language diagnostic, got {error:?}"),
    };
    assert_eq!(error.kind, expected);
    assert!(output.is_empty());
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    error
}

#[test]
fn small_moduli_match_a_linear_recurrence_without_fast_doubling() {
    for moduli in (1_u64..=40).collect::<Vec<_>>().chunks(8) {
        let mut source = String::new();
        let mut expected = String::new();
        for &modulus in moduli {
            let (mut a, mut b) = (0, 1 % modulus);
            for n in 0..96 {
                writeln!(
                    source,
                    "print(bigint_fibonacci_mod({n},bigint(\"{modulus}\")));"
                )
                .unwrap();
                writeln!(expected, "{a}").unwrap();
                (a, b) = (b, (a + b) % modulus);
            }
        }
        assert_eq!(run(&source, ExecutionOptions::default()), expected);
    }
}

#[test]
fn adjacent_word_and_limb_moduli_accept_the_full_signed_index_range() {
    let source = r#"
        pure funcra fib(n: integer, m: bigint) -> bigint {
            return bigint_fibonacci_mod(n,m);
        }
        bind n = 9223372036854775807;
        bind last_word = bigint("18446744073709551615");
        bind first_wide = bigint("18446744073709551616");
        bind next_wide = bigint("18446744073709551617");
        print(fib(n,last_word), fib(n,first_wide), fib(n,next_wide));
        print(fib(500,bigint("170141183460469231731687303715884105727")));
        print(fib(n,bigint("17")), fib(n,bigint("1")));
        print(last_word, first_wide, next_wide);
    "#;
    assert_eq!(
        run(source, ExecutionOptions::default()),
        concat!(
            "13977191103020386828 17645931327057623325 16924096989062743483\n",
            "106772926048701360549202472764887401786\n",
            "13 0\n",
            "18446744073709551615 18446744073709551616 18446744073709551617\n"
        )
    );
}

#[test]
fn wide_results_match_exact_fibonacci_for_manageable_indices() {
    let source = r#"
        bind m = bigint("99999999999999999999999999999999999999999999999999999999999");
        print(bigint_fibonacci_mod(0,m),bigint_fibonacci_mod(1,m),bigint_fibonacci_mod(2,m));
        print(bigint_fibonacci_mod(500,m)==bigint_fibonacci(500)%m);
        print(bigint_fibonacci_mod(501,m)==bigint_fibonacci(501)%m);
        print((bigint_fibonacci_mod(501,m)+bigint_fibonacci_mod(500,m))%m==bigint_fibonacci_mod(502,m));
    "#;
    assert_eq!(
        run(source, ExecutionOptions::default()),
        "0 1 1\ntrue\ntrue\ntrue\n"
    );
}

#[test]
fn invalid_arguments_use_the_responsible_source_span_and_preserve_stdout() {
    let options = ExecutionOptions::default();
    for (index, modulus, argument) in [
        ("-8", "0", "-8"),
        ("0", "0", "bigint(\"0\")"),
        ("1", "-25", "bigint(\"-25\")"),
        ("9223372036854775807", "-1", "bigint(\"-1\")"),
    ] {
        let source =
            format!("print(\"भारत\"); print(bigint_fibonacci_mod({index},bigint(\"{modulus}\")));");
        let error = reject(&source, options, Kind::NumericDomain);
        assert_eq!(&source[error.span.start..error.span.end], argument);
    }
    for call in [
        "bigint_fibonacci_mod(1)",
        "bigint_fibonacci_mod(1,17)",
        "bigint_fibonacci_mod(bigint(\"1\"),bigint(\"17\"))",
    ] {
        assert!(scarp::compile(&format!("print({call});")).is_err());
    }
}

#[test]
fn word_arithmetic_uses_only_operand_and_result_limbs() {
    let source = r#"print("pending"); print(bigint_fibonacci_mod(9223372036854775807,bigint("18446744073709551615")));"#;
    let options = ExecutionOptions {
        max_bigint_digits: 20,
        max_bigint_bytes: 24,
        ..ExecutionOptions::default()
    };
    assert_eq!(run(source, options), "pending\n13977191103020386828\n");
    reject(
        source,
        ExecutionOptions {
            max_bigint_bytes: 23,
            ..options
        },
        Kind::BigIntLimit,
    );
    reject(
        source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 500,
                ..options.limits
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
}

#[test]
fn above_u128_intermediate_products_remain_subject_to_the_digit_limit() {
    let source = r#"print("pending"); print(bigint_fibonacci_mod(9223372036854775807,bigint("340282366920938463463374607431768211456")));"#;
    let limits = ExecutionOptions {
        max_bigint_digits: 39,
        ..ExecutionOptions::default()
    };
    reject(source, limits, Kind::BigIntLimit);
    assert_eq!(
        run(
            source,
            ExecutionOptions {
                max_bigint_digits: 80,
                ..limits
            }
        ),
        "pending\n71711982702422680062330467495900936477\n",
    );
}

#[test]
fn native_u128_results_match_independent_overflowing_linear_recurrence() {
    for modulus in [
        (1_u128 << 64) - 1,
        1 << 64,
        (1 << 64) + 1,
        1 << 97,
        (1 << 127) + 313,
        u128::MAX - 1,
        u128::MAX,
    ] {
        let (mut a, mut b) = (0_u128, 1_u128);
        let mut source = String::new();
        let mut expected = String::new();
        for n in 0..=1024 {
            if n % 11 == 0 || n < 4 {
                writeln!(
                    source,
                    "print(bigint_fibonacci_mod({n},bigint(\"{modulus}\")));"
                )
                .unwrap();
                writeln!(expected, "{a}").unwrap();
            }
            let (sum, overflow) = a.overflowing_add(b);
            (a, b) = (
                b,
                if overflow {
                    sum.wrapping_sub(modulus)
                } else {
                    sum % modulus
                },
            );
        }
        let options = ExecutionOptions {
            max_bigint_digits: modulus.to_string().len(),
            limits: ExecutionLimits {
                max_steps: 20_000_000,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(run(&source, options), expected);
    }
}

#[test]
fn maximum_u128_modulus_needs_only_input_and_output_magnitude_bytes() {
    let source = r#"print("pending"); print(bigint_fibonacci_mod(9223372036854775807,bigint("340282366920938463463374607431768211455")));"#;
    let options = ExecutionOptions {
        max_bigint_digits: 39,
        max_bigint_bytes: 40,
        limits: ExecutionLimits {
            max_steps: 100_000,
            ..Default::default()
        },
        ..Default::default()
    };
    // Independently computed by Python matrix powering modulo 2^128-1.
    assert_eq!(
        run(source, options),
        "pending\n142960774115903412804030636849923868643\n"
    );
    reject(
        source,
        ExecutionOptions {
            max_bigint_bytes: 39,
            ..options
        },
        Kind::BigIntLimit,
    );
    reject(
        source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 100,
                ..options.limits
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
}

#[test]
fn bigint_index_matches_integer_type_entry_point_without_changing_old_signature() {
    let source = r#"
        pure funcra fib(n: bigint, m: bigint) -> bigint {
            return bigint_fibonacci_mod_big(n,m);
        }
        bind w = bigint("18446744073709551557");
        bind u = bigint("340282366920938463463374607431768211423");
        bind m = bigint("1361129467683753853853498429727072845837");
        print(fib(bigint("0"),w), fib(bigint("1"),bigint("1")));
        print(fib(bigint("9223372036854775807"),w)==bigint_fibonacci_mod(9223372036854775807,w));
        print(fib(bigint("9223372036854775807"),u)==bigint_fibonacci_mod(9223372036854775807,u));
        print(fib(bigint("64"),m)==bigint_fibonacci_mod(64,m));
    "#;
    assert_eq!(
        run(source, ExecutionOptions::default()),
        "0 0\ntrue\ntrue\ntrue\n"
    );
    for expression in [
        "bigint_fibonacci_mod_big(5,bigint(\"97\"))",
        "bigint_fibonacci_mod_big(bigint(\"5\"),97)",
        "bigint_fibonacci_mod_big(bigint(\"5\"))",
        "bigint_fibonacci_mod(bigint(\"5\"),bigint(\"97\"))",
    ] {
        assert!(scarp::compile(&format!("print({expression});")).is_err());
    }
}

#[test]
fn bigint_index_boundaries_match_matrix_power_values() {
    // Values are independently computed by powers of the matrix [[1,1],[1,0]].
    // They cross the bit-conversion paths for both index and modulus.
    let source = r#"
        bind mod_w = bigint("18446744073709551557");
        bind mod_u = bigint("340282366920938463463374607431768211423");
        bind mod_b = bigint("1361129467683753853853498429727072845837");
        bind before = bigint("340282366920938463463374607431768211455");
        bind boundary = bigint("340282366920938463463374607431768211456");
        bind after = bigint("340282366920938463463374607431768211457");
        bind sparse = bigint("3138550867693340381917894711603833208060401094268872032261");
        print(bigint_fibonacci_mod_big(bigint("9223372036854775808"),mod_w));
        print(bigint_fibonacci_mod_big(before,mod_w),bigint_fibonacci_mod_big(before,mod_u));
        print(bigint_fibonacci_mod_big(boundary,mod_w),bigint_fibonacci_mod_big(boundary,mod_b));
        print(bigint_fibonacci_mod_big(after,mod_u),bigint_fibonacci_mod_big(after,mod_b));
        print(bigint_fibonacci_mod_big(sparse,mod_w),bigint_fibonacci_mod_big(sparse,mod_b));
        print(sparse == bigint("3138550867693340381917894711603833208060401094268872032261"));
    "#;
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 10_000_000,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    assert_eq!(
        run(source, options),
        concat!(
            "15619440304087233861\n",
            "431181406252422258 121842903226772379058175795349321492637\n",
            "14791395611390392161 1323195648342950051309059328457162068743\n",
            "167062753029521699255064452035440357574 1289332097335590305600281876491831918565\n",
            "8777831912989339763 146226368624989850731825315257077933959\n",
            "true\n"
        )
    );
}

#[test]
fn bigint_index_validates_args_and_avoids_conversion_for_modulus_one() {
    for (index, modulus, highlight) in [("-2", "1", "-2"), ("0", "0", "0"), ("2", "-17", "-17")] {
        let source = format!(
            r#"print("सीमा"); print(bigint_fibonacci_mod_big(bigint("{index}"),bigint("{modulus}")));"#
        );
        let diagnostic = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        let span = diagnostic.span;
        assert_eq!(
            &source[span.start..span.end],
            format!(r#"bigint("{highlight}")"#)
        );
    }
    let value = "340282366920938463463374607431768211456";
    let source = format!(r#"print(bigint_fibonacci_mod_big(bigint("{value}"),bigint("1")));"#);
    let options = ExecutionOptions {
        max_bigint_bytes: 24,
        max_bigint_digits: 39,
        ..ExecutionOptions::default()
    };
    assert_eq!(run(&source, options), "0\n");
    let source = format!(
        r#"print("pending"); print(bigint_fibonacci_mod_big(bigint("{value}"),bigint("17")));"#
    );
    reject(&source, options, Kind::BigIntLimit);
    reject(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 100,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
        Kind::ExecutionLimit,
    );
}
