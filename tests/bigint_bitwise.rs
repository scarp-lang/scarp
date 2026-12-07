use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

fn run(source: &str) -> String {
    let mut stdout = Vec::new();
    scarp::run(source, &mut stdout).unwrap();
    String::from_utf8(stdout).unwrap()
}

fn fail(source: &str, options: ExecutionOptions, kind: Kind) {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut stdout, &mut stderr, options).unwrap_err()
    else {
        panic!("expected a diagnostic")
    };
    assert_eq!(error.kind, kind);
    assert!(stdout.is_empty() && stderr.is_empty());
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
}

#[test]
fn signed_bitwise_matches_infinite_twos_complement_semantics() {
    assert_eq!(
        run("print(bigint_and(bigint(\"5\"),bigint(\"3\")),bigint_or(bigint(\"5\"),bigint(\"3\")),bigint_xor(bigint(\"5\"),bigint(\"3\")),bigint_not(bigint(\"5\")));"),
        "1 7 6 -6\n",
    );
    assert_eq!(
        run("print(bigint_and(bigint(\"-5\"),bigint(\"3\")),bigint_or(bigint(\"-5\"),bigint(\"3\")),bigint_xor(bigint(\"-5\"),bigint(\"3\")),bigint_not(bigint(\"-5\")));"),
        "3 -5 -8 4\n",
    );
    assert_eq!(
        run("print(bigint_not(bigint(\"0\")),bigint_not(bigint(\"-1\")),bigint_and(bigint(\"0\"),bigint(\"-1\")),bigint_or(bigint(\"0\"),bigint(\"-1\")));"),
        "-1 0 0 -1\n",
    );
}

#[test]
fn large_signed_operations_match_independent_python_integer_oracle() {
    const A: &str = "-123456789012345678901234567890";
    const B: &str = "98765432109876543210987654321";
    let source = format!(
        "bind a=bigint(\"{A}\"); bind b=bigint(\"{B}\"); print(bigint_and(a,b)); print(bigint_or(a,b)); print(bigint_xor(a,b)); print(bigint_not(a)); print(bigint_shl(a,37)); print(bigint_shr(a,37));"
    );
    assert_eq!(
        run(&source),
        "15165747737836113450097443872\n-39857104640305249140344357441\n-55022852378141362590441801313\n123456789012345678901234567889\n-16967771880870298596087029859591735214080\n-898266364037013256\n",
    );
}

#[test]
fn bitwise_identities_hold_for_large_negative_and_positive_values() {
    assert_eq!(
        run("bind x=bigint_pow(bigint(\"2\"),512); print(bigint_and(bigint(\"-1\"),x)==x,bigint_or(bigint(\"-1\"),x)==bigint(\"-1\"),bigint_xor(x,x)==bigint(\"0\"),bigint_xor(bigint(\"-1\"),x)==bigint_not(x));"),
        "true true true true\n",
    );
    assert_eq!(
        run("bind a=bigint(\"-12345678901234567890\"); bind b=bigint(\"987654321\"); print(bigint_xor(a,b)==bigint_or(a,b)-bigint_and(a,b));"),
        "true\n",
    );
}

#[test]
fn shifts_are_exact_and_arithmetic_for_negative_numbers() {
    assert_eq!(
        run("print(bigint_shl(bigint(\"-3\"),5),bigint_shr(bigint(\"-3\"),1),bigint_shr(bigint(\"-9\"),2),bigint_shr(bigint(\"9\"),2));"),
        "-96 -2 -3 2\n",
    );
    assert_eq!(
        run("print(bigint_shr(bigint(\"-1\"),9223372036854775807),bigint_shr(bigint(\"1\"),9223372036854775807),bigint_shl(bigint(\"0\"),9223372036854775807));"),
        "-1 0 0\n",
    );
    assert_eq!(
        run("print(bigint_bit_length(bigint_shl(bigint(\"1\"),1000)),bigint_shr(bigint_shl(bigint(\"3\"),513),513));"),
        "1001 3\n",
    );
}

#[test]
fn signed_bitwise_works_in_typed_functions() {
    assert_eq!(
        run("pure funcra mask(n:bigint,m:bigint)->bigint { return bigint_and(n,m); } print(mask(bigint(\"-1\"),bigint(\"255\")));"),
        "255\n",
    );
}

#[test]
fn invalid_shifts_types_and_resource_limits_are_explicit() {
    for expr in [
        "bigint_shl(bigint(\"2\"),-1)",
        "bigint_shr(bigint(\"-1\"),-1)",
    ] {
        fail(
            &format!("print(\"pending\"); print({expr});"),
            ExecutionOptions::default(),
            Kind::NumericDomain,
        );
    }
    fail(
        "print(\"pending\"); print(bigint_shl(bigint(\"2\"),1000000));",
        ExecutionOptions::default(),
        Kind::BigIntLimit,
    );
    fail(
        "print(\"pending\"); print(bigint_and(bigint(\"255\"),bigint(\"127\")));",
        ExecutionOptions {
            max_bigint_bytes: 8,
            ..ExecutionOptions::default()
        },
        Kind::BigIntLimit,
    );
    fail(
        "print(\"pending\"); print(bigint_shl(bigint(\"3\"),100));",
        ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps: 40,
                ..scarp::ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
        Kind::ExecutionLimit,
    );
    for expr in [
        "bigint_and(1,bigint(\"1\"))",
        "bigint_or(bigint(\"1\"),1)",
        "bigint_xor(bigint(\"1\"),1.5)",
        "bigint_not(1)",
        "bigint_shl(bigint(\"1\"),1.0)",
        "bigint_shr(1,1)",
    ] {
        assert!(scarp::compile(&format!("print({expr});")).is_err());
    }
}

#[test]
fn limb_sized_right_shifts_match_signed_i128_around_all_edges() {
    use std::fmt::Write;
    let mut source = String::new();
    let mut expected = String::new();
    let radix = 1_000_000_000_i128;
    for shift in [0, 1, 8, 9, 29, 30, 31, 32, 33, 34, 35, 36] {
        for magnitude in [
            0,
            1,
            2,
            i128::from(i64::MAX),
            radix - 1,
            radix,
            radix.pow(2) - 1,
            radix.pow(2),
            radix.pow(3) - 1,
            radix.pow(3),
            (radix.pow(3) - 1) * (1_i128 << 34) + 1,
            (1_i128 << 110) - 1,
        ] {
            for signed in [magnitude, -magnitude] {
                writeln!(source, "print(bigint_shr(bigint(\"{signed}\"),{shift}));").unwrap();
                writeln!(expected, "{}", signed >> shift).unwrap();
            }
        }
    }
    assert_eq!(run(&source), expected);
}

#[test]
fn limb_right_shift_uses_only_output_allocation_and_checks_work_before_publish() {
    let magnitude = format!("8589934592{}1", "0".repeat(4499)); // 2^33 * 10^4500 + 1
    let rounded = format!("-1{}1\n", "0".repeat(4499));
    let source = format!("print(bigint_shr(bigint(\"-{magnitude}\"),33));");
    let options = ExecutionOptions {
        max_bigint_bytes: 4 * (502 + 501),
        limits: scarp::ExecutionLimits {
            max_steps: 12_500,
            ..Default::default()
        },
        ..ExecutionOptions::default()
    };
    let mut stdout = Vec::new();
    scarp::run_with_options(&source, &mut stdout, options).unwrap();
    assert_eq!(String::from_utf8(stdout).unwrap(), rounded);
    let pending = format!("print(\"pending\"); {source}");
    fail(
        &pending,
        ExecutionOptions {
            max_bigint_bytes: options.max_bigint_bytes - 4,
            ..options
        },
        Kind::BigIntLimit,
    );
    fail(
        &pending,
        ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps: 5_000,
                ..options.limits
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
}

#[test]
fn boolean_identities_match_native_signed_oracle_without_confusing_shared_opposite_signs() {
    use std::fmt::Write;
    let mut source = String::new();
    let mut expected = String::new();
    for a in [
        0_i128,
        1,
        -1,
        2,
        -2,
        i64::MAX as i128,
        i64::MIN as i128,
        (1_i128 << 109) + 17,
        -((1_i128 << 109) + 17),
    ] {
        writeln!(
            source,
            "bind a{}=bigint(\"{a}\");",
            expected.lines().count()
        )
        .unwrap();
        let name = format!("a{}", expected.lines().count());
        for (operand, b) in [
            ("bigint(\"0\")".into(), 0),
            ("bigint(\"-1\")".into(), -1),
            (name.clone(), a),
            (format!("-{name}"), -a),
        ] {
            writeln!(
                source,
                "print(bigint_and({name},{operand}),bigint_or({operand},{name}),bigint_xor({name},{operand}));"
            ).unwrap();
            writeln!(expected, "{} {} {}", a & b, a | b, a ^ b).unwrap();
        }
    }
    assert_eq!(run(&source), expected);
}

#[test]
fn wide_identity_operations_charge_no_new_magnitude_storage() {
    let magnitude = "967124853".repeat(1000);
    let source = format!(
        "print(\"pending\"); bind a=bigint(\"-{magnitude}\"); bind z=bigint(\"0\"); bind ones=bigint(\"-1\"); print(bigint_and(a,z),bigint_xor(a,a),bigint_or(a,ones)); print(bigint_or(z,a)==a,bigint_and(a,ones)==a,bigint_xor(a,z)==a,bigint_or(a,a)==a);"
    );
    let options = ExecutionOptions {
        max_bigint_bytes: 4 * (1000 + 1),
        limits: scarp::ExecutionLimits {
            max_steps: 15_000,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut output = Vec::new();
    scarp::run_with_options(&source, &mut output, options).unwrap();
    assert_eq!(output, b"pending\n0 0 -1\ntrue true true true\n");
    fail(
        &source,
        ExecutionOptions {
            max_bigint_bytes: options.max_bigint_bytes - 4,
            ..options
        },
        Kind::BigIntLimit,
    );
    fail(
        &source,
        ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps: 9_000,
                ..options.limits
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
}

#[test]
fn grouped_word_conversion_preserves_internal_zero_words_and_sign_extension() {
    use std::fmt::Write;
    let mut source = String::new();
    let mut expected = String::new();
    for (index, shift) in [30_u32, 31, 32, 33, 62, 63, 64, 65, 94, 95, 96, 97, 120]
        .into_iter()
        .enumerate()
    {
        for (variant, (a, b)) in [
            ((1_i128 << shift) + 3, (1_i128 << (shift - 1)) + 9),
            (-((1_i128 << shift) + 3), (1_i128 << (shift - 1)) + 9),
            ((1_i128 << shift) + 3, -((1_i128 << (shift - 1)) + 9)),
            (-((1_i128 << shift) + 3), -((1_i128 << (shift - 1)) + 9)),
        ]
        .into_iter()
        .enumerate()
        {
            let lhs = format!("a{index}{variant}");
            let rhs = format!("b{index}{variant}");
            writeln!(source, "bind {lhs}=bigint(\"{a}\"); bind {rhs}=bigint(\"{b}\"); print(bigint_and({lhs},{rhs}),bigint_or({lhs},{rhs}),bigint_xor({lhs},{rhs}));").unwrap();
            writeln!(expected, "{} {} {}", a & b, a | b, a ^ b).unwrap();
        }
    }
    assert_eq!(run(&source), expected);
}

#[test]
fn generic_grouped_boolean_work_remains_prepaid_under_wide_operands() {
    let digits = "981237645".repeat(1000);
    let mask = u64::MAX - 1;
    let source =
        format!("print(\"pending\"); print(bigint_and(bigint(\"{digits}\"),bigint(\"{mask}\")));");
    let reference = digits.bytes().fold(0_u64, |r, d| {
        r.wrapping_mul(10).wrapping_add(u64::from(d - b'0'))
    }) & mask;
    let options = ExecutionOptions {
        limits: scarp::ExecutionLimits {
            max_steps: 320_000,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut result = Vec::new();
    scarp::run_with_options(&source, &mut result, options).unwrap();
    assert_eq!(
        String::from_utf8(result).unwrap(),
        format!("pending\n{reference}\n")
    );
    fail(
        &source,
        ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps: 100_000,
                ..options.limits
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
}
