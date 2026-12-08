use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

fn run(source: &str) -> String {
    let mut stdout = Vec::new();
    scarp::run(source, &mut stdout).unwrap();
    String::from_utf8(stdout).unwrap()
}

fn failure(source: &str, options: ExecutionOptions, expected: Kind) {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut stdout, &mut stderr, options).unwrap_err()
    else {
        panic!("expected a compiler diagnostic")
    };
    assert_eq!(error.kind, expected);
    assert!(stdout.is_empty() && stderr.is_empty());
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
}

#[test]
fn gcd_handles_signs_zero_and_large_exact_operands() {
    assert_eq!(
        run("print(bigint_gcd(bigint(\"-48\"),bigint(\"18\")),bigint_gcd(bigint(\"0\"),bigint(\"0\")),bigint_gcd(bigint(\"0\"),bigint(\"-17\")),bigint_gcd(bigint(\"-17\"),bigint(\"0\")));"),
        "6 0 17 17\n",
    );
    assert_eq!(
        run("print(bigint_gcd(bigint(\"123456789012345678901234567890\"),bigint(\"987654321098765432109876543210\")));"),
        "9000000000900000000090\n",
    );
    // Every 2^512 - 1 is divisible by 2^256 - 1.
    assert_eq!(
        run("bind n = bigint_pow(bigint(\"2\"),256)-bigint(\"1\"); print(bigint_gcd(bigint_pow(bigint(\"2\"),512)-bigint(\"1\"),n)==n);"),
        "true\n",
    );
}

#[test]
fn lcm_is_nonnegative_reduced_and_zero_safe() {
    assert_eq!(
        run("print(bigint_lcm(bigint(\"-21\"),bigint(\"6\")),bigint_lcm(bigint(\"0\"),bigint(\"12345678901234567890\")),bigint_lcm(bigint(\"0\"),bigint(\"0\")));"),
        "42 0 0\n",
    );
    assert_eq!(
        run("print(bigint_lcm(bigint(\"123456789012345678901234567890\"),bigint(\"987654321098765432109876543210\")));"),
        "13548070124980948012498094801236261410\n",
    );
    assert_eq!(
        run("bind a=bigint(\"-48\"); bind b=bigint(\"18\"); print(bigint_gcd(a,b)*bigint_lcm(a,b)==bigint_abs(a*b));"),
        "true\n",
    );
}

#[test]
fn extended_gcd_preserves_bezout_identity_over_signed_inputs() {
    assert_eq!(
        run(r#"
            pure funcra identity(a: bigint, b: bigint) -> boolean {
                bind bezout: tuple<bigint,bigint,bigint> = bigint_extended_gcd(a,b);
                if bezout[0] != bigint_gcd(a,b) { return false; }
                return a*bezout[1]+b*bezout[2] == bezout[0];
            }
            print(bigint_extended_gcd(bigint("0"),bigint("0")));
            print(bigint_extended_gcd(bigint("-17"),bigint("0")));
            print(bigint_extended_gcd(bigint("0"),bigint("-17")));
            var a = -12;
            while a <= 12 {
                var b = -12;
                while b <= 12 {
                    if identity(bigint_from_integer(a),bigint_from_integer(b)) == false {
                        print(a,b);
                    }
                    b += 1;
                }
                a += 1;
            }
            bind x = bigint("123456789012345678901234567890123456789");
            bind y = bigint("987654321098765432109876543210987654321");
            print(identity(x,y),identity(-x,y),identity(-x,-y),identity(x,-y));
        "#),
        "(0, 0, 0)\n(17, -1, 0)\n(17, 0, -1)\ntrue true true true\n",
    );
}

#[test]
fn extended_gcd_checks_signature_and_preserves_atomic_output_on_tuple_limit() {
    let source = r#"print("pending"); print(bigint_extended_gcd(bigint("31"),bigint("12")));"#;
    failure(
        source,
        ExecutionOptions {
            max_tuple_bytes: 0,
            ..ExecutionOptions::default()
        },
        Kind::TupleAllocation,
    );
    for bad in [
        "bigint_extended_gcd(bigint(\"1\"))",
        "bigint_extended_gcd(1,bigint(\"2\"))",
        "bigint_extended_gcd(x:bigint(\"1\"),y:bigint(\"2\"))",
    ] {
        assert!(scarp::compile(&format!("print({bad});")).is_err());
    }
}

#[test]
fn integer_sqrt_floors_perfect_squares_and_neighbors() {
    assert_eq!(
        run("print(bigint_sqrt(bigint(\"0\")),bigint_sqrt(bigint(\"1\")),bigint_sqrt(bigint(\"2\")),bigint_sqrt(bigint(\"3\")),bigint_sqrt(bigint(\"4\")),bigint_sqrt(bigint(\"8\")),bigint_sqrt(bigint(\"9\")),bigint_sqrt(bigint(\"15\")),bigint_sqrt(bigint(\"16\")),bigint_sqrt(bigint(\"17\")));"),
        "0 1 1 1 2 2 3 3 4 4\n",
    );
    assert_eq!(
        run("print(bigint_sqrt(bigint(\"99\")),bigint_sqrt(bigint(\"100\")),bigint_sqrt(bigint(\"101\")));"),
        "9 10 10\n",
    );
    assert_eq!(
        run("bind x=bigint_pow(bigint(\"2\"),256); print(bigint_sqrt(x*x)==x); print(bigint_sqrt(x*x-bigint(\"1\"))==x-bigint(\"1\"));"),
        "true\ntrue\n",
    );
}

#[test]
fn newton_sqrt_handles_large_decimal_boundaries_exactly() {
    const N: &str = "9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999";
    const ROOT: &str = "99999999999999999999999999999999999999999999999999";
    // Python math.isqrt(10^100 - 1) yields 10^50 - 1.
    let source = format!("print(bigint_to_text(bigint_sqrt(bigint(\"{N}\"))));");
    assert_eq!(run(&source), format!("{ROOT}\n"));
    assert!(scarp::check(&source).is_ok());
}

#[test]
fn number_theory_errors_are_typed_and_atomic() {
    failure(
        "print(\"pending\"); print(bigint_sqrt(bigint(\"-1\")));",
        ExecutionOptions::default(),
        Kind::NumericDomain,
    );
    failure(
        "print(\"pending\"); print(bigint_lcm(bigint(\"999\"),bigint(\"998\")));",
        ExecutionOptions {
            max_bigint_digits: 3,
            ..ExecutionOptions::default()
        },
        Kind::BigIntLimit,
    );
    for expr in [
        "bigint_gcd(1,bigint(\"2\"))",
        "bigint_lcm(bigint(\"2\"), 3)",
        "bigint_sqrt(16)",
    ] {
        assert!(scarp::compile(&format!("print({expr});")).is_err());
    }
}

#[test]
fn sqrt_with_a_one_decimal_digit_quota_does_not_need_an_extra_digit() {
    let source = "print(bigint_sqrt(bigint(\"9\")));";
    let mut stdout = Vec::new();
    scarp::run_with_options(
        source,
        &mut stdout,
        ExecutionOptions {
            max_bigint_digits: 1,
            ..ExecutionOptions::default()
        },
    )
    .unwrap();
    assert_eq!(String::from_utf8(stdout).unwrap(), "3\n");
}

// Independent decimal addition keeps the Fibonacci fixtures separate
// from the compiler functions and gives gcd(F(k+1), F(k)) = 1.
fn decimal_sum(left: &[u8], right: &[u8]) -> Vec<u8> {
    let mut result = Vec::with_capacity(left.len().max(right.len()) + 1);
    let mut carry = 0;
    for i in 0..left.len().max(right.len()) {
        carry += left.get(i).copied().unwrap_or(0) + right.get(i).copied().unwrap_or(0);
        result.push(carry % 10);
        carry /= 10;
    }
    if carry != 0 {
        result.push(carry);
    }
    result
}

#[test]
fn adjacent_fibonacci_gcd_recycles_remainder_storage_under_quota() {
    let (mut a, mut b) = (vec![1], vec![1]);
    for _ in 0..2000 {
        (a, b) = (decimal_sum(&a, &b), a);
    }
    let text = |digits: Vec<u8>| {
        digits
            .into_iter()
            .rev()
            .map(|d| char::from(b'0' + d))
            .collect::<String>()
    };
    let a = text(a);
    let b = text(b);
    let source = format!(
        "print(\"pending\"); bind a=bigint(\"{a}\"); bind b=bigint(\"-{b}\"); print(bigint_gcd(b,a),a==bigint(\"{a}\"),b==bigint(\"-{b}\"));"
    );
    let options = ExecutionOptions {
        max_bigint_bytes: 1400,
        limits: scarp::ExecutionLimits {
            max_steps: 125_000,
            ..Default::default()
        },
        ..ExecutionOptions::default()
    };
    let mut output = Vec::new();
    scarp::run_with_options(&source, &mut output, options).unwrap();
    assert_eq!(String::from_utf8(output).unwrap(), "pending\n1 true true\n");
    failure(
        &source,
        ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps: 70_000,
                ..options.limits
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
}

#[test]
fn quotient_one_fast_path_matches_independent_gcd_around_boundary() {
    use std::fmt::Write;
    let mut source = String::new();
    let mut expected = String::new();
    let mut state = 0xF1B_u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        u128::from(state)
    };
    let gcd = |mut a: u128, mut b: u128| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    for i in 0..180 {
        let b = next() * (10_u128.pow(4 + i % 14)) + next() + 1;
        let a = match i % 6 {
            0 => b * 2 - 1,
            1 => b * 2,
            2 => b * 2 + 1,
            3 => b + 1,
            4 => b + next() % b,
            _ => b * 3 - 1,
        };
        let left = if i & 1 == 0 { "-" } else { "" };
        let right = if i & 2 == 0 { "-" } else { "" };
        writeln!(
            source,
            "print(bigint_gcd(bigint(\"{left}{a}\"),bigint(\"{right}{b}\")));"
        )
        .unwrap();
        writeln!(expected, "{}", gcd(a, b)).unwrap();
    }
    let mut output = Vec::new();
    scarp::run_with_options(
        &source,
        &mut output,
        ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps: 2_000_000,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(String::from_utf8(output).unwrap(), expected);
}

#[test]
fn native_gcd_tail_matches_u128_oracle_across_word_and_sign_boundaries() {
    use std::fmt::Write;
    let mut source = String::new();
    let mut expected = String::new();
    let mut state = 819027_u128;
    for n in 0..144 {
        state = state.wrapping_mul(2075938164234815077).wrapping_add(7);
        let a = state;
        let b = match n % 7 {
            0 => 1,
            1 => 1_000_000_001,
            2 => u128::from(u64::MAX) - 1,
            3 => u128::from(u64::MAX),
            4 => u128::from(u64::MAX) + 1,
            5 => u128::from(u64::MAX) + 2,
            _ => state % (1 << 47) + 1,
        };
        let (mut x, mut y) = (a, b);
        while y != 0 {
            (x, y) = (y, x % y);
        }
        let left = if n & 1 == 1 { "-" } else { "" };
        let right = if n & 2 == 2 { "-" } else { "" };
        writeln!(source, "print(bigint_gcd(bigint(\"{left}{a}\"),bigint(\"{right}{b}\")),bigint_gcd(bigint(\"{right}{b}\"),bigint(\"{left}{a}\")));").unwrap();
        writeln!(expected, "{x} {x}").unwrap();
    }
    assert_eq!(run(&source), expected);
}

#[test]
fn wide_native_gcd_allocates_only_materialized_result_limbs() {
    let divisor = "12200160415121876738"; // F(93)
    let coprime = format!("{divisor}{}7540113804746346429", "0".repeat(8951)); // F(92) residue
    let divisible = format!("{divisor}{}", "0".repeat(8970));
    let options = ExecutionOptions {
        max_bigint_bytes: 4 * (coprime.len().div_ceil(9) + 3),
        limits: scarp::ExecutionLimits {
            max_steps: 14_000,
            ..Default::default()
        },
        ..Default::default()
    };
    let source = |number: &str| {
        format!(
            "print(\"pending\"); print(bigint_gcd(bigint(\"-{number}\"),bigint(\"-{divisor}\")));"
        )
    };
    let mut output = Vec::new();
    scarp::run_with_options(&source(&divisible), &mut output, options).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        format!("pending\n{divisor}\n")
    );
    let mut output = Vec::new();
    let inclusive = ExecutionOptions {
        max_bigint_bytes: options.max_bigint_bytes + 4,
        ..options
    };
    scarp::run_with_options(&source(&coprime), &mut output, inclusive).unwrap();
    assert_eq!(output, b"pending\n1\n");
    failure(&source(&coprime), options, Kind::BigIntLimit);
    failure(
        &source(&coprime),
        ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps: 9_500,
                ..inclusive.limits
            },
            ..inclusive
        },
        Kind::ExecutionLimit,
    );
}

#[test]
fn integer_sqrt_handles_unsigned_word_ceiling_and_wide_neighbor() {
    let source = r#"
        print(bigint_sqrt(bigint("18446744073709551615")));
        print(bigint_sqrt(bigint("18446744073709551616")));
        print(bigint_sqrt(bigint("340282366920938463426481119284349108224")));
        print(bigint_sqrt(bigint("340282366920938463426481119284349108225")));
        print(bigint_sqrt(bigint("340282366920938463463374607431768211455")));
        print(bigint_sqrt(bigint("340282366920938463463374607431768211456")));
    "#;
    assert_eq!(
        run(source),
        concat!(
            "4294967295\n",
            "4294967296\n",
            "18446744073709551614\n",
            "18446744073709551615\n",
            "18446744073709551615\n",
            "18446744073709551616\n"
        )
    );
}

#[test]
fn integer_sqrt_floors_neighbors_across_all_word_bits() {
    let mut src = String::new();
    let mut expected = String::new();
    for shift in 1..64 {
        let root = (1_u128 << shift) + 1;
        let square = root * root;
        for (n, result) in [(square - 1, root - 1), (square, root), (square + 1, root)] {
            src.push_str(&format!("print(bigint_sqrt(bigint(\"{n}\")));\n"));
            expected.push_str(&format!("{result}\n"));
        }
    }
    assert_eq!(run(&src), expected);
}

#[test]
fn mixed_width_lcm_reuses_divisible_magnitude_under_input_only_budget() {
    let wide = "18446744073709551615".repeat(4);
    let options = ExecutionOptions {
        max_bigint_bytes: 48,
        ..ExecutionOptions::default()
    };
    for (left, right) in [
        (format!("-{wide}"), "18446744073709551615".into()),
        ("-18446744073709551615".into(), wide.clone()),
    ] {
        let source =
            format!(r#"print("pending"); print(bigint_lcm(bigint("{left}"),bigint("{right}")));"#);
        let mut stdout = Vec::new();
        scarp::run_with_options(&source, &mut stdout, options).unwrap();
        assert_eq!(
            String::from_utf8(stdout).unwrap(),
            format!("pending\n{wide}\n")
        );
        assert!(scarp::check_with_options(&source, options).is_ok());
        failure(
            &source,
            ExecutionOptions {
                max_bigint_bytes: 47,
                ..options
            },
            Kind::BigIntLimit,
        );
    }
}

#[test]
fn mixed_width_lcm_reduces_a_partial_factor_and_preserves_output_digit_limit() {
    let source = r#"print("pending"); print(bigint_lcm(bigint("-123456789012345678901234567892"),bigint("-14")));"#;
    let options = ExecutionOptions {
        max_bigint_digits: 30,
        ..ExecutionOptions::default()
    };
    let mut stdout = Vec::new();
    scarp::run_with_options(source, &mut stdout, options).unwrap();
    assert_eq!(stdout, b"pending\n864197523086419752308641975244\n");
    let too_large = r#"print("pending"); print(bigint_lcm(bigint("923456789012345678901234567890"),bigint("14")));"#;
    failure(too_large, options, Kind::BigIntLimit);
}
