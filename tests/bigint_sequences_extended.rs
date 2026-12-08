use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};

fn run(source: &str) -> String {
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

fn fails(source: &str, options: ExecutionOptions, kind: Kind) {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap_err()
    else {
        panic!("expected diagnostic");
    };
    assert_eq!(error.kind, kind);
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert!(out.is_empty() && err.is_empty());
}

#[test]
fn fibonacci_matches_known_values_and_recurrence() {
    assert_eq!(
        run(r#"
            print(bigint_fibonacci(0),bigint_fibonacci(1),bigint_fibonacci(2));
            print(bigint_fibonacci(10),bigint_fibonacci(100));
            print(bigint_fibonacci(500)==bigint_fibonacci(499)+bigint_fibonacci(498));
        "#),
        "0 1 1\n55 354224848179261915075\ntrue\n"
    );
}

#[test]
fn combinatorics_matches_exact_values_and_identities() {
    assert_eq!(
        run(r#"
            print(bigint_binomial(5,2),bigint_binomial(0,0),bigint_binomial(100,50));
            print(bigint_permutation(5,2),bigint_permutation(100,0));
            print(bigint_binomial(50,7)==bigint_binomial(50,43));
            print(bigint_permutation(25,5)==bigint_binomial(25,5)*bigint_factorial(5));
        "#),
        "10 1 100891344545564193334812497256\n20 1\ntrue\ntrue\n"
    );
}

#[test]
fn prime_search_is_strict_and_exact() {
    assert_eq!(
        run(r#"
            print(bigint_next_prime(bigint("-10")),bigint_next_prime(bigint("1")));
            print(bigint_next_prime(bigint("2")),bigint_next_prime(bigint("97")));
            print(bigint_next_prime(bigint("1000000")));
        "#),
        "2 2\n3 101\n1000003\n"
    );
}

#[test]
fn square_and_power_of_two_predicates_cover_boundaries() {
    assert_eq!(
        run(r#"
            print(bigint_is_perfect_square(bigint("-4")),bigint_is_perfect_square(bigint("0")));
            print(bigint_is_perfect_square(bigint("144")),bigint_is_perfect_square(bigint("145")));
            print(bigint_is_perfect_square(bigint_pow(bigint("10"),100)));
            print(bigint_is_power_of_two(bigint("0")),bigint_is_power_of_two(bigint("-8")));
            print(bigint_is_power_of_two(bigint("1")),bigint_is_power_of_two(bigint("3")));
            bind n=bigint_pow(bigint("2"),100);
            print(bigint_is_power_of_two(n),bigint_is_power_of_two(n+bigint("2")));
        "#),
        "false true\ntrue false\ntrue\nfalse false\ntrue false\ntrue false\n"
    );
}

#[test]
fn decimal_reverse_and_palindrome_cross_limb_boundaries() {
    assert_eq!(
        run(r#"
            print(bigint_reverse(bigint("-1200")),bigint_reverse(bigint("0")));
            print(bigint_reverse(bigint("12345678901234567890")));
            print(bigint_is_palindrome(bigint("1234567890987654321")));
            print(bigint_is_palindrome(bigint("-121")),bigint_is_palindrome(bigint("10")));
            print(bigint_is_palindrome(bigint("0")));
        "#),
        "-21 0\n9876543210987654321\ntrue\nfalse false\ntrue\n"
    );
}

#[test]
fn min_max_preserve_signed_order_and_mod_inverse_is_canonical() {
    assert_eq!(
        run(r#"
            print(bigint_min(bigint("-12345678901234567890"),bigint("-7")));
            print(bigint_max(bigint("-7"),bigint("0")));
            print(bigint_mod_inverse(bigint("3"),bigint("11")));
            print(bigint_mod_inverse(bigint("-3"),bigint("11")));
            bind m=bigint("100000000000000000003");
            bind a=bigint("2");
            bind inv=bigint_mod_inverse(a,m);
            print((a*inv)%m);
        "#),
        "-12345678901234567890\n0\n4\n7\n1\n"
    );
}

#[test]
fn invalid_domains_types_and_budgets_are_rejected_atomically() {
    for expression in [
        "bigint_fibonacci(-1)",
        "bigint_binomial(5,6)",
        "bigint_permutation(5,-1)",
        "bigint_mod_inverse(bigint(\"2\"),bigint(\"4\"))",
        "bigint_mod_inverse(bigint(\"2\"),bigint(\"1\"))",
        "bigint_mod_inverse(bigint(\"2\"),bigint(\"-7\"))",
    ] {
        fails(
            &format!("print(\"pending\"); print({expression});"),
            ExecutionOptions::default(),
            Kind::NumericDomain,
        );
    }
    fails(
        "print(\"pending\"); print(bigint_fibonacci(1000000000));",
        ExecutionOptions::default(),
        Kind::BigIntLimit,
    );
    fails(
        "print(\"pending\"); print(bigint_next_prime(bigint(\"1000000\")));",
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 30,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
        Kind::ExecutionLimit,
    );
    for expression in [
        "bigint_fibonacci(bigint(\"10\"))",
        "bigint_min(1,2)",
        "bigint_binomial(10,2.5)",
        "bigint_reverse(\"123\")",
    ] {
        assert!(scarp::compile(&format!("print({expression});")).is_err());
    }
}

#[test]
fn square_residue_sieve_is_exact_across_decimal_limb_boundaries() {
    // The reference expectation is established in u128, independently of
    // Scarp's limb representation and root procedure.
    let mut expected = String::new();
    let mut source = String::new();
    for root in [
        2_u128,
        10,
        31_622,
        31_623,
        999_999_999,
        1_000_000_000,
        1_000_000_001,
        u64::MAX as u128,
    ] {
        let square = root * root;
        for (value, is_square) in [(square - 1, false), (square, true), (square + 1, false)] {
            source.push_str(&format!(
                "print(bigint_is_perfect_square(bigint(\"{value}\")));\n"
            ));
            expected.push_str(if is_square { "true\n" } else { "false\n" });
        }
    }
    assert_eq!(run(&source), expected);
}

#[test]
fn square_residue_survivors_still_require_an_exact_root() {
    // 64 * 4095 is congruent to zero for both sieves but is not a square.
    assert_eq!(
        run(r#"print(bigint_is_perfect_square(bigint("262080")));"#),
        "false\n"
    );
}

#[test]
fn long_nonsquares_are_rejected_before_the_budget_can_fund_a_root() {
    // Low limb passes modulo 64. Since 10^k ≡ 1 mod 9 for every k,
    // 10^300 + 64 ≡ 2 mod 9, and is rejected by the full limb pass.
    let magnitude = format!("1{:0>300}", 64);
    let source = format!("print(bigint_is_perfect_square(bigint(\"{magnitude}\")));");
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 1_000,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_io_and_options(&source, &mut out, &mut err, options).unwrap();
    assert_eq!(out, b"false\n");
    assert!(err.is_empty());
}

#[test]
fn palindrome_stream_matches_text_oracle_across_decimal_limb_boundaries() {
    use std::fmt::Write;

    let mut source = String::new();
    let mut expected = String::new();
    let mut state = 9_u64;
    for half_width in 0..75 {
        let mut head = String::new();
        for i in 0..half_width {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let digit = ((state >> 32) % 10) as u8;
            head.push(char::from(b'0' + if i == 0 { digit.max(1) } else { digit }));
        }
        let tail: String = head.chars().rev().collect();
        for mid in ["", "0", "56", "505"] {
            let text = format!("{head}{mid}{tail}");
            let canonical = text.trim_start_matches('0');
            let canonical = if canonical.is_empty() { "0" } else { canonical };
            for sign in ["", "-"] {
                let positive = sign.is_empty() || canonical == "0";
                let palindrome = positive && canonical.bytes().eq(canonical.bytes().rev());
                writeln!(
                    source,
                    "print(bigint_is_palindrome(bigint(\"{sign}000{canonical}\")));"
                )
                .unwrap();
                writeln!(expected, "{palindrome}").unwrap();
            }
        }
    }
    let mut output = Vec::new();
    scarp::run_with_options(
        &source,
        &mut output,
        ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps: 1_000_000,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(String::from_utf8(output).unwrap(), expected);
}

#[test]
fn palindrome_has_no_magnitude_scratch_and_prepays_each_compared_pair() {
    let head = format!("10{}", "012345678".repeat(499));
    let tail: String = head.chars().rev().collect();
    let palindrome = format!("{head}0{tail}");
    let not_palindrome = format!("{head}0{}2", &tail[..tail.len() - 1]);
    let raw = |input: &str| {
        format!("print(\"pending\"); print(bigint_is_palindrome(bigint(\"{input}\")));")
    };
    let options = |steps| ExecutionOptions {
        max_bigint_bytes: 4 * palindrome.len().div_ceil(9),
        limits: scarp::ExecutionLimits {
            max_steps: steps,
            ..Default::default()
        },
        ..Default::default()
    };
    for (input, steps, expected) in [
        (&palindrome, 14_000, "pending\ntrue\n"),
        (&not_palindrome, 9_100, "pending\nfalse\n"),
    ] {
        let mut output = Vec::new();
        scarp::run_with_options(&raw(input), &mut output, options(steps)).unwrap();
        assert_eq!(String::from_utf8(output).unwrap(), expected);
    }
    let mut output = Vec::new();
    let Err(RunError::Diagnostic(error)) =
        scarp::run_with_options(&raw(&palindrome), &mut output, options(9_100))
    else {
        panic!("must prepay the palindrome scan");
    };
    assert_eq!(error.kind, Kind::ExecutionLimit);
    assert!(output.is_empty());
}

#[test]
fn power_of_two_residue_survivors_are_still_checked_exactly() {
    use std::fmt::Write;
    let mut source = String::new();
    let mut expected = String::new();
    const PERIOD: u128 = (1_u128 << 31) - 1;
    for k in [
        1, 8, 9, 29, 31, 32, 60, 61, 62, 63, 64, 65, 69, 74, 92, 93, 94, 123,
    ] {
        let power = 1_u128 << k;
        for n in [
            power - 1,
            power,
            power + 1,
            power + 2,
            power + PERIOD * 2,
            power + PERIOD * (1 << 20),
        ] {
            writeln!(source, "print(bigint_is_power_of_two(bigint(\"{n}\")));").unwrap();
            writeln!(expected, "{}", n.is_power_of_two()).unwrap();
        }
    }
    for n in ["0", "-1", "-2", "-18446744073709551616"] {
        writeln!(source, "print(bigint_is_power_of_two(bigint(\"{n}\")));").unwrap();
        writeln!(expected, "false").unwrap();
    }
    assert_eq!(run(&source), expected);
}

#[test]
fn power_of_two_residue_screen_rejects_wide_values_with_no_scratch() {
    let numeral = format!("1{}6", "0".repeat(8999));
    let source =
        format!("print(\"pending\"); print(bigint_is_power_of_two(bigint(\"{numeral}\")));");
    let options = ExecutionOptions {
        max_bigint_bytes: 4 * numeral.len().div_ceil(9),
        limits: ExecutionLimits {
            max_steps: 10_200,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut out = Vec::new();
    scarp::run_with_options(&source, &mut out, options).unwrap();
    assert_eq!(String::from_utf8(out).unwrap(), "pending\nfalse\n");
    fails(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 9_500,
                ..options.limits
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
}

#[test]
fn word_inverse_matches_an_exhaustive_small_multiplication_oracle() {
    use std::fmt::Write;
    let mut source = String::new();
    let mut expected = String::new();
    for modulus in 2..=43_i64 {
        for n in -32..=32_i64 {
            if let Some(answer) = (0..modulus).find(|&x| (n * x).rem_euclid(modulus) == 1) {
                writeln!(
                    source,
                    "print(bigint_mod_inverse(bigint(\"{n}\"),bigint(\"{modulus}\")));"
                )
                .unwrap();
                writeln!(expected, "{answer}").unwrap();
            }
        }
    }
    assert_eq!(run(&source), expected);
}

#[test]
fn full_unsigned_word_inverse_avoids_magnitude_scratch_and_preserves_floor_residue() {
    // Independently computed signed inverses at the native-word boundary.
    let canonical = "18446744073709551615";
    assert_eq!(run(&format!(
        "print(bigint_mod_inverse(bigint(\"-18446744073709551616\"),bigint(\"{canonical}\")),bigint_mod_inverse(bigint(\"18446744073709551617\"),bigint(\"{canonical}\")),bigint_mod_inverse(bigint(\"-17\"),bigint(\"18446744073709551616\")));"
    )), "18446744073709551614 9223372036854775808 1085102592571150095\n");
    let magnitude = format!("{}8", "8".repeat(8999));
    let source = format!(
        "print(\"pending\"); print(bigint_mod_inverse(bigint(\"-{magnitude}\"),bigint(\"97\")));"
    );
    let options = ExecutionOptions {
        max_bigint_bytes: 4 * (magnitude.len().div_ceil(9) + 2),
        limits: ExecutionLimits {
            max_steps: 10_200,
            ..Default::default()
        },
        ..Default::default()
    };
    let residue = magnitude
        .bytes()
        .fold(0_i64, |r, digit| (r * 10 + i64::from(digit - b'0')) % 97);
    let inverse = (0..97)
        .find(|n| (-residue * n).rem_euclid(97) == 1)
        .unwrap();
    let mut output = Vec::new();
    scarp::run_with_options(&source, &mut output, options).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        format!("pending\n{inverse}\n")
    );
    fails(
        &source,
        ExecutionOptions {
            max_bigint_bytes: options.max_bigint_bytes - 4,
            ..options
        },
        Kind::BigIntLimit,
    );
    fails(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 9_500,
                ..options.limits
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
}

#[test]
fn next_prime_word_matches_trial_division_and_preserves_unsigned_edge() {
    use std::fmt::Write;
    let mut source = String::new();
    let mut expected = String::new();
    let prime = |n: u64| n > 1 && !(2..).take_while(|&d| d * d <= n).any(|d| n % d == 0);
    for n in (0..=300_u64).chain((209..200_000).step_by(2_947)) {
        let next = (n + 1..).find(|&x| prime(x)).unwrap();
        writeln!(source, "print(bigint_next_prime(bigint(\"{n}\")));").unwrap();
        writeln!(expected, "{next}").unwrap();
    }
    assert_eq!(run(&source), expected);
    assert_eq!(
        run("print(bigint_next_prime(bigint(\"18446744073709551550\")));"),
        "18446744073709551557\n",
    );
    for operand in [
        "18446744073709551557",
        "18446744073709551615",
        "18446744073709551616",
    ] {
        let source =
            format!("print(\"pending\"); print(bigint_next_prime(bigint(\"{operand}\")));");
        fails(
            &source,
            ExecutionOptions {
                limits: ExecutionLimits {
                    max_steps: 30_000,
                    ..Default::default()
                },
                ..Default::default()
            },
            Kind::ExecutionLimit,
        );
    }
}

#[test]
fn next_prime_word_allocates_only_the_result_and_keeps_atomic_quota_errors() {
    let source = "print(\"pending\"); print(bigint_next_prime(bigint(\"18446744073709551550\")));";
    let options = ExecutionOptions {
        max_bigint_bytes: 24,
        ..Default::default()
    };
    let mut output = Vec::new();
    scarp::run_with_options(source, &mut output, options).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "pending\n18446744073709551557\n"
    );
    fails(
        source,
        ExecutionOptions {
            max_bigint_bytes: 23,
            ..options
        },
        Kind::BigIntLimit,
    );
    fails(
        source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 100,
                ..Default::default()
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
    fails(
        "print(\"pending\"); print(bigint_next_prime(bigint(\"997\")));",
        ExecutionOptions {
            max_bigint_digits: 3,
            ..Default::default()
        },
        Kind::BigIntLimit,
    );
}

#[test]
fn reversed_decimal_groups_match_text_oracle_with_signs_and_sparse_boundaries() {
    use std::fmt::Write;
    let mut source = String::new();
    let mut expected = String::new();
    let mut state = 25_u64;
    for width in 1..=52 {
        let mut prefix = String::new();
        for i in 0..width {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let digit = ((state >> 32) % 10) as u8;
            prefix.push(char::from(b'0' + if i == 0 { digit.max(1) } else { digit }));
        }
        for zeros in [0, 1, 8, 9, 10, 18, 27] {
            let digits = format!("{prefix}{}", "0".repeat(zeros));
            let reversed: String = prefix.chars().rev().collect();
            let reversed = reversed.trim_start_matches('0');
            for sign in ["", "-"] {
                writeln!(source, "print(bigint_reverse(bigint(\"{sign}{digits}\")));").unwrap();
                writeln!(expected, "{sign}{reversed}").unwrap();
            }
        }
    }
    assert_eq!(run(&source), expected);
}

#[test]
fn reversing_wide_decimal_multiples_reserves_only_significant_output_limbs() {
    let digits = format!("2081{}", "0".repeat(8991));
    let source = format!("print(\"pending\"); print(bigint_reverse(bigint(\"-{digits}\")));");
    let options = ExecutionOptions {
        max_bigint_bytes: 4 * (digits.len().div_ceil(9) + 1),
        limits: ExecutionLimits {
            max_steps: 10_200,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut output = Vec::new();
    scarp::run_with_options(&source, &mut output, options).unwrap();
    assert_eq!(output, b"pending\n-1802\n");
    fails(
        &source,
        ExecutionOptions {
            max_bigint_bytes: options.max_bigint_bytes - 4,
            ..options
        },
        Kind::BigIntLimit,
    );
    fails(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 9_500,
                ..options.limits
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
}

#[test]
fn product_tree_word_and_recursive_paths_match_an_independent_u128_oracle() {
    use std::fmt::Write;
    let mut source = String::new();
    let mut expected = String::new();
    for n in 0..=34 {
        let answer = (1..=n).product::<u128>();
        writeln!(source, "print(bigint_factorial({n}));").unwrap();
        writeln!(expected, "{answer}").unwrap();
    }
    for n in [
        255_i64,
        256,
        65535,
        65536,
        65537,
        1 << 30,
        i64::MAX - 1,
        i64::MAX,
    ] {
        let max_count = if n > 1 << 32 { 2 } else { 4 };
        for k in 0..=max_count {
            let answer = (0..k).map(|offset| (n - offset) as u128).product::<u128>();
            writeln!(source, "print(bigint_permutation({n},{k}));").unwrap();
            writeln!(expected, "{answer}").unwrap();
        }
    }
    assert_eq!(run(&source), expected);
}

#[test]
fn product_tree_single_word_leaf_only_charges_materialized_limbs() {
    let source = "print(\"pending\"); print(bigint_factorial(12));";
    let options = ExecutionOptions {
        max_bigint_bytes: 4,
        ..Default::default()
    };
    let mut output = Vec::new();
    scarp::run_with_options(source, &mut output, options).unwrap();
    assert_eq!(output, b"pending\n479001600\n");
    fails(
        source,
        ExecutionOptions {
            max_bigint_bytes: 3,
            ..options
        },
        Kind::BigIntLimit,
    );
    fails(
        source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 10,
                ..Default::default()
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
    fails(
        source,
        ExecutionOptions {
            max_bigint_digits: 8,
            ..options
        },
        Kind::BigIntLimit,
    );
}

#[test]
fn fixed_width_perfect_square_predicate_needs_no_output_limb_allocation() {
    let src =
        r#"print(bigint_is_perfect_square(bigint("340282366920938463426481119284349108225")));"#;
    let options = ExecutionOptions {
        max_bigint_digits: 39,
        max_bigint_bytes: 20,
        ..ExecutionOptions::default()
    };
    let mut output = Vec::new();
    scarp::run_with_options(src, &mut output, options).unwrap();
    assert_eq!(output, b"true\n");

    // Adding lcm(64,4095) preserves both sieve residues but not squareness.
    let survivor =
        r#"print(bigint_is_perfect_square(bigint("340282366920938463426481119284349370305")));"#;
    output.clear();
    scarp::run_with_options(survivor, &mut output, options).unwrap();
    assert_eq!(output, b"false\n");
    let outside =
        r#"print(bigint_is_perfect_square(bigint("340282366920938463463374607431768211456")));"#;
    assert_eq!(run(outside), "true\n");

    let capped = ExecutionOptions {
        max_bigint_bytes: 19,
        ..options
    };
    output.clear();
    assert!(matches!(
        scarp::run_with_options(src, &mut output, capped),
        Err(RunError::Diagnostic(error)) if error.kind == Kind::BigIntLimit
    ));
    assert!(output.is_empty());
}

#[test]
fn next_prime_wide_word_materializes_only_the_result() {
    // Both literals occupy three decimal limbs; the search must not
    // allocate BigInts for rejected candidates between them.
    let source = r#"print(bigint_next_prime(bigint("18446744073709551615")));"#;
    let mut out = Vec::new();
    let options = ExecutionOptions {
        max_bigint_bytes: 24,
        max_bigint_digits: 20,
        ..ExecutionOptions::default()
    };
    scarp::run_with_options(source, &mut out, options).unwrap();
    assert_eq!(out, b"18446744073709551629\n");
    fails(
        r#"print("pending"); print(bigint_next_prime(bigint("18446744073709551615")));"#,
        ExecutionOptions {
            max_bigint_bytes: 23,
            ..options
        },
        Kind::BigIntLimit,
    );
}

#[test]
fn next_prime_wide_word_checks_wheel_wrap_and_proof_limit() {
    // Exhaust all residues of a block (and continue into the next).
    const PRIME: u128 = 3_317_044_064_679_887_385_961_753;
    let start = PRIME - 44;
    for input in start..PRIME {
        // The nearest smaller prime is 3317044064679887385961657.
        let source = format!(r#"print(bigint_next_prime(bigint("{input}")));"#);
        let mut out = Vec::new();
        let options = ExecutionOptions {
            max_bigint_bytes: 24,
            max_bigint_digits: 25,
            ..ExecutionOptions::default()
        };
        scarp::run_with_options(&source, &mut out, options).unwrap();
        assert_eq!(out, format!("{PRIME}\n").as_bytes(), "{input}");
    }

    // The next prime lies beyond the deterministic witness bound. The
    // scan must fall back to exact proof and honor the configured quota.
    fails(
        r#"print("pending"); print(bigint_next_prime(bigint("3317044064679887385961813")));"#,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 500_000,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
        Kind::ExecutionLimit,
    );
}
