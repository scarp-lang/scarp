use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};

fn run(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

fn fails(source: &str, options: ExecutionOptions, expected: Kind) {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap_err()
    else {
        panic!("expected diagnostic");
    };
    assert_eq!(error.kind, expected);
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert!(out.is_empty() && err.is_empty());
}

#[test]
fn decimal_inspection_uses_magnitude_and_canonical_zero() {
    assert_eq!(
        run(r#"
            bind n=bigint("-000123450000000000000000");
            print(bigint_digits(n),bigint_digit_sum(n),bigint_trailing_zeros(n));
            print(bigint_digits(bigint("-000")),bigint_digit_sum(bigint("0")));
            print(bigint_log2(bigint("-1024")),bigint_log2(bigint("1023")));
        "#),
        "21 15 16\n1 0\n10 9\n"
    );
}

#[test]
fn signed_predicates_and_parity() {
    assert_eq!(
        run(r#"
            bind a=bigint("-123456789012345678901");
            bind b=bigint("42");
            bind z=bigint("-0");
            print(bigint_sign(a),bigint_sign(b),bigint_sign(z));
            print(bigint_is_odd(a),bigint_is_even(b),bigint_is_even(z));
            print(bigint_is_positive(b),bigint_is_negative(a),bigint_is_zero(z));
            print(bigint_is_odd(z),bigint_is_positive(z),bigint_is_negative(z));
        "#),
        "-1 1 0\ntrue true true\ntrue true true\nfalse false false\n"
    );
}

#[test]
fn factorial_exact_known_values() {
    assert_eq!(
        run("print(bigint_factorial(0),bigint_factorial(1),bigint_factorial(10));"),
        "1 1 3628800\n"
    );
    assert_eq!(
        run("print(bigint_factorial(100));"),
        "93326215443944152681699238856266700490715968264381621468592963895217599993229915608941463976156518286253697920827223758251185210916864000000000000000000000000\n"
    );
}

#[test]
fn roots_floor_and_degree_boundaries() {
    assert_eq!(
        run(r#"
            print(bigint_root(bigint("0"),7),bigint_root(bigint("1"),99));
            print(bigint_root(bigint("7"),3),bigint_root(bigint("8"),3),bigint_root(bigint("9"),3));
            print(bigint_root(bigint("999999"),3),bigint_root(bigint("1000000"),3));
            print(bigint_root(bigint("123456789"),1),bigint_root(bigint("16"),2));
            print(bigint_root(bigint("100000000000000000000"),9223372036854775807));
            print(bigint_root(bigint_pow(bigint("10"),100),4));
        "#),
        "0 1\n1 2 2\n99 100\n123456789 4\n1\n10000000000000000000000000\n"
    );
}

#[test]
fn large_roots_agree_with_checked_integer_oracle() {
    fn reference(n: u128, degree: u32) -> u128 {
        let (mut lo, mut hi) = (0_u128, n);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if mid.checked_pow(degree).is_some_and(|power| power <= n) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    let mut source = String::new();
    let mut expected = String::new();
    for degree in 3..=9 {
        let pivot = 10_u128.pow(30_u32.div_ceil(degree));
        let power = pivot.pow(degree);
        for n in [
            10_u128.pow(29) - 1,
            10_u128.pow(29),
            power - 1,
            power,
            power + 1,
            u128::MAX,
        ] {
            source.push_str(&format!("print(bigint_root(bigint(\"{n}\"),{degree}));\n"));
            expected.push_str(&format!("{}\n", reference(n, degree)));
        }
    }
    assert_eq!(run(&source), expected);
}

#[test]
fn large_cube_root_under_tight_work_and_digit_quotas() {
    let input = "9".repeat(300);
    // The cube root of 10^300 - 1 lies strictly between 10^100 - 1 and 10^100.
    let source = format!("print(bigint_root(bigint(\"{input}\"),3));");
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 50_000,
            ..ExecutionLimits::default()
        },
        max_bigint_digits: input.len(),
        ..ExecutionOptions::default()
    };
    let mut output = Vec::new();
    scarp::run_with_options(&source, &mut output, options).unwrap();
    assert_eq!(output, format!("{}\n", "9".repeat(100)).into_bytes());
    assert!(scarp::check_with_options(&source, options).is_ok());
    fails(
        &format!("print(\"pending\"); {source}"),
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 1_000,
                ..options.limits
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
}

/// Independent grade-school decimal multiplication, deliberately not Scarp
/// BigInt. Digits are stored little-endian so carries are easy to audit.
fn decimal_product(left: &[u8], right: &[u8]) -> Vec<u8> {
    let mut accum = vec![0_u32; left.len() + right.len()];
    for (i, &a) in left.iter().enumerate() {
        for (j, &b) in right.iter().enumerate() {
            accum[i + j] += u32::from(a) * u32::from(b);
        }
    }
    for i in 0..accum.len() - 1 {
        let carry = accum[i] / 10;
        accum[i] %= 10;
        accum[i + 1] += carry;
    }
    while accum.len() > 1 && accum.last() == Some(&0) {
        accum.pop();
    }
    accum.into_iter().map(|digit| digit as u8).collect()
}

fn decimal_text(digits: &[u8]) -> String {
    digits
        .iter()
        .rev()
        .map(|digit| char::from(b'0' + digit))
        .collect()
}

fn decimal_predecessor(mut digits: Vec<u8>) -> Vec<u8> {
    for digit in &mut digits {
        if *digit > 0 {
            *digit -= 1;
            break;
        }
        *digit = 9;
    }
    while digits.len() > 1 && digits.last() == Some(&0) {
        digits.pop();
    }
    digits
}

fn decimal_successor(mut digits: Vec<u8>) -> Vec<u8> {
    for digit in &mut digits {
        if *digit < 9 {
            *digit += 1;
            return digits;
        }
        *digit = 0;
    }
    digits.push(1);
    digits
}

#[test]
fn newton_roots_bracket_large_perfect_powers_at_limb_boundaries() {
    // These inputs extend beyond u128 and cross Scarp's nine-decimal-digit
    // limb boundaries. The expected floor follows from r^k ± 1, not from
    // Scarp's multiplication, exponentiation, or root implementation.
    for degree in 3..=8 {
        for digits in [10, 18, 28] {
            let mut varied: Vec<u8> = (0..digits).map(|i| ((i * 7 + 3) % 10) as u8).collect();
            *varied.last_mut().unwrap() = 8;
            let mut boundary = vec![0; digits];
            *boundary.last_mut().unwrap() = 1;
            for root in [vec![9; digits], varied, boundary] {
                let mut power = vec![1];
                for _ in 0..degree {
                    power = decimal_product(&power, &root);
                }
                let previous = decimal_predecessor(power.clone());
                let next = decimal_successor(power.clone());
                for (n, expected) in [
                    (previous, decimal_predecessor(root.clone())),
                    (power, root.clone()),
                    (next, root.clone()),
                ] {
                    let source = format!(
                        "print(bigint_root(bigint(\"{}\"),{degree}));",
                        decimal_text(&n)
                    );
                    let options = ExecutionOptions {
                        max_bigint_digits: n.len(),
                        limits: ExecutionLimits {
                            max_steps: 2_000_000,
                            ..ExecutionLimits::default()
                        },
                        ..ExecutionOptions::default()
                    };
                    let mut output = Vec::new();
                    scarp::run_with_options(&source, &mut output, options).unwrap();
                    assert_eq!(
                        output,
                        format!("{}\n", decimal_text(&expected)).into_bytes(),
                        "degree={degree}, input={}",
                        decimal_text(&n)
                    );
                }
            }
        }
    }
}

#[test]
fn deterministic_primality_covers_signed_values_and_unsigned_64_bit_boundary() {
    assert_eq!(
        run(r#"
            print(bigint_is_prime(bigint("-7")),bigint_is_prime(bigint("0")),bigint_is_prime(bigint("1")));
            print(bigint_is_prime(bigint("2")),bigint_is_prime(bigint("97")),bigint_is_prime(bigint("100")));
            print(bigint_is_prime(bigint("341550071728321")),bigint_is_prime(bigint("3825123056546413051")));
            print(bigint_is_prime(bigint("18446744073709551557")),bigint_is_prime(bigint("18446744073709551615")));
        "#),
        "false false false\ntrue true false\nfalse false\ntrue false\n"
    );
}

#[test]
fn large_probable_prime_screen_is_explicitly_distinct_from_proof() {
    let source = r#"
        print(bigint_is_probable_prime(bigint("618970019642690137449562111")));
        print(bigint_is_prime(bigint("18446744073709551617")));
        print(bigint_is_probable_prime(bigint("18446744073709551618")));
    "#;
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 10_000_000,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    let mut out = Vec::new();
    scarp::run_with_options(source, &mut out, options).unwrap();
    assert_eq!(out, b"true\nfalse\nfalse\n");
}

#[test]
fn domain_and_resource_errors_remain_atomic() {
    for expression in [
        "bigint_factorial(-1)",
        "bigint_root(bigint(\"8\"),0)",
        "bigint_root(bigint(\"-8\"),3)",
        "bigint_log2(bigint(\"0\"))",
        "bigint_trailing_zeros(bigint(\"0\"))",
    ] {
        fails(
            &format!("print(\"pending\"); print({expression});"),
            ExecutionOptions::default(),
            Kind::NumericDomain,
        );
    }
    fails(
        "print(\"pending\"); print(bigint_factorial(100));",
        ExecutionOptions {
            max_bigint_digits: 100,
            ..ExecutionOptions::default()
        },
        Kind::BigIntLimit,
    );
    fails(
        "print(\"pending\"); print(bigint_is_prime(bigint(\"18446744073709551557\")));",
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 100,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
        Kind::ExecutionLimit,
    );
    for invalid in [
        "bigint_digits(123)",
        "bigint_factorial(bigint(\"10\"))",
        "bigint_root(bigint(\"10\"),2.0)",
        "bigint_is_prime(\"97\")",
    ] {
        assert!(scarp::compile(&format!("print({invalid});")).is_err());
    }
}

#[test]
fn new_builtins_work_as_typed_pure_callables() {
    assert_eq!(
        run(r#"
            pure funcra measure(n: bigint) -> integer {
                return bigint_digits(n);
            }
            print(measure(bigint("999999")),bigint_is_prime(bigint("7")));
        "#),
        "6 true\n"
    );
}

#[test]
fn digit_count_does_not_materialize_decimal_text() {
    let source = r#"
        bind n = bigint_pow(bigint("10"), 99999);
        print(bigint_digits(n),bigint_is_even(n),bigint_sign(n));
    "#;
    let options = ExecutionOptions {
        max_bigint_digits: 100_000,
        max_text_bytes: 16,
        ..ExecutionOptions::default()
    };
    let mut out = Vec::new();
    scarp::run_with_options(source, &mut out, options).unwrap();
    assert_eq!(out, b"100000 true 1\n");
}
