use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write;

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut output = Vec::new();
    scarp::run_with_options(source, &mut output, options).unwrap();
    String::from_utf8(output).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: Kind) -> scarp::diagnostics::Diagnostic {
    let mut output = Vec::new();
    let RunError::Diagnostic(error) =
        scarp::run_with_options(source, &mut output, options).unwrap_err()
    else {
        panic!("expected a language diagnostic");
    };
    assert_eq!(error.kind, kind);
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert!(output.is_empty());
    error
}

// Independent small reference: explicitly factor n and enumerate all
// quadratic residues modulo each prime factor (no reciprocity or halving).
fn by_factors_and_squares(a: i64, mut n: i64) -> i64 {
    let mut result = 1;
    let mut p = 3;
    while n > 1 {
        if n % p != 0 {
            p += 2;
            continue;
        }
        let residue = a.rem_euclid(p);
        let symbol = if residue == 0 {
            0
        } else if (1..p).any(|x| x * x % p == residue) {
            1
        } else {
            -1
        };
        while n % p == 0 {
            result *= symbol;
            n /= p;
        }
    }
    result
}

#[test]
fn jacobi_matches_factorization_and_square_enumeration() {
    for denominators in (1_i64..100).step_by(2).collect::<Vec<_>>().chunks(10) {
        let mut source = String::new();
        let mut expected = String::new();
        for &n in denominators {
            for a in -32_i64..=32 {
                writeln!(
                    source,
                    "print(bigint_jacobi(bigint(\"{a}\"), bigint(\"{n}\")));"
                )
                .unwrap();
                writeln!(expected, "{}", by_factors_and_squares(a, n)).unwrap();
            }
        }
        assert_eq!(run(&source, ExecutionOptions::default()), expected);
    }
}

#[test]
fn jacobi_handles_shared_operands_wide_even_parts_and_exact_output_type() {
    let source = r#"
        pure funcra sign(a: bigint, n: bigint) -> integer { return bigint_jacobi(a,n); }
        bind n = bigint("170141183460469231731687303715884105727");
        bind a = bigint("536870912000000000000000000000000000");
        print(sign(a,n), sign(-a,n), sign(n,n));
        print(a == bigint("536870912000000000000000000000000000"));
        bind two_power = bigint_pow(bigint("2"), 800);
        bind even = two_power * bigint("5");
        bind modulus = two_power * bigint("6") + bigint("7");
        print(sign(even,modulus), sign(even,bigint("1")));
        print(even == two_power * bigint("5"));
    "#;
    assert_eq!(
        run(source, ExecutionOptions::default()),
        "-1 1 0\ntrue\n-1 1\ntrue\n"
    );
}

#[test]
fn jacobi_invalid_denominators_report_argument_spans_without_output() {
    for denominator in ["0", "-11", "6", "1000000000000000000000000000000000000000"] {
        let argument = format!("bigint(\"{denominator}\")");
        let source =
            format!("print(\"pending\"); print(bigint_jacobi(bigint(\"2\"), {argument}));");
        let error = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(&source[error.span.start..error.span.end], argument);
    }
    for call in [
        "bigint_jacobi(bigint(\"1\"))",
        "bigint_jacobi(bigint(\"1\"),3)",
    ] {
        assert!(scarp::compile(&format!("print({call});")).is_err());
    }
}

#[test]
fn jacobi_charges_repeated_halving_and_stops_atomically() {
    let source = r#"print("pending"); print(bigint_jacobi(bigint("79228162514264337593543950336"),bigint("100000000000000000000000000000000003")));"#;
    let limits = |max_steps| ExecutionOptions {
        limits: ExecutionLimits {
            max_steps,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    reject(source, limits(60), Kind::ExecutionLimit);
    assert_eq!(run(source, limits(1_000)), "pending\n1\n");
}

// Construct exact literals independently of the compiler's multiplication
// and power routines, with ordinary base-ten schoolbook carry.
fn decimal_powers_of(factors: &[(u32, usize)]) -> String {
    let mut digits = vec![1_u32];
    for &(base, exponent) in factors {
        for _ in 0..exponent {
            let mut carry = 0;
            for digit in &mut digits {
                carry += *digit * base;
                *digit = carry % 10;
                carry /= 10;
            }
            while carry > 0 {
                digits.push(carry % 10);
                carry /= 10;
            }
        }
    }
    digits
        .iter()
        .rev()
        .map(|d| char::from(b'0' + *d as u8))
        .collect()
}

// Since the denominator is given as prime powers, enumerate quadratic
// residues of the small primes instead of stripping powers or recursing.
fn factored_power_symbol(exponent: usize, coefficient: i64, factors: &[(i64, usize)]) -> i64 {
    let mut symbol = 1;
    for &(p, count) in factors {
        let residue = (0..exponent).fold(coefficient.rem_euclid(p), |a, _| a * 2 % p);
        if residue == 0 {
            return 0;
        }
        if count & 1 == 1 && !(1..p).any(|x| x * x % p == residue) {
            symbol = -symbol;
        }
    }
    symbol
}

#[test]
fn jacobi_exact_at_probe_boundaries_and_for_composite_denominators() {
    let mut source = String::new();
    let mut expected = String::new();
    for factors in [&[(3, 91), (5, 93)][..], &[(3, 92), (7, 77)]] {
        let n = decimal_powers_of(factors);
        let oracle: Vec<_> = factors.iter().map(|&(p, e)| (i64::from(p), e)).collect();
        for exponent in [
            0, 8, 9, 10, 17, 18, 19, 26, 27, 28, 33, 34, 35, 67, 68, 69, 100, 136, 250,
        ] {
            for coefficient in [1, 3, 11] {
                let a = decimal_powers_of(&[(2, exponent), (coefficient, 1)]);
                writeln!(
                    source,
                    "print(bigint_jacobi(bigint(\"{a}\"), bigint(\"{n}\")));"
                )
                .unwrap();
                writeln!(
                    expected,
                    "{}",
                    factored_power_symbol(exponent, i64::from(coefficient), &oracle)
                )
                .unwrap();
            }
        }
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn jacobi_strips_wide_two_power_within_bounded_work() {
    let a = decimal_powers_of(&[(2, 4097)]);
    let n = decimal_powers_of(&[(3, 3001)]);
    let source =
        format!("print(\"pending\"); print(bigint_jacobi(bigint(\"{a}\"), bigint(\"{n}\")));");
    let expected = factored_power_symbol(4097, 1, &[(3, 3001)]);
    let limits = |max_steps| ExecutionOptions {
        limits: ExecutionLimits {
            max_steps,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    // The old nine-bit passes exhausted this cap. More aggressive
    // halving still cannot bypass a smaller prepaid work budget.
    assert_eq!(
        run(&source, limits(16_000)),
        format!("pending\n{expected}\n")
    );
    reject(&source, limits(8_000), Kind::ExecutionLimit);
}

fn euler_symbol(a: u128, prime: u128) -> i64 {
    let mut base = a % prime;
    if base == 0 {
        return 0;
    }
    let mut exponent = (prime - 1) / 2;
    let mut power = 1;
    while exponent != 0 {
        if exponent & 1 == 1 {
            power = power * base % prime;
        }
        base = base * base % prime;
        exponent >>= 1;
    }
    if power == 1 {
        1
    } else {
        assert_eq!(power, prime - 1);
        -1
    }
}

#[test]
fn jacobi_matches_euler_criterion_across_word_boundary() {
    // Exact factorizations of a semiprime, 2^64-1 and 2^64+1.
    // The last denominator exercises the arbitrary-width fallback.
    for factors in [
        &[4_294_967_291, 4_294_967_279][..],
        &[3, 5, 17, 257, 65_537, 641, 6_700_417],
        &[274_177, 67_280_421_310_721],
    ] {
        let n: u128 = factors.iter().product();
        let mut source = String::new();
        let mut expected = String::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for residue in [0, 1, 2, 3, n - 1, 1_u128 << 63]
            .into_iter()
            .chain(factors.iter().copied())
            .chain((0..64).map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                u128::from(seed) % n
            }))
        {
            // Concatenation constructs n*10^80 + residue without a BigInt
            // dependency; the signed checks exercise reduction before Jacobi.
            for negative in [false, true] {
                let sign = if negative { "-" } else { "" };
                writeln!(
                    source,
                    "print(bigint_jacobi(bigint(\"{sign}{n}{residue:080}\"), bigint(\"{n}\")));"
                )
                .unwrap();
                let r = if negative && residue != 0 {
                    n - residue
                } else {
                    residue
                };
                let symbol: i64 = factors.iter().map(|&p| euler_symbol(r, p)).product();
                writeln!(expected, "{symbol}").unwrap();
            }
        }
        assert_eq!(run(&source, ExecutionOptions::default()), expected);
    }
}

#[test]
fn jacobi_word_needs_no_extra_limbs_after_parsing_and_still_meters_work() {
    let n = u64::MAX;
    let source = format!(
        "print(\"pending\"); print(bigint_jacobi(bigint(\"-{n}{:080}\"), bigint(\"{n}\")));",
        2
    );
    // Only the two input buffers: 100 and 20 decimal digits respectively.
    let options = ExecutionOptions {
        max_bigint_bytes: (100_usize.div_ceil(9) + 20_usize.div_ceil(9)) * 4,
        max_bigint_digits: 100,
        ..ExecutionOptions::default()
    };
    assert_eq!(run(&source, options), "pending\n-1\n");
    reject(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 140,
                ..options.limits
            },
            ..options
        },
        Kind::ExecutionLimit,
    );
}
