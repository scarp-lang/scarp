use scarp::{diagnostics::DiagnosticKind, ExecutionLimits, ExecutionOptions, RunError};

fn execute(source: &str, options: ExecutionOptions) -> String {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap();
    assert!(err.is_empty());
    String::from_utf8(out).unwrap()
}

fn expect_failure(source: &str, options: ExecutionOptions, kind: DiagnosticKind) {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap_err()
    else {
        panic!("expected deterministic budget diagnosis");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert_eq!((out, err), (Vec::new(), Vec::new()));
}

#[test]
fn all_small_binomials_match_additive_pascal_triangle() {
    let mut source = String::new();
    let mut expected = String::new();
    let mut last = vec![1_u128];
    for n in 0..=48 {
        for (k, value) in last.iter().enumerate() {
            source.push_str(&format!("print(bigint_binomial({n},{k}));\n"));
            expected.push_str(&format!("{value}\n"));
        }
        let mut next = vec![1];
        next.extend(last.windows(2).map(|pair| pair[0] + pair[1]));
        next.push(1);
        last = next;
    }
    assert_eq!(execute(&source, ExecutionOptions::default()), expected);
}

#[test]
fn full_width_n_fits_bigger_than_a_scalar_limb() {
    let n = i64::MAX as u128;
    let source = format!(
        "print(bigint_binomial({n},0),bigint_binomial({n},1));          print(bigint_binomial({n},2),bigint_binomial({n},{}));",
        n - 2,
    );
    let c2 = n * ((n - 1) / 2);
    assert_eq!(
        execute(&source, ExecutionOptions::default()),
        format!("1 {n}\n{c2} {c2}\n")
    );
}

#[test]
fn cancellation_keeps_the_true_digit_boundary() {
    // C(100,50) fits 30 digits even though multiplying before exact
    // division would temporarily require more than 30.
    let source = "print(\"pending\"); print(bigint_binomial(100,50));";
    let fits = ExecutionOptions {
        max_bigint_digits: 30,
        ..ExecutionOptions::default()
    };
    assert_eq!(
        execute(source, fits),
        "pending\n100891344545564193334812497256\n"
    );
    expect_failure(
        source,
        ExecutionOptions {
            max_bigint_digits: 29,
            ..fits
        },
        DiagnosticKind::BigIntLimit,
    );
}

#[test]
fn huge_selection_stops_at_digit_preflight_under_a_tight_work_budget() {
    let source =
        "print(\"pending\"); print(bigint_binomial(9223372036854775807,4611686018427387903));";
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 40,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    expect_failure(source, options, DiagnosticKind::BigIntLimit);
}

#[test]
fn dense_result_can_use_a_small_scratch_budget() {
    let source = "print(\"pending\"); print(bigint_digits(bigint_binomial(512,256)));";
    // Compare storage budgets on the same computations, not host RSS.
    // Output and conversion have their own limits.
    let options = ExecutionOptions {
        max_bigint_bytes: 600,
        ..ExecutionOptions::default()
    };
    assert_eq!(execute(source, options), "pending\n153\n");
    expect_failure(
        source,
        ExecutionOptions {
            max_bigint_bytes: 4,
            ..options
        },
        DiagnosticKind::BigIntLimit,
    );
}

// Decimal digit recurrence: independent of the compiler's prime sieve
// and decimal limb groups.
fn decimal_binomial(n: u32, k: u32) -> String {
    let k = k.min(n - k);
    let mut digits = vec![1_u32];
    for i in 1..=k {
        let mut carry = 0;
        for digit in &mut digits {
            carry += *digit * (n - k + i);
            *digit = carry % 10;
            carry /= 10;
        }
        while carry != 0 {
            digits.push(carry % 10);
            carry /= 10;
        }
        let mut rem = 0;
        for digit in digits.iter_mut().rev() {
            let column = rem * 10 + *digit;
            *digit = column / i;
            rem = column % i;
        }
        assert_eq!(rem, 0);
        while digits.last() == Some(&0) {
            digits.pop();
        }
    }
    digits
        .into_iter()
        .rev()
        .map(|d| char::from(b'0' + d as u8))
        .collect()
}

#[test]
fn bounded_central_prime_factors_match_decimal_recurrence_near_crossover() {
    for (n, k) in [
        (1023, 511),
        (1024, 255),
        (1024, 256),
        (1024, 512),
        (2048, 777),
        (4096, 2048),
        (8192, 4096),
        (8193, 2048),
    ] {
        let exact = decimal_binomial(n, k);
        let source = format!(
            "print(bigint_binomial({n},{k}),bigint_binomial({n},{}));",
            n - k
        );
        let options = ExecutionOptions {
            max_bigint_digits: exact.len(),
            limits: ExecutionLimits {
                max_steps: 20_000_000,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(execute(&source, options), format!("{exact} {exact}\n"));
    }
}

#[test]
fn central_prime_factor_product_prepays_and_obeys_exact_digit_bounds() {
    let exact = decimal_binomial(8192, 4096);
    let source = "print(\"pending\"); print(bigint_binomial(8192,4096));";
    let options = ExecutionOptions {
        max_bigint_digits: exact.len(),
        max_bigint_bytes: 2_200,
        limits: ExecutionLimits {
            max_steps: 450_000,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(execute(source, options), format!("pending\n{exact}\n"));
    expect_failure(
        source,
        ExecutionOptions {
            max_bigint_digits: exact.len() - 1,
            ..options
        },
        DiagnosticKind::BigIntLimit,
    );
    expect_failure(
        source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 9_000,
                ..options.limits
            },
            ..options
        },
        DiagnosticKind::ExecutionLimit,
    );
}
