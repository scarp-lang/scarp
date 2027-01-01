use scarp::{diagnostics::DiagnosticKind, ExecutionLimits, ExecutionOptions, RunError};

const BASE: u128 = 1_000_000_000;

fn script(left: u128, divisor: u128, a_sign: &str, d_sign: &str) -> String {
    format!(
        "bind n=bigint(\"{a_sign}{left}\"); bind d=bigint(\"{d_sign}{divisor}\");          bind p=bigint_divmod(n,d); print(p[0],p[1],n/d,n%d);"
    )
}

fn signed(value: u128, negative: bool) -> String {
    if negative && value != 0 {
        format!("-{value}")
    } else {
        value.to_string()
    }
}

fn expected(n: u128, d: u128, left_negative: bool, right_negative: bool) -> String {
    let q = signed(n / d, left_negative != right_negative);
    let r = signed(n % d, left_negative);
    format!("{q} {r} {q} {r}\n")
}

fn execute(source: &str, options: ExecutionOptions) -> Result<String, RunError> {
    let mut out = Vec::new();
    scarp::run_with_options(source, &mut out, options)?;
    Ok(String::from_utf8(out).unwrap())
}

#[test]
fn unnormalized_divisor_prefix_guesses_on_both_sides_of_an_exact_product() {
    let divisor = BASE * BASE + BASE - 1;
    // For these neighbors the leading pair of the divisor is [1, 0].
    // The prefix predicts a candidate of 5 for both. The low-limb trial
    // comparison must distinguish the exact product from one less than it.
    let lower = divisor * 5 - 1;
    let upper = divisor * 5;
    for (left, answer) in [(lower, (4, divisor - 1)), (upper, (5, 0))] {
        assert_eq!(
            execute(&script(left, divisor, "", ""), ExecutionOptions::default()).unwrap(),
            format!("{} {} {} {}\n", answer.0, answer.1, answer.0, answer.1)
        );
    }
}

#[test]
fn internal_zero_digits_and_maximum_digits_keep_the_position() {
    for divisor in [BASE, BASE + 7, BASE * BASE + 1, BASE * BASE - 1] {
        for quotient in [BASE * BASE + 1, BASE * BASE + BASE - 1, BASE * BASE - 1, 1] {
            for remainder in [0, 1, divisor - 1] {
                let left = divisor * quotient + remainder;
                let source = script(left, divisor, "", "");
                assert_eq!(
                    execute(&source, ExecutionOptions::default()).unwrap(),
                    expected(left, divisor, false, false)
                );
            }
        }
    }
}

#[test]
fn multi_limb_division_matches_an_independent_wide_integer_oracle() {
    let mut state = 1216531_u128;
    let mut next = || {
        state = state.wrapping_mul(1471232483111134181).wrapping_add(37);
        state >> 21
    };
    for i in 0..144 {
        let n = next();
        let mut d = next() % (BASE * BASE * BASE);
        if i % 3 == 0 {
            d /= BASE;
        }
        d = d.max(BASE);
        let left_negative = i % 2 == 0;
        let right_negative = i % 4 < 2;
        let source = script(
            n,
            d,
            if left_negative { "-" } else { "" },
            if right_negative { "-" } else { "" },
        );
        assert_eq!(
            execute(&source, ExecutionOptions::default()).unwrap(),
            expected(n, d, left_negative, right_negative)
        );
    }
}

#[test]
fn fixed_work_allowance_is_bounded_and_errors_remain_atomic() {
    let divisor = "123456789".repeat(20);
    let n = format!("{divisor}{}", "000000000".repeat(30));
    let source = format!(
        "print(\"buffered\"); print(bigint_divmod(bigint(\"{n}\"),bigint(\"{divisor}\")));"
    );
    let limits = ExecutionLimits {
        max_steps: 13_000,
        ..ExecutionLimits::default()
    };
    let options = ExecutionOptions {
        limits,
        ..ExecutionOptions::default()
    };
    assert_eq!(
        execute(&source, options).unwrap(),
        format!("buffered\n(1{}, 0)\n", "0".repeat(270))
    );
    let too_low = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 200,
            ..limits
        },
        ..options
    };
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(&source, &mut out, &mut err, too_low).unwrap_err()
    else {
        panic!("expected resource error");
    };
    assert_eq!(error.kind, DiagnosticKind::ExecutionLimit);
    assert_eq!(
        scarp::check_with_options(&source, too_low).unwrap_err(),
        error
    );
    assert!(out.is_empty() && err.is_empty());
}

#[test]
fn shifted_limb_division_matches_wide_integer_oracle_for_all_signs() {
    for shift in 1..=3 {
        for digit in [1, 7, 999_999_937, 999_999_999] {
            let unit = BASE.pow(shift);
            let d = digit * unit;
            for (q, r) in [(0, d - 1), (1, 0), (1, 1), (1, d - 1), (2, unit - 1)] {
                let n = d * q + r;
                for (left_negative, right_negative) in
                    [(false, false), (false, true), (true, false), (true, true)]
                {
                    assert_eq!(
                        execute(
                            &script(
                                n,
                                d,
                                if left_negative { "-" } else { "" },
                                if right_negative { "-" } else { "" },
                            ),
                            ExecutionOptions::default(),
                        )
                        .unwrap(),
                        expected(n, d, left_negative, right_negative),
                    );
                }
            }
        }
    }
}

#[test]
fn zero_endpoints_do_not_misclassify_a_divisor_with_an_interior_limb() {
    let divisor = BASE.pow(3) * 7 + BASE * 3;
    let dividend = divisor * 17 + 222;
    assert_eq!(
        execute(
            &script(dividend, divisor, "", ""),
            ExecutionOptions::default(),
        )
        .unwrap(),
        expected(dividend, divisor, false, false),
    );
}

#[test]
fn shifted_limb_division_obeys_small_work_and_output_allocation_caps() {
    let divisor = format!("7{}", "0".repeat(1800));
    let dividend = format!("7{}314159", "0".repeat(4094));
    let quotient = format!("1{}", "0".repeat(2300));
    let mut options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 15_000,
            ..ExecutionLimits::default()
        },
        max_bigint_bytes: 4 * (456 + 201 + 256 + 1),
        ..ExecutionOptions::default()
    };
    let operands = format!("bind a=bigint(\"{dividend}\"); bind d=bigint(\"{divisor}\");");
    assert_eq!(
        execute(&format!("{operands} print(bigint_divmod(a,d));"), options).unwrap(),
        format!("({quotient}, 314159)\n"),
    );
    options.max_bigint_bytes -= 4;
    assert_eq!(
        execute(&format!("{operands} print(a/d);"), options).unwrap(),
        format!("{quotient}\n"),
    );
    let source = format!("{operands} print(\"pending\"); print(bigint_divmod(a,d));");
    let mut stdout = Vec::new();
    let RunError::Diagnostic(error) =
        scarp::run_with_options(&source, &mut stdout, options).unwrap_err()
    else {
        panic!("expected output allocation limit");
    };
    assert_eq!(error.kind, DiagnosticKind::BigIntLimit);
    assert!(stdout.is_empty());
    options.max_bigint_bytes = 4 * (456 + 201 + 1);
    assert_eq!(
        execute(&format!("{operands} print(a%d);"), options).unwrap(),
        "314159\n",
    );
}

#[test]
fn dense_word_division_matches_u128_across_unsigned_cutoff_and_signs() {
    let mut state = 957_229_u128;
    for i in 0..192 {
        state = state.wrapping_mul(1278489267150997231).wrapping_add(101);
        let n = state;
        let d = match i % 6 {
            0 => u128::from(u64::MAX) - 1,
            1 => u128::from(u64::MAX),
            2 => u128::from(u64::MAX) + 1,
            3 => u128::from(u64::MAX) + 2,
            4 => 1_000_000_123 + state % 1_000_000_000,
            _ => 1_000_000_000_000_000_035 + state % 1_000_000_000,
        };
        let left_negative = i & 1 != 0;
        let right_negative = i & 2 != 0;
        assert_eq!(
            execute(
                &script(
                    n,
                    d,
                    if left_negative { "-" } else { "" },
                    if right_negative { "-" } else { "" }
                ),
                ExecutionOptions::default(),
            )
            .unwrap(),
            expected(n, d, left_negative, right_negative),
        );
    }
}

#[test]
fn dense_word_remainder_uses_only_input_and_output_limb_storage() {
    let divisor = u64::MAX;
    let dividend = "928163725".repeat(1000);
    // Independent decimal-digit remainder recurrence, not base-10^9 limb division.
    let residue = dividend.bytes().fold(0_u128, |r, digit| {
        (10 * r + u128::from(digit - b'0')) % u128::from(divisor)
    });
    let source =
        format!("print(\"pending\"); print(bigint(\"-{dividend}\") % bigint(\"{divisor}\"));");
    let options = ExecutionOptions {
        max_bigint_bytes: 4 * (1000 + 3 + residue.to_string().len().div_ceil(9)),
        limits: ExecutionLimits {
            max_steps: 12_500,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(
        execute(&source, options).unwrap(),
        format!("pending\n-{residue}\n")
    );
    for (test, kind) in [
        (
            ExecutionOptions {
                max_bigint_bytes: options.max_bigint_bytes - 4,
                ..options
            },
            DiagnosticKind::BigIntLimit,
        ),
        (
            ExecutionOptions {
                limits: ExecutionLimits {
                    max_steps: 11_000,
                    ..options.limits
                },
                ..options
            },
            DiagnosticKind::ExecutionLimit,
        ),
    ] {
        let mut stdout = Vec::new();
        let Err(RunError::Diagnostic(error)) = scarp::run_with_options(&source, &mut stdout, test)
        else {
            panic!("expected a prepaid resource error");
        };
        assert_eq!(error.kind, kind);
        assert!(stdout.is_empty());
        assert_eq!(scarp::check_with_options(&source, test).unwrap_err(), error);
    }
}
