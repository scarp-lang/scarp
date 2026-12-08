use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

fn run(source: &str) -> String {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    String::from_utf8(output).unwrap()
}

fn diagnostic(source: &str, options: ExecutionOptions, kind: Kind) {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut stdout, &mut stderr, options).unwrap_err()
    else {
        panic!("expected typed diagnostic")
    };
    assert_eq!(error.kind, kind);
    assert!(
        stdout.is_empty() && stderr.is_empty(),
        "output must be atomic"
    );
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
}

#[test]
fn modular_exponentiation_matches_independent_python_oracles() {
    assert_eq!(
        run("print(bigint_pow_mod(bigint(\"2\"),1000,bigint(\"1009\")),bigint_pow_mod(bigint(\"-2\"),11,bigint(\"7\")),bigint_pow_mod(bigint(\"-5\"),3,bigint(\"13\")));"),
        "942 3 5\n",
    );
    assert_eq!(
        run("print(bigint_pow_mod(bigint(\"0\"),0,bigint(\"13\")),bigint_pow_mod(bigint(\"0\"),0,bigint(\"1\")),bigint_pow_mod(bigint(\"0\"),12,bigint(\"13\")));"),
        "1 0 0\n",
    );
    assert_eq!(
        run("print(bigint_pow_mod(bigint(\"123456789012345678901234567890\"),12345,bigint(\"9999999967\")));"),
        "421180610\n",
    );
    // pow(2, 1000) is intentionally never materialized to calculate the residue.
    assert_eq!(
        run("bind m=bigint(\"97\"); bind x=bigint_pow_mod(bigint(\"2\"),1000,m); print(x>=bigint(\"0\"),x<m);"),
        "true true\n",
    );
}

#[test]
fn modular_exponentiation_handles_modulus_one_and_zero_exponent() {
    assert_eq!(
        run("print(bigint_pow_mod(bigint(\"-999999999999999\"),0,bigint(\"3\")),bigint_pow_mod(bigint(\"123456789\"),0,bigint(\"1\")));"),
        "1 0\n",
    );
    assert_eq!(
        run("print(bigint_pow_mod(bigint(\"2\"),9223372036854775807,bigint(\"1\")));"),
        "0\n",
    );
}

#[test]
fn modular_exponentiation_rejects_invalid_domains_and_types() {
    for expression in [
        "bigint_pow_mod(bigint(\"2\"),-1,bigint(\"7\"))",
        "bigint_pow_mod(bigint(\"2\"),2,bigint(\"0\"))",
        "bigint_pow_mod(bigint(\"2\"),2,bigint(\"-7\"))",
    ] {
        diagnostic(
            &format!("print(\"pending\"); print({expression});"),
            ExecutionOptions::default(),
            Kind::NumericDomain,
        );
    }
    for expression in [
        "bigint_pow_mod(2,2,bigint(\"7\"))",
        "bigint_pow_mod(bigint(\"2\"),2.0,bigint(\"7\"))",
        "bigint_pow_mod(bigint(\"2\"),2,7)",
    ] {
        assert!(scarp::compile(&format!("print({expression});")).is_err());
    }
}

#[test]
fn intermediate_product_and_shared_work_limits_cannot_be_bypassed() {
    assert_eq!(
        run("print(bigint_pow_mod(bigint(\"998\"),2,bigint(\"999\")));"),
        "1\n",
    );
    // Although the final residue needs only one digit, the first square is a
    // six-digit exact BigInt, which correctly exceeds this 3-digit cap.
    diagnostic(
        "print(\"pending\"); print(bigint_pow_mod(bigint(\"998\"),2,bigint(\"999\")));",
        ExecutionOptions {
            max_bigint_digits: 3,
            ..ExecutionOptions::default()
        },
        Kind::BigIntLimit,
    );
    diagnostic(
        "print(\"pending\"); print(bigint_pow_mod(bigint(\"2\"),1000,bigint(\"1009\")));",
        ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps: 30,
                ..scarp::ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
        Kind::ExecutionLimit,
    );
}

#[test]
fn modular_arithmetic_remains_exact_under_functions_and_signs() {
    assert_eq!(
        run("pure funcra mod_power(base:bigint, exponent:integer, modulus:bigint)->bigint { return bigint_pow_mod(base,exponent,modulus); } print(mod_power(bigint(\"-2\"),3,bigint(\"5\")));"),
        "2\n",
    );
}

#[test]
fn word_residues_agree_with_left_to_right_power_at_radix_boundaries() {
    // Independent left-to-right binary algorithm (the runtime's core walks
    // right-to-left). Cover signed input reduction separately from products.
    fn oracle(mut base: i128, exponent: u64, modulus: u64) -> u64 {
        base = base.rem_euclid(i128::from(modulus));
        let (base, m) = (base as u128, u128::from(modulus));
        let mut value = 1_u128 % m;
        for shift in (0..64).rev() {
            value = (value * value) % m;
            if (exponent >> shift) & 1 == 1 {
                value = (value * base) % m;
            }
        }
        value as u64
    }

    let moduli = [
        2,
        3,
        999_999_999,
        1_000_000_000,
        1_000_000_001,
        999_999_999_999_999_999,
        1_000_000_000_000_000_000,
        i64::MAX as u64,
        i64::MAX as u64 + 1,
        u64::MAX - 58,
        u64::MAX,
    ];
    let mut source = String::new();
    let mut expected = String::new();
    for m in moduli {
        for a in [0, -9, i128::from(m) - 2, 2 * i128::from(m) + 5, i128::MIN] {
            for e in [0, 1, 2, 1_007, i64::MAX as u64] {
                source.push_str(&format!(
                    "print(bigint_pow_mod(bigint(\"{a}\"),{e},bigint(\"{m}\")));\n"
                ));
                expected.push_str(&format!("{}\n", oracle(a, e, m)));
            }
        }
    }
    assert_eq!(run(&source), expected);
}

#[test]
fn wide_exponents_keep_exact_word_and_multiword_modular_results() {
    // Independent Python pow(base, exponent, modulus) values; exponent spans
    // multiple base-10^9 limbs (including zero limbs), far beyond u128.
    let exponent = "1000000000000000001000000000000000000000000000000000009";
    let expr = |a: &str, m: &str| {
        format!(
            "print(bigint_pow_mod_big(bigint(\"{a}\"),bigint(\"{exponent}\"),bigint(\"{m}\")));\n"
        )
    };
    let source = expr("-89012345678901234567890123456789", "18446744073709551615")
        + &expr("-89012345678901234567890123456789", "18446744073709551616")
        + &expr("18446744073709551613", "18446744073709551557");
    assert_eq!(
        run(&source),
        "1686951117349963441\n13899452961991649035\n4938108392459507530\n"
    );
}

#[test]
fn tight_digit_cap_falls_back_and_still_accepts_small_actual_products() {
    let src = "print(bigint_pow_mod(bigint(\"2\"),4,bigint(\"999\")));";
    let options = ExecutionOptions {
        max_bigint_digits: 3,
        ..ExecutionOptions::default()
    };
    let mut output = Vec::new();
    scarp::run_with_io_and_options(src, &mut output, &mut Vec::new(), options).unwrap();
    assert_eq!(output, b"16\n");
}
