use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write;

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut stdout = Vec::new();
    scarp::run_with_options(source, &mut stdout, options).unwrap();
    String::from_utf8(stdout).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: Kind) -> scarp::diagnostics::Diagnostic {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let RunError::Diagnostic(diagnostic) =
        scarp::run_with_io_and_options(source, &mut stdout, &mut stderr, options).unwrap_err()
    else {
        panic!("expected a language diagnostic");
    };
    assert_eq!(diagnostic.kind, kind);
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        diagnostic
    );
    assert!(stdout.is_empty() && stderr.is_empty());
    diagnostic
}

fn small_exponent(mut magnitude: u64, factor: u64) -> u64 {
    let mut count = 0;
    while magnitude % factor == 0 {
        magnitude /= factor;
        count += 1;
    }
    count
}

#[test]
fn signed_small_values_agree_with_literal_divisions() {
    for factor in 2..=22 {
        let mut source = String::new();
        let mut expected = String::new();
        for value in -42_i64..=42 {
            if value != 0 {
                writeln!(
                    source,
                    "print(bigint_factor_valuation(bigint(\"{value}\"), bigint(\"{factor}\")));"
                )
                .unwrap();
                writeln!(expected, "{}", small_exponent(value.unsigned_abs(), factor)).unwrap();
            }
        }
        assert_eq!(run(&source, ExecutionOptions::default()), expected);
    }
}

#[test]
fn wide_blocks_resolve_exponents_around_binary_boundaries() {
    let mut source = String::from(
        r#"
        pure funcra order(x: bigint, y: bigint) -> integer {
            return bigint_factor_valuation(x, y);
        }
        "#,
    );
    let mut expected = String::new();
    for (factor, exponents) in [
        ("2", &[127, 128, 129, 255, 256, 257, 511, 512, 513][..]),
        ("12", &[31, 32, 33, 63, 64, 65][..]),
        ("18446744073709551617", &[1, 2, 3, 7, 8, 9][..]),
        (
            "1000000000000000000000000000000000000007",
            &[1, 2, 3, 5, 8, 9][..],
        ),
    ] {
        for &exponent in exponents {
            // factor+1 is not divisible by factor, for prime and composite factors.
            writeln!(
                source,
                r#"{{
                    bind f = bigint("{factor}");
                    bind power = bigint_pow(f,{exponent});
                    bind signed = -(power * (f + bigint("1")));
                    print(order(signed,f), order(power-bigint("1"),f), signed < power);
                    print(order(f,power+f));
                }}"#
            )
            .unwrap();
            writeln!(expected, "{exponent} 0 true\n0").unwrap();
        }
    }
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 10_000_000,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    assert_eq!(run(&source, options), expected);
}

#[test]
fn decimal_fast_lane_and_word_lane_need_only_operand_storage() {
    let decimal = format!("-123{}", "0".repeat(801));
    let word = "170141183460469231731687303715884105728";
    for (value, factor, expected) in [(decimal.as_str(), "10", "801\n"), (word, "2", "127\n")] {
        let source =
            format!(r#"print(bigint_factor_valuation(bigint("{value}"), bigint("{factor}")));"#);
        let options = ExecutionOptions {
            max_bigint_bytes: (value.trim_start_matches('-').len().div_ceil(9) + 1) * 4,
            ..ExecutionOptions::default()
        };
        assert_eq!(run(&source, options), expected);
    }
}

#[test]
fn aliased_or_larger_wide_factor_needs_no_scratch() {
    let factor = "1701411834604692317316873037158841057283";
    let source = format!(
        r#"
           bind f = bigint("{factor}");
           print(bigint_factor_valuation(-f,f), bigint_factor_valuation(bigint("1"),f));
        "#
    );
    let options = ExecutionOptions {
        max_bigint_bytes: (factor.len().div_ceil(9) + 1) * 4,
        ..ExecutionOptions::default()
    };
    assert_eq!(run(&source, options), "1 0\n");
}

#[test]
fn checked_domains_highlight_the_offending_argument() {
    for (value, factor, highlight) in [
        ("bigint(\"0\")", "bigint(\"2\")", "bigint(\"0\")"),
        ("bigint(\"-0\")", "bigint(\"5\")", "bigint(\"-0\")"),
        ("bigint(\"12\")", "bigint(\"-2\")", "bigint(\"-2\")"),
        ("bigint(\"12\")", "bigint(\"1\")", "bigint(\"1\")"),
        ("bigint(\"12\")", "bigint(\"0\")", "bigint(\"0\")"),
    ] {
        let source =
            format!("print(\"pending\"); print(bigint_factor_valuation({value}, {factor}));");
        let diagnostic = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(
            &source[diagnostic.span.start..diagnostic.span.end],
            highlight
        );
    }
    for expression in [
        "bigint_factor_valuation(3, bigint(\"2\"))",
        "bigint_factor_valuation(bigint(\"3\"), 2)",
        "bigint_factor_valuation(bigint(\"3\"))",
    ] {
        assert!(scarp::compile(&format!("print({expression});")).is_err());
    }
}

#[test]
fn wide_lane_respects_limb_and_work_quotas_atomically() {
    let value = "340282366920938463463374607431768211456"; // 2^128
    let source = format!(
        r#"print("pending"); print(bigint_factor_valuation(bigint("{value}"), bigint("2")));"#
    );
    reject(
        &source,
        ExecutionOptions {
            max_bigint_bytes: (value.len().div_ceil(9) + 1) * 4,
            ..ExecutionOptions::default()
        },
        Kind::BigIntLimit,
    );
    reject(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 150,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
        Kind::ExecutionLimit,
    );
    assert_eq!(run(&source, ExecutionOptions::default()), "pending\n128\n");
}
