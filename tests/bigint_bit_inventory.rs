use scarp::{diagnostics::DiagnosticKind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write;

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut output = Vec::new();
    scarp::run_with_options(source, &mut output, options).unwrap();
    String::from_utf8(output).unwrap()
}

fn failure(source: &str, options: ExecutionOptions, expected: DiagnosticKind) {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let Err(RunError::Diagnostic(error)) =
        scarp::run_with_io_and_options(source, &mut stdout, &mut stderr, options)
    else {
        panic!("expected a diagnostic");
    };
    assert_eq!(error.kind, expected);
    assert!(stdout.is_empty() && stderr.is_empty());
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
}

// Independent digit-based division by two, including for very wide values.
fn decimal_binary_counts(decimal: &str) -> (u32, u32) {
    let mut digits: Vec<_> = decimal.bytes().map(|c| c - b'0').collect();
    let (mut ones, mut trailing) = (0, 0);
    while let Some(first) = digits.iter().position(|&d| d != 0) {
        let mut carried = 0;
        for digit in &mut digits[first..] {
            carried = carried * 10 + *digit;
            *digit = carried / 2;
            carried %= 2;
        }
        if ones == 0 && carried == 0 {
            trailing += 1;
        }
        ones += u32::from(carried);
    }
    (ones, trailing)
}

#[test]
fn public_bit_inspection_matches_independent_decimal_oracle() {
    let mut source = String::new();
    let mut expected = String::new();
    let powers = [
        "1",
        "3",
        "256",
        "4294967294",
        "4294967296",
        "18446744073709551615",
        "18446744073709551616",
        "18446744073709551617",
        "158456325028528675187087900672",
        "316912650057057350374175801344",
        "340282366920938463463374607431768211456",
    ];
    for prefix in powers {
        for trailing in [0, 1, 8, 9, 10, 13, 18, 67] {
            let digits = format!("{prefix}{}", "0".repeat(trailing));
            let (ones, zeros) = decimal_binary_counts(&digits);
            for sign in ["", "-"] {
                writeln!(source, "print(bigint_popcount(bigint(\"{sign}{digits}\")),bigint_trailing_zero_bits(bigint(\"{sign}{digits}\")));").unwrap();
                writeln!(expected, "{ones} {zeros}").unwrap();
            }
        }
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
    assert_eq!(
        run(
            r#"pure funcra count(x:bigint)->integer { return bigint_popcount(x); }
               print(count(bigint("-0")),count(bigint("-7")),bigint_trailing_zero_bits(bigint("1024")));"#,
            ExecutionOptions::default(),
        ),
        "0 3 10\n",
    );
}

#[test]
fn invalid_zero_arity_and_types_are_explicit() {
    let expression = r#"bigint_trailing_zero_bits(bigint("-0"))"#;
    let source = format!(r#"print("pending"); eprint("pending"); print({expression});"#);
    failure(
        &source,
        ExecutionOptions::default(),
        DiagnosticKind::NumericDomain,
    );
    for invalid in [
        "bigint_popcount(1)",
        "bigint_trailing_zero_bits()",
        "bigint_popcount(bigint(\"1\"),bigint(\"2\"))",
    ] {
        assert!(scarp::compile(&format!("print({invalid});")).is_err());
    }
}

#[test]
fn enormous_trailing_zero_run_needs_only_input_storage() {
    let digits = format!("1{}", "0".repeat(8999));
    let source =
        format!("print(\"pending\"); print(bigint_trailing_zero_bits(bigint(\"-{digits}\")));");
    let options = ExecutionOptions {
        max_bigint_bytes: 4_000,
        limits: ExecutionLimits {
            max_steps: 10_100,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(run(&source, options), "pending\n8999\n");
    failure(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 9_500,
                ..options.limits
            },
            ..options
        },
        DiagnosticKind::ExecutionLimit,
    );
}

#[test]
fn population_count_only_needs_decimal_scratch_and_large_binary_runs_charge_work() {
    let digits = "918273645".repeat(100);
    let (expected, _) = decimal_binary_counts(&digits);
    let source = format!("print(\"pending\"); print(bigint_popcount(bigint(\"{digits}\")));");
    let opts = ExecutionOptions {
        max_bigint_bytes: 800,
        limits: ExecutionLimits {
            max_steps: 8_000,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(run(&source, opts), format!("pending\n{expected}\n"));
    failure(
        &source,
        ExecutionOptions {
            max_bigint_bytes: 799,
            ..opts
        },
        DiagnosticKind::BigIntLimit,
    );
    failure(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 1_000,
                ..opts.limits
            },
            ..opts
        },
        DiagnosticKind::ExecutionLimit,
    );
}
