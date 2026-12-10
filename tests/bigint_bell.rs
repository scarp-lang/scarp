//! Check set-partition counts independently of Bell's triangle construction.
use scarp::{diagnostics::DiagnosticKind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write as _;

fn bell_by_block_sizes(n: usize) -> Vec<u128> {
    let mut totals = vec![1];
    for size in 0..n {
        // Remove the block containing the new distinguished element.
        // Choose its other members, then partition the complement.
        let mut combinations = 1;
        let mut value = 0;
        for (remaining, bell) in totals.iter().copied().enumerate() {
            value += bell * combinations;
            if remaining < size {
                combinations = combinations * (size - remaining) as u128 / (remaining + 1) as u128;
            }
        }
        totals.push(value);
    }
    totals
}

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut output = Vec::new();
    scarp::run_with_options(source, &mut output, options).unwrap();
    String::from_utf8(output).unwrap()
}

fn expect_error(source: &str, options: ExecutionOptions, kind: DiagnosticKind, token: &str) {
    let mut out = Vec::new();
    let Err(RunError::Diagnostic(d)) = scarp::run_with_options(source, &mut out, options) else {
        panic!("the bounded evaluation accepted {source}");
    };
    assert!(out.is_empty());
    assert_eq!(d.kind, kind);
    assert_eq!(&source[d.span.start..d.span.end], token);
    assert_eq!(scarp::check_with_options(source, options).unwrap_err(), d);
}

#[test]
fn exact_set_partitions_in_pure_source_match_distinguished_block_count() {
    let mut src =
        String::from("pure funcra bell(n: integer) -> bigint { return bigint_bell(n); }\n");
    let mut expected = String::new();
    for (n, value) in bell_by_block_sizes(41).into_iter().enumerate() {
        writeln!(src, "print(bell({n}));").unwrap();
        writeln!(expected, "{value}").unwrap();
    }
    assert_eq!(run(&src, ExecutionOptions::default()), expected);
}

#[test]
fn bell_counts_agree_with_sum_of_fixed_block_counts() {
    let cases = [0, 1, 8, 11, 13, 32, 49, 55];
    let mut src = String::new();
    for n in cases {
        let mut sum = format!("bigint_stirling_second({n}, 0)");
        for k in 1..=n {
            write!(sum, " + bigint_stirling_second({n}, {k})").unwrap();
        }
        writeln!(src, "print(bigint_bell({n}) == {sum});").unwrap();
    }
    assert_eq!(
        run(
            &src,
            ExecutionOptions {
                limits: ExecutionLimits {
                    max_steps: 16_000_000,
                    ..ExecutionLimits::default()
                },
                ..ExecutionOptions::default()
            }
        ),
        "true\n".repeat(cases.len())
    );
}

#[test]
fn stops_at_result_digit_limit_without_computing_the_next_bell_number() {
    let src = "print(bigint_bell(41));";
    let expected = bell_by_block_sizes(41)[41].to_string();
    let options = ExecutionOptions {
        max_bigint_digits: expected.len(),
        ..ExecutionOptions::default()
    };
    assert_eq!(run(src, options), format!("{expected}\n"));
    expect_error(
        src,
        ExecutionOptions {
            max_bigint_digits: expected.len() - 1,
            ..options
        },
        DiagnosticKind::BigIntLimit,
        "41",
    );
}

#[test]
fn huge_triangles_reject_before_allocating_and_keep_argument_span() {
    expect_error(
        "print(17); print(bigint_bell(9223372036854775807));",
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 45,
                ..ExecutionLimits::default()
            },
            max_vector_bytes: 0,
            max_bigint_bytes: 0,
            ..ExecutionOptions::default()
        },
        DiagnosticKind::ExecutionLimit,
        "9223372036854775807",
    );
    expect_error(
        "print(17); print(bigint_bell(-2));",
        ExecutionOptions::default(),
        DiagnosticKind::NumericDomain,
        "-2",
    );
}

#[test]
fn row_metadata_and_limbs_use_separate_physical_budgets() {
    let src = "print(17); print(bigint_bell(17));";
    expect_error(
        src,
        ExecutionOptions {
            max_vector_bytes: 16,
            ..ExecutionOptions::default()
        },
        DiagnosticKind::VectorBudget,
        "17",
    );
    expect_error(
        src,
        ExecutionOptions {
            max_bigint_bytes: 4,
            ..ExecutionOptions::default()
        },
        DiagnosticKind::BigIntLimit,
        "17",
    );
    assert_eq!(
        run(
            "print(bigint_bell(0)); print(bigint_bell(1));",
            ExecutionOptions {
                max_vector_bytes: 0,
                ..ExecutionOptions::default()
            }
        ),
        "1\n1\n"
    );
}
