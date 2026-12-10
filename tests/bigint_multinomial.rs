//! Multinomial answers checked without the multiplicative selection kernel.
use scarp::{diagnostics::DiagnosticKind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write;

fn enumerate(counts: &mut [usize]) -> u64 {
    if counts.iter().all(|&count| count == 0) {
        return 1;
    }
    let mut total = 0;
    for index in 0..counts.len() {
        if counts[index] > 0 {
            counts[index] -= 1;
            total += enumerate(counts);
            counts[index] += 1;
        }
    }
    total
}

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut output = Vec::new();
    scarp::run_with_options(source, &mut output, options).unwrap();
    String::from_utf8(output).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, expected: DiagnosticKind) {
    let mut output = Vec::new();
    let Err(RunError::Diagnostic(error)) = scarp::run_with_options(source, &mut output, options)
    else {
        panic!("expected a Scarp diagnostic");
    };
    assert!(
        output.is_empty(),
        "the pending output must not be committed"
    );
    assert_eq!(error.kind, expected);
    assert!(source[error.span.start..error.span.end].starts_with("[integer:"));
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
}

#[test]
fn exact_words_match_direct_recursive_enumeration_from_pure_source() {
    let mut source = String::from(
        "pure funcra arrangements(c:integers) -> bigint { return bigint_multinomial(c); }\n",
    );
    let mut expected = String::new();
    for a in 0..=4 {
        for b in 0..=4 {
            for c in 0..=3 {
                writeln!(source, "print(arrangements([integer:{a},{b},{c}]));").unwrap();
                writeln!(expected, "{}", enumerate(&mut [a, b, c])).unwrap();
            }
        }
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn invariant_under_group_order_and_empty_groups() {
    let source = "print(bigint_multinomial([integer:]),bigint_multinomial([integer:0,0]));\n\
                  print(bigint_multinomial([integer:3,0,8,5]),bigint_multinomial([integer:5,8,3,0]));\n\
                  print(bigint_multinomial([integer:0,9223372036854775807]),\
                        bigint_multinomial([integer:9223372036854775806,1]));";
    assert_eq!(
        run(source, ExecutionOptions::default()),
        "1 1\n720720 720720\n1 9223372036854775807\n"
    );
}

#[test]
fn user_digit_limit_can_equal_the_exact_dense_result() {
    let source = "print(1); print(bigint_multinomial([integer:31,27,15,9]));";
    let fits = ExecutionOptions {
        max_bigint_digits: 44,
        ..ExecutionOptions::default()
    };
    assert_eq!(
        run(source, fits),
        "1\n11188178587601493970517663492664934309785600\n"
    );
    reject(
        source,
        ExecutionOptions {
            max_bigint_digits: 43,
            ..fits
        },
        DiagnosticKind::BigIntLimit,
    );
    reject(
        source,
        ExecutionOptions {
            max_bigint_bytes: 4,
            ..fits
        },
        DiagnosticKind::BigIntLimit,
    );
}

#[test]
fn validates_full_vector_before_limbs_or_large_work() {
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 80,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    let malformed = [
        "print(1); print(bigint_multinomial([integer:4000000000000000000,4000000000000000000,-1]));",
        "print(1); print(bigint_multinomial([integer:9223372036854775807,1]));",
    ];
    for source in malformed {
        reject(source, options, DiagnosticKind::NumericDomain);
    }
    reject(
        "print(1); print(bigint_multinomial([integer:4,4000000000000000000,4000000000000000000]));",
        options,
        DiagnosticKind::BigIntLimit,
    );
}

#[test]
fn integers_remain_a_distinct_source_kind() {
    let source = "print(bigint_multinomial([1.0,2.0]));";
    assert_eq!(
        scarp::compile(source).unwrap_err().kind,
        DiagnosticKind::TypeMismatch
    );
}
