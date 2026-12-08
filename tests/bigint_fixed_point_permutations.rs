use scarp::{diagnostics::DiagnosticKind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write as _;

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut stdout = Vec::new();
    scarp::run_with_options(source, &mut stdout, options).unwrap();
    String::from_utf8(stdout).unwrap()
}

fn reject(
    source: &str,
    options: ExecutionOptions,
    expected: DiagnosticKind,
) -> scarp::diagnostics::Diagnostic {
    let mut stdout = Vec::new();
    let RunError::Diagnostic(error) =
        scarp::run_with_options(source, &mut stdout, options).unwrap_err()
    else {
        panic!("expected a language diagnostic");
    };
    assert_eq!(error.kind, expected, "{error:?}");
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert!(
        stdout.is_empty(),
        "a failed program committed earlier prints"
    );
    error
}

fn classify_permutations(values: &mut [usize], cursor: usize, counts: &mut [u64]) {
    if cursor == values.len() {
        let fixed = values
            .iter()
            .enumerate()
            .filter(|&(index, &value)| index == value)
            .count();
        counts[fixed] += 1;
    } else {
        for other in cursor..values.len() {
            values.swap(cursor, other);
            classify_permutations(values, cursor + 1, counts);
            values.swap(cursor, other);
        }
    }
}

#[test]
fn every_small_permutation_is_classified_through_pure_source_calls() {
    let mut source = String::from(
        "
        pure funcra d(n:integer)->bigint { return bigint_derangements(n); }
        pure funcra f(n:integer,k:integer)->bigint {
            return bigint_fixed_point_permutations(n,k);
        }
        ",
    );
    let mut expected = String::new();
    for n in 0..=9 {
        let mut values: Vec<_> = (0..n).collect();
        let mut counts = vec![0; n + 1];
        classify_permutations(&mut values, 0, &mut counts);
        writeln!(source, "print(d({n}));").unwrap();
        writeln!(expected, "{}", counts[0]).unwrap();
        for (k, count) in counts.into_iter().enumerate() {
            writeln!(source, "print(f({n},{k}));").unwrap();
            writeln!(expected, "{count}").unwrap();
        }
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

fn factorial(n: u32) -> i128 {
    (1..=i128::from(n)).product()
}

// Independent inclusion-exclusion formula, not the production recurrence.
// The factorials are deliberately bounded to fit in a host i128.
fn inclusion_exclusion(n: u32, k: u32) -> i128 {
    let moved = n - k;
    let factorial_moved = factorial(moved);
    let choices = factorial(n) / factorial(k) / factorial_moved;
    let alternating: i128 = (0..=moved)
        .map(|i| {
            let term = factorial_moved / factorial(i);
            if i % 2 == 0 {
                term
            } else {
                -term
            }
        })
        .sum();
    choices * alternating
}

#[test]
fn medium_cases_match_inclusion_exclusion_across_decimal_limb_boundaries() {
    let mut source = String::new();
    let mut expected = String::new();
    for n in 10..=33 {
        for k in 0..=n {
            writeln!(source, "print(bigint_fixed_point_permutations({n},{k}));").unwrap();
            writeln!(expected, "{}", inclusion_exclusion(n, k)).unwrap();
        }
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn exact_digit_limit_need_not_fit_the_larger_factorial() {
    let n = 20;
    let expected = inclusion_exclusion(n, 0).to_string();
    assert!(factorial(n).to_string().len() > expected.len());
    let source = "print(bigint_derangements(20));";
    let options = ExecutionOptions {
        max_bigint_digits: expected.len(),
        ..ExecutionOptions::default()
    };
    assert_eq!(run(source, options), format!("{expected}\n"));
    let error = reject(
        source,
        ExecutionOptions {
            max_bigint_digits: expected.len() - 1,
            ..options
        },
        DiagnosticKind::BigIntLimit,
    );
    assert_eq!(&source[error.span.start..error.span.end], "20");
}

#[test]
fn extreme_sparse_fixed_point_counts_do_not_expand_big_factorials() {
    let max = i128::from(i64::MAX);
    let source = format!(
        "print(bigint_fixed_point_permutations({max},{max}));\n\
         print(bigint_fixed_point_permutations({max},{}));\n\
         print(bigint_fixed_point_permutations({max},{}));\n",
        max - 1,
        max - 2
    );
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 200,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    assert_eq!(
        run(&source, options),
        format!("1\n0\n{}\n", max * (max - 1) / 2),
    );
}

#[test]
fn dense_huge_cases_are_rejected_by_bounded_preflight() {
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 80,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    reject(
        "print(0); print(bigint_derangements(9223372036854775807));",
        options,
        DiagnosticKind::BigIntLimit,
    );
    reject(
        "print(0); print(bigint_fixed_point_permutations(9223372036854775807,1));",
        options,
        DiagnosticKind::BigIntLimit,
    );
    let source = "print(0); print(bigint_derangements(200));";
    reject(
        source,
        ExecutionOptions {
            max_bigint_bytes: 32,
            ..options
        },
        DiagnosticKind::BigIntLimit,
    );
    reject(source, options, DiagnosticKind::ExecutionLimit);
}

#[test]
fn domain_diagnostics_select_the_offending_operand_after_unicode() {
    for (call, blamed) in [
        (
            "bigint_derangements(-9223372036854775808)",
            "-9223372036854775808",
        ),
        ("bigint_fixed_point_permutations(-7,8)", "-7"),
        ("bigint_fixed_point_permutations(2,-1)", "-1"),
        ("bigint_fixed_point_permutations(2,3)", "3"),
    ] {
        let source = format!("print(\"नमस्ते\"); print({call});");
        let error = reject(
            &source,
            ExecutionOptions::default(),
            DiagnosticKind::NumericDomain,
        );
        assert_eq!(&source[error.span.start..error.span.end], blamed);
    }
}

#[test]
fn wrong_arity_and_noninteger_operands_are_static_errors() {
    for call in [
        "bigint_derangements()",
        "bigint_derangements(3,4)",
        "bigint_derangements(2.0)",
        "bigint_fixed_point_permutations(2)",
        "bigint_fixed_point_permutations(2,3,4)",
        "bigint_fixed_point_permutations(2,bigint(\"1\"))",
    ] {
        let source = format!("print({call});");
        let error = scarp::compile(&source).unwrap_err();
        assert!(
            matches!(
                error.kind,
                DiagnosticKind::CallArguments | DiagnosticKind::TypeMismatch
            ),
            "{call}: {error:?}"
        );
    }
}
