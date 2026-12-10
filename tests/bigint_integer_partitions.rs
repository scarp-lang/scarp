//! Cross-check Euler's recurrence with different combinatorial constructions.
use scarp::{diagnostics::DiagnosticKind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write as _;

fn count(n: usize, max: usize) -> u64 {
    if n == 0 {
        return 1;
    }
    // Every partition has a unique largest part, enumerate that part and
    // recurse with it as the new upper bound. This does not use signs.
    (1..=n.min(max)).map(|part| count(n - part, part)).sum()
}

fn independent_counts(max: usize) -> Vec<u128> {
    let mut totals = vec![0; max + 1];
    totals[0] = 1;
    for part in 1..=max {
        for positive in part..=max {
            totals[positive] += totals[positive - part];
        }
    }
    totals
}

fn execute(source: &str, options: ExecutionOptions) -> String {
    let mut stdout = Vec::new();
    scarp::run_with_options(source, &mut stdout, options).unwrap();
    String::from_utf8(stdout).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: DiagnosticKind, at: &str) {
    let mut stdout = Vec::new();
    let Err(RunError::Diagnostic(error)) = scarp::run_with_options(source, &mut stdout, options)
    else {
        panic!("expected language diagnostic");
    };
    assert_eq!(error.kind, kind);
    assert_eq!(&source[error.span.start..error.span.end], at);
    assert!(
        stdout.is_empty(),
        "output leaked from the failed transaction"
    );
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
}

#[test]
fn integer_partitions_match_recursive_enumeration_in_pure_functions() {
    let mut source = String::from(
        "pure funcra part(index: integer) -> bigint { return bigint_partitions(index); }\n",
    );
    let mut expected = String::new();
    for n in 0..=18 {
        writeln!(source, "print(part({n}));").unwrap();
        writeln!(expected, "{}", count(n, n)).unwrap();
    }
    assert_eq!(execute(&source, ExecutionOptions::default()), expected);
}

#[test]
fn increasing_parts_oracle_matches_across_limb_boundaries_and_offset_transitions() {
    let counts = independent_counts(420);
    let mut source = String::new();
    let mut expected = String::new();
    // Include k(3k±1)/2 and neighbors without relying on pentagonal
    // production arithmetic to produce the archived expected counts.
    for n in (19..=104).chain([123, 155, 176, 187, 210, 219, 245, 247, 315, 377, 420]) {
        writeln!(source, "print(bigint_partitions({n}));").unwrap();
        writeln!(expected, "{}", counts[n]).unwrap();
    }
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 8_000_000,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    assert_eq!(execute(&source, options), expected);
}

#[test]
fn digit_limit_can_equal_exact_result_length() {
    let source = "print(bigint_partitions(357));";
    let expected = independent_counts(357)[357].to_string();
    let options = ExecutionOptions {
        max_bigint_digits: expected.len(),
        ..ExecutionOptions::default()
    };
    assert_eq!(execute(source, options), format!("{expected}\n"));
    reject(
        source,
        ExecutionOptions {
            max_bigint_digits: expected.len() - 1,
            ..options
        },
        DiagnosticKind::BigIntLimit,
        "357",
    );
}

#[test]
fn history_metadata_and_limb_buffers_have_distinct_cumulative_limits() {
    let program = "print(123); print(bigint_partitions(100));";
    reject(
        program,
        ExecutionOptions {
            max_vector_bytes: 8,
            ..ExecutionOptions::default()
        },
        DiagnosticKind::VectorBudget,
        "100",
    );
    reject(
        program,
        ExecutionOptions {
            max_bigint_bytes: 8,
            ..ExecutionOptions::default()
        },
        DiagnosticKind::BigIntLimit,
        "100",
    );
}

#[test]
fn domain_and_work_preflight_errors_are_atomic_and_use_argument_span() {
    reject(
        "print(123); print(bigint_partitions(-1));",
        ExecutionOptions::default(),
        DiagnosticKind::NumericDomain,
        "-1",
    );
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 30,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    reject(
        "print(123); print(bigint_partitions(9223372036854775807));",
        options,
        DiagnosticKind::ExecutionLimit,
        "9223372036854775807",
    );
}

#[test]
fn wrong_source_arity_or_type_does_not_dispatch() {
    for source in [
        "print(bigint_partitions());",
        "print(bigint_partitions(1, 2));",
    ] {
        assert!(scarp::compile(source).is_err());
    }
    assert!(scarp::compile("print(bigint_partitions(bigint(\"18\")));").is_err());
}
