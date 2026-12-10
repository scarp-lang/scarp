use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write as _;

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut bytes = Vec::new();
    scarp::run_with_options(source, &mut bytes, options).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: Kind) -> scarp::diagnostics::Diagnostic {
    let mut bytes = Vec::new();
    let RunError::Diagnostic(error) =
        scarp::run_with_options(source, &mut bytes, options).unwrap_err()
    else {
        panic!("expected a source diagnostic");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert!(bytes.is_empty());
    error
}

// Enumerate canonical restricted-growth strings. Each choice assigns
// one labeled element to an existing block or creates its next block.
fn partitions(placed: usize, blocks: usize, n: usize, totals: &mut Vec<u64>) {
    if placed == n {
        totals[blocks] += 1;
    } else {
        for choice in 0..=blocks {
            partitions(
                placed + 1,
                blocks + usize::from(choice == blocks),
                n,
                totals,
            );
        }
    }
}

#[test]
fn small_results_match_independent_set_partition_enumeration() {
    let mut source = String::from(
        "pure funcra s(n:integer,k:integer)->bigint { return bigint_stirling_second(n,k); }",
    );
    let mut expected = String::new();
    for n in 0..=9 {
        let mut counts = vec![0_u64; n + 1];
        partitions(0, 0, n, &mut counts);
        for (k, count) in counts.into_iter().enumerate() {
            writeln!(source, "print(s({n},{k}));").unwrap();
            writeln!(expected, "{count}").unwrap();
        }
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn diagonal_and_standard_lanes_match_independent_closed_forms() {
    let mut source = String::new();
    let mut expected = String::new();
    for n in [9_u128, 25, 60, 75, 100, 170, 500, 1_000, 12_000] {
        // Distance two means either one triple or two distinct pairs.
        let triples = n * (n - 1) * (n - 2) / 6;
        let two_pairs = n * (n - 1) * (n - 2) * (n - 3) / 8;
        writeln!(source, "print(bigint_stirling_second({n},{}));", n - 2).unwrap();
        writeln!(expected, "{}", triples + two_pairs).unwrap();
    }
    for n in [9_u32, 25, 60, 75, 99, 115] {
        writeln!(source, "print(bigint_stirling_second({n},2));").unwrap();
        writeln!(expected, "{}", (1_u128 << (n - 1)) - 1).unwrap();
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn closed_edges_do_not_allocate_row_metadata_or_expand_i64_inputs() {
    let source = r#"
        print(bigint_stirling_second(0,0),bigint_stirling_second(1,0));
        print(bigint_stirling_second(9223372036854775807,1));
        print(bigint_stirling_second(9223372036854775807,9223372036854775807));
        print(bigint_stirling_second(9223372036854775807,9223372036854775806));
    "#;
    assert_eq!(
        run(
            source,
            ExecutionOptions {
                max_vector_bytes: 0,
                max_bigint_digits: 38,
                ..ExecutionOptions::default()
            }
        ),
        "1 0\n1\n1\n42535295865117307919086767873688862721\n"
    );
}

#[test]
fn only_relevant_states_are_kept_under_exact_digit_and_row_limits() {
    let diagonal = r#"print("pending"); print(bigint_stirling_second(60,58));"#;
    let row_bytes = 3 * std::mem::size_of::<Vec<u32>>();
    let diagonal_options = ExecutionOptions {
        max_vector_bytes: row_bytes,
        max_bigint_digits: 7,
        ..ExecutionOptions::default()
    };
    assert_eq!(run(diagonal, diagonal_options), "pending\n1497125\n");
    reject(
        diagonal,
        ExecutionOptions {
            max_vector_bytes: row_bytes - 1,
            ..diagonal_options
        },
        Kind::VectorBudget,
    );
    reject(
        diagonal,
        ExecutionOptions {
            max_bigint_digits: 6,
            ..diagonal_options
        },
        Kind::BigIntLimit,
    );

    let standard = r#"print("pending"); print(bigint_stirling_second(60,5));"#;
    let row_bytes = 6 * std::mem::size_of::<Vec<u32>>();
    let standard_options = ExecutionOptions {
        max_vector_bytes: row_bytes,
        max_bigint_digits: 40,
        ..ExecutionOptions::default()
    };
    assert_eq!(
        run(standard, standard_options),
        "pending\n7227959098740404451744486287339573694000\n"
    );
    reject(
        standard,
        ExecutionOptions {
            max_vector_bytes: row_bytes - 1,
            ..standard_options
        },
        Kind::VectorBudget,
    );
    reject(
        standard,
        ExecutionOptions {
            max_bigint_digits: 39,
            ..standard_options
        },
        Kind::BigIntLimit,
    );
}

#[test]
fn invalid_domains_and_preflight_remain_atomic_and_precisely_typed() {
    for (args, token) in [("-2,0", "-2"), ("4,-2", "-2"), ("4,7", "7")] {
        let source = format!("print(\"pending नमस्ते\"); print(bigint_stirling_second({args}));");
        let err = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(&source[err.span.start..err.span.end], token);
    }
    for args in [r#"bigint("10"),4"#, "10.0,4", "10", "10,4,1"] {
        let source = format!("print(bigint_stirling_second({args}));");
        let err = scarp::compile(&source).unwrap_err();
        assert!(
            matches!(err.kind, Kind::CallArguments | Kind::TypeMismatch),
            "{err:?}"
        );
    }

    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 65,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    reject(
        r#"print("pending"); print(bigint_stirling_second(9223372036854775807,2));"#,
        options,
        Kind::BigIntLimit,
    );
    reject(
        r#"print("pending"); print(bigint_stirling_second(9223372036854775807,9223372036854775805));"#,
        options,
        Kind::ExecutionLimit,
    );
}
