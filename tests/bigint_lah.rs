use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write as _;

fn table(max: usize) -> Vec<Vec<u128>> {
    let mut rows = vec![vec![1]];
    for n in 1..=max {
        let prev = &rows[n - 1];
        // Either the new element forms a singleton or joins a list in one
        // of its internal insertion slots (n-1 items plus k lists).
        let row = (0..=n)
            .map(|k| {
                if k == 0 {
                    0
                } else {
                    prev[k - 1] + prev.get(k).copied().unwrap_or(0) * (n + k - 1) as u128
                }
            })
            .collect();
        rows.push(row);
    }
    rows
}

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut out = Vec::new();
    scarp::run_with_options(source, &mut out, options).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn all_small_exact_counts_agree_with_distinguished_element_insertion() {
    let mut source = String::from(
        "pure funcra lah(n: integer, k: integer) -> bigint { return bigint_lah(n,k); }\n",
    );
    let mut expected = String::new();
    for (n, row) in table(29).into_iter().enumerate() {
        for (k, expected_count) in row.into_iter().enumerate() {
            writeln!(source, "print(lah({n},{k}));").unwrap();
            writeln!(expected, "{expected_count}").unwrap();
        }
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn tight_digits_and_huge_sparse_ends_do_not_require_factorial_temporaries() {
    let expected = table(31)[31][1].to_string();
    let options = ExecutionOptions {
        max_bigint_digits: expected.len(),
        ..ExecutionOptions::default()
    };
    assert_eq!(
        run("print(bigint_lah(31,1));", options),
        format!("{expected}\n")
    );
    assert_eq!(run("print(bigint_lah(9223372036854775807,9223372036854775807)); print(bigint_lah(9223372036854775807,0));", ExecutionOptions::default()), "1\n0\n");
    let src = "print(bigint_lah(9223372036854775807,9223372036854775806));";
    let n = 9223372036854775807_u128;
    assert_eq!(
        run(src, ExecutionOptions::default()),
        format!("{}\n", n * (n - 1))
    );
}

#[test]
fn preflight_domain_and_budget_failures_keep_spans_and_output_atomicity() {
    for (call, kind, span, steps) in [
        ("bigint_lah(-4,1)", Kind::NumericDomain, "-4", 1_000),
        ("bigint_lah(4,-2)", Kind::NumericDomain, "-2", 1_000),
        ("bigint_lah(4,5)", Kind::NumericDomain, "5", 1_000),
        (
            "bigint_lah(9223372036854775807,1)",
            Kind::ExecutionLimit,
            "bigint_lah(9223372036854775807,1)",
            40,
        ),
    ] {
        let source = format!("print(1); print({call});");
        let options = ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: steps,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        };
        let mut out = Vec::new();
        let Err(RunError::Diagnostic(error)) = scarp::run_with_options(&source, &mut out, options)
        else {
            panic!("expected rejection");
        };
        assert_eq!(error.kind, kind, "{source}: {error:?}");
        assert_eq!(&source[error.span.start..error.span.end], span);
        assert_eq!(
            scarp::check_with_options(&source, options).unwrap_err(),
            error
        );
        assert!(out.is_empty());
    }
}
