use std::fmt::Write;

use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    ExecutionLimits, ExecutionOptions, RunError,
};

fn expression<T: std::fmt::Display>([n, d, cap]: [T; 3]) -> String {
    format!(r#"bigint_best_ratio(bigint("{n}"),bigint("{d}"),bigint("{cap}"))"#)
}

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut output = Vec::new();
    scarp::run_with_options(source, &mut output, options).unwrap();
    String::from_utf8(output).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: Kind) -> Diagnostic {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap_err()
    else {
        panic!("expected a diagnostic");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert!(out.is_empty() && err.is_empty());
    error
}

fn exhaustive(n: i64, d: i64, cap: i64) -> (i64, i64) {
    // For a fixed denominator only the integer numerators immediately
    // below and above the scaled target can be exact nearest candidates.
    let signed = if d < 0 { -n } else { n };
    let d = d.abs();
    let discrepancy = |p: i64, q: i64| (signed * q - d * p).abs();
    let mut best = (0_i64, 1_i64);
    for q in 1..=cap {
        let lower = (signed * q).div_euclid(d);
        for p in [lower, lower + 1] {
            let left = discrepancy(p, q) * best.1;
            let right = discrepancy(best.0, best.1) * q;
            if (left, q, p.abs()) < (right, best.1, best.0.abs()) {
                best = (p, q);
            }
        }
    }
    best
}

#[test]
fn signed_small_domains_match_independent_denominator_search() {
    for d in [-27_i64, -12, -11, -3, -1, 1, 2, 6, 13, 16, 29] {
        let mut source = String::new();
        let mut expected = String::new();
        for n in -18..=18 {
            for cap in 1..=12_i64 {
                let (p, q) = exhaustive(n, d, cap);
                writeln!(source, "print({});", expression([n, d, cap])).unwrap();
                writeln!(expected, "({p}, {q})").unwrap();
            }
        }
        assert_eq!(run(&source, ExecutionOptions::default()), expected, "d={d}");
    }
}

#[test]
fn ties_prefer_smaller_denominator_then_nearer_zero() {
    let rows = [
        ([1, 2, 1], "(0, 1)"),
        ([-1, 2, 1], "(0, 1)"),
        ([3, -2, 1], "(-1, 1)"),
        ([-7, -2, 1], "(3, 1)"),
        ([1, 4, 2], "(0, 1)"),
        ([3, 4, 2], "(1, 1)"),
        ([5, 12, 3], "(1, 2)"),
        ([-5, 12, 3], "(-1, 2)"),
    ];
    for (input, expected) in rows {
        assert_eq!(
            run(
                &format!("print({});", expression(input)),
                ExecutionOptions::default()
            ),
            format!("{expected}\n")
        );
    }
}

#[test]
fn returns_exact_reduced_results_when_the_original_denominator_exceeds_cap() {
    let rows = [
        ([355, 113, 100], "(311, 99)"),
        ([103993, -33102, 300], "(-355, 113)"),
        ([625, 250, 13], "(5, 2)"),
        ([-625, -250, 2], "(5, 2)"),
        ([900, 225, 1], "(4, 1)"),
        ([0, -225, 1], "(0, 1)"),
    ];
    for (input, expected) in rows {
        assert_eq!(
            run(
                &format!("print({});", expression(input)),
                ExecutionOptions::default()
            ),
            format!("{expected}\n")
        );
    }
}

#[test]
fn wide_exact_and_inexact_approximations_work_at_operand_digit_cap() {
    let n = "3812176559857372652814184710674041804927552159029493117089242418453208058";
    let d = "8663952405476614150959053504266370828064531125310533034630983278625060";
    let cap = "11019522679026849474320663995967598506094196445";
    let inexact = expression([n, d, cap]);
    let signed_n = format!("-{n}");
    let reduced = expression([signed_n.as_str(), d, d]);
    let source = format!("bind best={inexact}; print(best[0],best[1]); print({reduced});");
    assert_eq!(run(&source, ExecutionOptions {
        max_bigint_digits: n.len(),
        limits: ExecutionLimits { max_steps: 2_000_000, ..Default::default() },
        ..Default::default()
    }), "4676532111995426390311745456756776282112808519508 10628377517364332804020074420756141191909197599\n(-1906088279928686326407092355337020902463776079514746558544621209226604029, 4331976202738307075479526752133185414032265562655266517315491639312530)\n");
}

#[test]
fn diagnostics_are_precise_atomic_and_metered() {
    for (values, expected, detail) in [
        ([99, 0, 5], r#"bigint("0")"#, "nonzero denominator"),
        ([99, 5, 0], r#"bigint("0")"#, "positive denominator cap"),
        ([99, 5, -2], r#"bigint("-2")"#, "positive denominator cap"),
    ] {
        let source = format!(r#"print("pending"); print({});"#, expression(values));
        let error = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(&source[error.span.start..error.span.end], expected);
        assert!(error.message.contains(detail));
    }
    let source = format!(
        r#"print("pending"); print({});"#,
        expression([103993, 33102, 300])
    );
    reject(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 40,
                ..Default::default()
            },
            ..Default::default()
        },
        Kind::ExecutionLimit,
    );
    reject(
        &source,
        ExecutionOptions {
            max_tuple_bytes: 0,
            ..Default::default()
        },
        Kind::TupleAllocation,
    );
}

#[test]
fn typed_result_and_shadowing_are_supported() {
    let source = r#"
        pure funcra nearest(n:bigint,d:bigint,cap:bigint)->tuple<bigint,bigint> {
            return bigint_best_ratio(n,d,cap);
        }
        print(nearest(bigint("355"),bigint("113"),bigint("100")));
    "#;
    assert_eq!(run(source, ExecutionOptions::default()), "(311, 99)\n");
    assert_eq!(run(
        "pure funcra bigint_best_ratio(i:integer)->integer { return i+1; } print(bigint_best_ratio(7));",
        ExecutionOptions::default()
    ), "8\n");
    for expression in [
        r#"bigint_best_ratio(bigint("1"),bigint("9"))"#,
        r#"bigint_best_ratio(bigint("1"),9,bigint("5"))"#,
        r#"bigint_best_ratio(n:bigint("1"),bigint("9"),bigint("5"))"#,
    ] {
        assert!(
            scarp::compile(&format!("print({expression});")).is_err(),
            "{expression}"
        );
    }
}
