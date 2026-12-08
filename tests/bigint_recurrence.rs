use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    ExecutionLimits, ExecutionOptions, RunError,
};
use std::fmt::Write;

fn call<T: std::fmt::Display>(values: [T; 6]) -> String {
    let [n, f0, f1, a, b, m] = values;
    format!(
        r#"bigint_recurrence2_mod(bigint("{n}"),bigint("{f0}"),bigint("{f1}"),bigint("{a}"),bigint("{b}"),bigint("{m}"))"#
    )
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
        panic!("expected a Scarp diagnostic");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert!(out.is_empty() && err.is_empty());
    error
}

#[test]
fn signed_coefficients_and_seeds_match_direct_iteration_at_word_boundaries() {
    for m in [
        1_i128,
        2,
        9,
        18,
        121,
        i128::from(i64::MAX),
        i128::from(u64::MAX),
    ] {
        let mut source = String::new();
        let mut expected = String::new();
        for [f0, f1] in [[0, 0], [1, 0], [-30, 7], [31, -87], [m - 1, -m]] {
            for [a, b] in [[0, 0], [1, 0], [0, -1], [-2, -3], [3, 4]] {
                let (mut first, mut next) = (f0.rem_euclid(m), f1.rem_euclid(m));
                for n in 0..20 {
                    writeln!(source, "print({});", call([n, f0, f1, a, b, m])).unwrap();
                    writeln!(expected, "({first}, {next})").unwrap();
                    (first, next) = (next, (a * next + b * first).rem_euclid(m));
                }
            }
        }
        assert_eq!(
            run(&source, ExecutionOptions::default()),
            expected,
            "modulus {m}"
        );
    }
}

#[test]
fn near_maximum_word_products_and_arbitrary_width_index() {
    let source = format!(
        "print({});",
        call([
            "10000000000000000000000000000000000000000000000089",
            "-13",
            "29",
            "-17",
            "14",
            "18446744073709551615",
        ])
    );
    assert_eq!(
        run(&source, ExecutionOptions::default()),
        "(10599315171472545802, 3080047645506038227)\n"
    );
}

#[test]
fn dense_wide_residues_fit_exact_modulus_digit_cap() {
    let expression = call([
        "421",
        "-99999999999999999999999999994",
        "99999999999999999999999999999",
        "-99999999999999999999999999993",
        "99999999999999999999999999996",
        "99999999999999999999999999995",
    ]);
    let source = format!("bind pair={expression}; print(pair[0],pair[1]);");
    assert_eq!(
        run(
            &source,
            ExecutionOptions {
                max_bigint_digits: 29,
                limits: ExecutionLimits {
                    max_steps: 4_000_000,
                    ..Default::default()
                },
                ..Default::default()
            }
        ),
        "80956923148501337134596307059 99056693731706970950370771954\n"
    );
}

#[test]
fn huge_indices_under_composite_modulus_do_not_need_inverses() {
    let expression = call([
        "10000000000000000000000000000000000000000000601",
        "17",
        "-4",
        "-8",
        "12",
        "100000000000000000000000018",
    ]);
    let source =
        format!("pure funcra rec()->tuple<bigint,bigint>{{ return {expression}; }} print(rec());");
    assert_eq!(
        run(
            &source,
            ExecutionOptions {
                limits: ExecutionLimits {
                    max_steps: 12_000_000,
                    ..Default::default()
                },
                ..Default::default()
            }
        ),
        "(43746140522512395588611786, 58818608164838490844294780)\n"
    );
}

#[test]
fn zero_seed_and_unit_modulus_shortcut_without_exponentiation() {
    let huge = format!("1{}1", "0".repeat(600));
    let no_exp = [
        call([huge.as_str(), "0", "0", "-83", "90", "189"]),
        call([huge.as_str(), "8", "-4", "-83", "90", "1"]),
        call([huge.as_str(), "36", "-54", "-83", "90", "18"]),
    ];
    for expr in no_exp {
        assert_eq!(
            run(
                &format!("print({expr});"),
                ExecutionOptions {
                    limits: ExecutionLimits {
                        max_steps: 3_000,
                        ..Default::default()
                    },
                    ..Default::default()
                }
            ),
            "(0, 0)\n"
        );
    }
}

#[test]
fn spans_typing_shadowing_and_resource_failures_remain_atomic() {
    for (values, target) in [
        ([-1, 0, 1, 1, 1, 2], r#"bigint("-1")"#),
        ([1, 0, 1, 1, 1, 0], r#"bigint("0")"#),
        ([1, 0, 1, 1, 1, -2], r#"bigint("-2")"#),
    ] {
        let source = format!(r#"print("pending"); print({});"#, call(values));
        let error = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(&source[error.span.start..error.span.end], target);
        assert!(error
            .message
            .contains(if values[0] < 0 { "index" } else { "modulus" }));
    }
    for expr in [
        "bigint_recurrence2_mod(bigint(1),bigint(0),bigint(1),bigint(1),bigint(1))",
        "bigint_recurrence2_mod(bigint(1),0,bigint(1),bigint(1),bigint(1),bigint(7))",
        "bigint_recurrence2_mod(n:bigint(1),bigint(0),bigint(1),bigint(1),bigint(1),bigint(7))",
    ] {
        assert!(
            scarp::compile(&format!("print({expr});")).is_err(),
            "{expr}"
        );
    }
    assert_eq!(run(
        "pure funcra bigint_recurrence2_mod(n:integer)->integer { return n*n; } print(bigint_recurrence2_mod(7));",
        ExecutionOptions::default()
    ), "49\n");
    let source = format!(
        r#"print("pending"); print({});"#,
        call([62981, 5, -7, 13, -21, 1701])
    );
    reject(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 90,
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
