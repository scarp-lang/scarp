use std::fmt::Write;

use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    ExecutionLimits, ExecutionOptions, RunError,
};

fn call<T: std::fmt::Display>([x, base]: [T; 2]) -> String {
    format!(r#"bigint_log_split(bigint("{x}"),bigint("{base}"))"#)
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
        panic!("expected Scarp diagnostic");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    assert!(out.is_empty() && err.is_empty());
    error
}

fn oracle(x: u128, base: u128) -> (usize, u128) {
    let (mut e, mut p) = (0, 1);
    let limit = x / base;
    while p <= limit {
        e += 1;
        p *= base;
    }
    (e, p)
}

#[test]
fn integer_oracle_covers_powers_neighbors_and_word_boundaries() {
    for base in [
        2_u128,
        3,
        4,
        5,
        7,
        9,
        10,
        13,
        64,
        127,
        999,
        1 << 63,
        (1 << 127) + 1,
        u128::MAX,
    ] {
        let mut source = String::new();
        let mut expected = String::new();
        let mut samples = vec![
            1,
            2,
            u64::MAX as u128,
            (1 << 64) + 1,
            u128::MAX - 1,
            u128::MAX,
        ];
        let mut p = Some(base);
        while let Some(power) = p {
            samples.extend([power - 1, power, power.saturating_add(1)]);
            p = power.checked_mul(base);
        }
        samples.sort_unstable();
        samples.dedup();
        for x in samples {
            let (e, p) = oracle(x, base);
            writeln!(source, "print({});", call([x, base])).unwrap();
            writeln!(expected, "({e}, {p})").unwrap();
        }
        assert_eq!(
            run(&source, ExecutionOptions::default()),
            expected,
            "base={base}"
        );
    }
}

#[test]
fn wide_values_work_at_input_cap_even_when_next_power_would_not_fit() {
    let rows = [
        (["340282366920938463463374607431768211456", "2"], 128,
          "340282366920938463463374607431768211456"),
        (["340282366920938463463374607431768211456", "3"], 80,
          "147808829414345923316083210206383297601"),
        (["22300745198530623141535718272648361505980417", "4722366482869645213697"], 1,
          "4722366482869645213697"),
        (["88523570369346801684435811372718127585670061114702144933569245260093253728999880981421881473709365496342", "7"], 122,
          "12646224338478114526347973053245446797952865873528877847652749322870464818428554425917411639101337928049"),
    ];
    for ([x, base], e, p) in rows {
        assert_eq!(
            run(
                &format!("print({});", call([x, base])),
                ExecutionOptions {
                    max_bigint_digits: x.len(),
                    ..Default::default()
                }
            ),
            format!("({e}, {p})\n")
        );
    }
}

#[test]
fn word_path_only_charges_input_and_result_limb_payload() {
    let source = format!(
        "print({});",
        call(["340282366920938463463374607431768211455", "3"])
    );
    let exact_bytes = (5 + 1 + 1 + 5) * 4;
    let options = ExecutionOptions {
        max_bigint_bytes: exact_bytes,
        ..Default::default()
    };
    assert_eq!(
        run(&source, options),
        "(80, 147808829414345923316083210206383297601)\n"
    );
    reject(
        &source,
        ExecutionOptions {
            max_bigint_bytes: exact_bytes - 1,
            ..options
        },
        Kind::BigIntLimit,
    );
}

#[test]
fn decimal_lane_crosses_limb_boundaries_and_honors_exact_resource_caps() {
    for digits in [1_usize, 2, 9, 10, 18, 19, 37, 38, 400] {
        let x = "9".repeat(digits);
        let p = format!("1{}", "0".repeat(digits - 1));
        let source = format!("print({});", call([x.as_str(), "10"]));
        let options = ExecutionOptions {
            max_bigint_digits: digits.max(2),
            max_bigint_bytes: (2 * digits.div_ceil(9) + 2) * 4,
            ..Default::default()
        };
        assert_eq!(run(&source, options), format!("({}, {p})\n", digits - 1));
    }
}

#[test]
fn input_spans_and_budget_failures_are_atomic() {
    for (input, span, detail) in [
        ([0, 12], r#"bigint("0")"#, "positive value"),
        ([-33, 12], r#"bigint("-33")"#, "positive value"),
        ([99, 1], r#"bigint("1")"#, "base of at least two"),
        ([99, -3], r#"bigint("-3")"#, "base of at least two"),
    ] {
        let source = format!(r#"print("pending"); print({});"#, call(input));
        let error = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(&source[error.span.start..error.span.end], span);
        assert!(error.message.contains(detail));
    }
    let source = format!(r#"print("pending"); print({});"#, call([135980, 17]));
    reject(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 26,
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
fn static_types_tuple_indexing_and_user_shadowing() {
    let source = r#"
        pure funcra log(n:bigint,b:bigint)->tuple<bigint,bigint> {
            return bigint_log_split(n,b);
        }
        bind ans=log(bigint("290"),bigint("17"));
        print(ans[0],ans[1]);
    "#;
    assert_eq!(run(source, ExecutionOptions::default()), "2 289\n");
    let overridden = "pure funcra bigint_log_split(i:integer)->integer { return i+1; } print(bigint_log_split(7));";
    assert_eq!(run(overridden, ExecutionOptions::default()), "8\n");
    for expr in [
        r#"bigint_log_split(bigint("5"))"#,
        r#"bigint_log_split(bigint("5"),2)"#,
        r#"bigint_log_split(x:bigint("5"),base:bigint("2"))"#,
    ] {
        assert!(
            scarp::compile(&format!("print({expr});")).is_err(),
            "{expr}"
        );
    }
}
