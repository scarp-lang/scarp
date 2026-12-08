use std::fmt::Write;

use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    ExecutionLimits, ExecutionOptions, RunError,
};

fn call(a: &str, n: &str, m: &str) -> String {
    format!("bigint_geometric_mod(bigint(\"{a}\"),bigint(\"{n}\"),bigint(\"{m}\"))")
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
fn exact_small_composite_and_unsigned_word_cases_match_direct_summation() {
    for m in [1_u64, 2, 3, 4, 8, 9, 17, 25, 1024, u64::MAX - 58, u64::MAX] {
        let mut source = String::new();
        let mut expected = String::new();
        let modulus = u128::from(m);
        for a in [
            -87_i128,
            -8,
            -2,
            -1,
            0,
            1,
            3,
            8,
            24,
            71,
            i128::from(u64::MAX),
        ] {
            let factor = a.rem_euclid(i128::from(m)) as u128;
            let (mut p, mut s) = (1 % modulus, 0);
            for n in 0..=19 {
                writeln!(
                    source,
                    "print({});",
                    call(&a.to_string(), &n.to_string(), &m.to_string())
                )
                .unwrap();
                writeln!(expected, "({p}, {s})").unwrap();
                // Independent oracle enumerates terms, rather than composing blocks.
                s = (s + p) % modulus;
                p = p * factor % modulus;
            }
        }
        assert_eq!(run(&source, ExecutionOptions::default()), expected);
    }
}

#[test]
fn signed_wide_modulus_uses_exact_cap_without_an_inverse() {
    let source = r#"
        pure funcra powers(a:bigint,n:bigint,m:bigint)->tuple<bigint,bigint> {
            return bigint_geometric_mod(a,n,m);
        }
        bind pair=powers(bigint("999999999999999999999999993"),bigint("37"),bigint("999999999999999999999999995"));
        print(pair[0],pair[1]);
        print(powers(bigint("-12"),bigint("13"),bigint("12000000000000000000000000000012")));
    "#;
    assert_eq!(
        run(source, ExecutionOptions { max_bigint_digits: 32, ..Default::default() }),
        "999999999999999862561046523 45812984491\n(11999999999999999893006794620940, 8230246567621)\n"
    );
}

#[test]
fn arbitrary_width_term_counts_use_decimal_limb_composition() {
    let source = r#"
        print(bigint_geometric_mod(bigint("-3"),
            bigint("1000000000000000000000000000000000000000000000000000000000000000003"),
            bigint("18446744073709551557")));
        print(bigint_geometric_mod(bigint("14"),
            bigint("1000000000000000000000000000000000000000006"),
            bigint("21000000000000000000000000000000")));
        print(bigint_geometric_mod(bigint("-12"),
            bigint("10000000000000000000000000000000000000000012"),
            bigint("12000000000000000000000000000012")));
    "#;
    assert_eq!(
        run(source, ExecutionOptions {
            max_bigint_digits: 67,
            limits: ExecutionLimits { max_steps: 20_000_000, ..Default::default() },
            ..Default::default()
        }),
        "(17602405926452010682, 211084536814385219)\n(17041905820369720458984382529536, 14233992755413055419921875579195)\n(10430223930538739104523655185892, 9351521236112404684267411139557)\n"
    );
}

#[test]
fn even_negative_unit_avoids_wide_products_and_remainder_scratch() {
    let count = format!("1{}", "0".repeat(80));
    let m = "8".repeat(73);
    let source = format!("print({});", call("-1", &count, &m));
    let exact_bytes = (count.len().div_ceil(9) + m.len().div_ceil(9) + 2) * 4;
    let options = ExecutionOptions {
        max_bigint_bytes: exact_bytes,
        ..Default::default()
    };
    assert_eq!(run(&source, options), "(1, 0)\n");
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
fn input_diagnostics_attribute_the_failing_argument_and_remain_atomic() {
    for (n, m, expected_span) in [
        ("-1", "7", r#"bigint("-1")"#),
        ("6", "0", r#"bigint("0")"#),
        ("6", "-7", r#"bigint("-7")"#),
    ] {
        let source = format!("print(\"pending\"); print({});", call("2", n, m));
        let error = reject(&source, ExecutionOptions::default(), Kind::NumericDomain);
        assert_eq!(&source[error.span.start..error.span.end], expected_span);
    }
    for expression in [
        r#"bigint_geometric_mod(bigint("1"),bigint("2"))"#,
        r#"bigint_geometric_mod(bigint("1"),2,bigint("3"))"#,
        r#"bigint_geometric_mod(a:bigint("1"),n:bigint("2"),m:bigint("3"))"#,
    ] {
        assert!(scarp::compile(&format!("print({expression});")).is_err());
    }
    assert_eq!(
        run(
            r#"
        pure funcra bigint_geometric_mod(n:integer)->integer { return n+1; }
        print(bigint_geometric_mod(2));
    "#,
            ExecutionOptions::default()
        ),
        "3\n"
    );
}

#[test]
fn output_tuple_and_work_limits_apply_without_committing_stdout() {
    let source = format!(
        "print(\"pending\"); print({});",
        call("-142", "4321", "719")
    );
    reject(
        &source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 75,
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
