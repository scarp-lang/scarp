use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};
use std::fmt::Write as _;

fn run(source: &str, options: ExecutionOptions) -> String {
    let mut out = Vec::new();
    scarp::run_with_options(source, &mut out, options).unwrap();
    String::from_utf8(out).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: Kind) -> scarp::diagnostics::Diagnostic {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut stdout, &mut stderr, options).unwrap_err()
    else {
        panic!("expected a language diagnostic");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert!(stdout.is_empty() && stderr.is_empty());
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    error
}

#[test]
fn floor_division_matches_an_independent_small_integer_reference() {
    // Euclidean division of a by abs(b) gives a nonnegative residue.
    // Reflect a for negative b so that quotient floor and remainder sign
    // are independently obtained without correcting a truncating quotient.
    for first in (-31_i64..=31).step_by(6) {
        let mut source = String::new();
        let mut expected = String::new();
        for a in first..=(first + 5).min(31) {
            for b in (-27_i64..=27).filter(|&x| x != 0) {
                let (q, r) = if b < 0 {
                    ((-a).div_euclid(-b), -(-a).rem_euclid(-b))
                } else {
                    (a.div_euclid(b), a.rem_euclid(b))
                };
                writeln!(
                    source,
                    r#"print(bigint_floor_divmod(bigint("{a}"),bigint("{b}")));"#
                )
                .unwrap();
                writeln!(expected, "({q}, {r})").unwrap();
            }
        }
        assert_eq!(
            run(&source, ExecutionOptions::default()),
            expected,
            "from {first}"
        );
    }
}

#[test]
fn owned_division_buffers_handle_full_carry_and_borrow_and_leave_inputs_unchanged() {
    let source = r#"
        pure funcra f(a:bigint,b:bigint)->tuple<bigint,bigint> { return bigint_floor_divmod(a,b); }
        bind b=bigint("1000000000");
        bind a=bigint("-999999999999999999");
        print(f(a,b),f(-a,-b));
        bind c=bigint("1000000000000000000000000000000000000");
        bind l=bigint("-999999999999999999999999999999999999999999999999999999");
        bind pair:tuple<bigint,bigint>=f(l,c);
        print(pair,pair[0]*c+pair[1]==l);
        print(f(bigint("-1"),c),f(bigint("1"),-c));
        print(f(bigint("0"),-c),f(-c,c));
        print(a,b,c,l);
    "#;
    assert_eq!(
        run(source, ExecutionOptions::default()),
        concat!(
            "(-1000000000, 1) (-1000000000, -1)\n",
            "(-1000000000000000000, 1) true\n",
            "(-1, 999999999999999999999999999999999999) ",
            "(-1, -999999999999999999999999999999999999)\n",
            "(0, 0) (-1, 0)\n",
            "-999999999999999999 1000000000 1000000000000000000000000000000000000 ",
            "-999999999999999999999999999999999999999999999999999999\n",
        )
    );
}

#[test]
fn existing_division_modulo_and_divmod_remain_truncating() {
    let source = r#"
        bind a=bigint("-15"); bind b=bigint("4");
        print(bigint_divmod(a,b), a/b, a%b, bigint_floor_divmod(a,b));
        print(bigint_divmod(-a,-b), (-a)/(-b), (-a)%(-b), bigint_floor_divmod(-a,-b));
    "#;
    assert_eq!(
        run(source, ExecutionOptions::default()),
        "(-3, -3) -3 -3 (-4, 1)\n(-3, 3) -3 3 (-4, -1)\n"
    );
}

#[test]
fn zero_divisor_and_output_limits_never_publish_either_stream() {
    let zero = r#"print("queued नमस्ते"); eprint("also queued"); print(bigint_floor_divmod(bigint("-7"),bigint("0")));"#;
    let error = reject(zero, ExecutionOptions::default(), Kind::DivisionByZero);
    assert_eq!(&zero[error.span.start..error.span.end], r#"bigint("0")"#);

    let source = r#"print("queued"); eprint("also queued"); print(bigint_floor_divmod(bigint("-1234567890123456789"),bigint("2345678901")));"#;
    reject(
        source,
        ExecutionOptions {
            max_tuple_bytes: 0,
            ..ExecutionOptions::default()
        },
        Kind::TupleAllocation,
    );
    reject(
        source,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 75,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
        Kind::ExecutionLimit,
    );
    reject(
        source,
        ExecutionOptions {
            max_bigint_bytes: 20,
            ..ExecutionOptions::default()
        },
        Kind::BigIntLimit,
    );
}

#[test]
fn floor_divmod_type_and_arity_are_checked_but_user_functions_can_shadow() {
    for args in [
        r#"bigint("1")"#,
        r#"bigint("1"), 2"#,
        r#"2, bigint("1")"#,
        r#"left:bigint("1"),right:bigint("2")"#,
        r#"bigint("1"), bigint("2"), bigint("3")"#,
    ] {
        let source = format!("print(bigint_floor_divmod({args}));");
        let error = scarp::compile(&source).unwrap_err();
        assert!(
            matches!(error.kind, Kind::TypeMismatch | Kind::CallArguments),
            "{error:?}"
        );
    }
    let source="pure funcra bigint_floor_divmod(n:integer)->integer { return n+1; } print(bigint_floor_divmod(5));";
    assert_eq!(run(source, ExecutionOptions::default()), "6\n");
}
