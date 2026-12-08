use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};

fn execute(source: &str) -> String {
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn inclusive_cases_support_edges_cross_zero_and_contextual_through() {
    let source = r#"
        pure funcra through(n: integer) -> integer {
            match on n {
                case -9223372036854775808 through -2 { return -1; }
                case -1 through 1 { return 0; }
                case 2 through 9223372036854775807 { return 1; }
                case _ { return 9; }
            }
        }
        print(through(-9223372036854775808), through(-2), through(-1));
        print(through(0), through(1), through(2), through(9223372036854775807));
        variant Choice { through, other }
        match on new Choice::through() {
            case through { print("named"); }
            case _ { print("unexpected"); }
        }
    "#;
    assert_eq!(execute(source), "-1 -1 0\n0 0 1 1\nnamed\n");
}

#[test]
fn full_width_cases_are_exact_beyond_signed_and_unsigned_word_limits() {
    let source = r#"
        pure funcra classify(value:u128) -> integer {
            match on value {
                case 0 through 0xffffffffffffffff { return 0; }
                case 18446744073709551616 through 0x7fffffffffffffffffffffffffffffff { return 1; }
                case 0x80000000000000000000000000000000 through 0xffffffffffffffffffffffffffffffff { return 2; }
                case _ { return -1; }
            }
        }
        print(classify(to_u128(0)), classify(to_u128(bigint("18446744073709551616"))),
              classify(to_u128(bigint("340282366920938463463374607431768211455"))));
        match on to_i128(bigint("-170141183460469231731687303715884105728")) {
            case -0x80000000000000000000000000000000 through -9223372036854775809 { print("wide signed"); }
            case _ { print("unexpected"); }
        }
        match on to_u8(42) {
            case 0b101010 through 0x2a { print("one value"); }
            case _ { print("unexpected"); }
        }
    "#;
    assert_eq!(execute(source), "0 1 2\nwide signed\none value\n");
}

#[test]
fn overlapping_intervals_and_singletons_blame_the_first_source_overlap() {
    for (first, second) in [
        ("-10 through -5", "-5 through 0"),
        ("-10 through 10", "-3 through 3"),
        ("2", "0 through 2"),
        ("5 through 7", "7"),
        ("0b0 through 0x00", "-0"),
        ("2 through 8", "2 through 8"),
    ] {
        let source =
            format!("// नमस्ते\nmatch on 0 {{ case {first} {{}} case {second} {{}} case _ {{}} }}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, Kind::MatchCoverage, "{source}: {error:?}");
        assert!(error.message.contains("overlaps"));
        assert_eq!(&source[error.span.start..error.span.end], second);
        assert_eq!(error.related.len(), 1);
        let span = error.related[0].span;
        assert_eq!(&source[span.start..span.end], first);
    }

    let source = "match on to_u8(0) { case 5 through 8 {} case 1 through 4 {} case 2 through 5 {} case _ {} }";
    let error = scarp::compile(source).unwrap_err();
    let first = error.related[0].span;
    assert_eq!(&source[first.start..first.end], "5 through 8");
}

#[test]
fn range_errors_carry_the_bad_endpoint_and_keep_source_utf8_spans() {
    for (subject, cases, primary, expected) in [
        ("to_u8(0)", "-1 through 1", "-1", Kind::InvalidInteger),
        ("to_i8(0)", "-1 through 128", "128", Kind::InvalidInteger),
        (
            "0",
            "0 through 9223372036854775808",
            "9223372036854775808",
            Kind::InvalidInteger,
        ),
        (
            "to_i128(0)",
            "-170141183460469231731687303715884105729 through 0",
            "-170141183460469231731687303715884105729",
            Kind::InvalidInteger,
        ),
        (
            "to_u128(0)",
            "0 through 340282366920938463463374607431768211456",
            "340282366920938463463374607431768211456",
            Kind::InvalidInteger,
        ),
        ("0", "4 through -2", "-2", Kind::MatchCoverage),
        ("0", "0 through missing", "missing", Kind::UnexpectedToken),
        ("\"text\"", "0 through 2", "0 through 2", Kind::TypeMismatch),
    ] {
        let source = format!("// नमस्ते\nmatch on {subject} {{ case {cases} {{}} case _ {{}} }}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, expected, "{source}: {error:?}");
        assert_eq!(
            &source[error.span.start..error.span.end],
            primary,
            "{source}"
        );
        if cases == "4 through -2" {
            let earlier = error.related[0].span;
            assert_eq!(&source[earlier.start..earlier.end], "4");
        }
    }
}

#[test]
fn disjoint_unsorted_adjacent_cases_preserve_existing_wildcard_and_native_limits() {
    let source = r#"
        match on 20 {
            case 20 through 25 { print("upper"); }
            case 10 through 19 { print("lower"); }
            case 9 { print("below"); }
            case _ { print("other"); }
        }
    "#;
    assert_eq!(execute(source), "upper\n");
    let compiled = scarp::compile(source).unwrap();
    assert_eq!(
        scarp::c_backend::emit_program(&compiled).unwrap_err().kind,
        Kind::NativeUnsupported
    );

    let total = r#"match on to_u8(255) { case 0 through 255 { print("all"); } }"#;
    assert_eq!(execute(total), "all\n");
    let incomplete = r#"match on to_u8(0) { case 0 through 254 {} }"#;
    assert_eq!(
        scarp::compile(incomplete).unwrap_err().kind,
        Kind::MatchCoverage
    );
    let named_range = "match on false { case 0 through 1 {} case _ {} }";
    assert_eq!(
        scarp::compile(named_range).unwrap_err().kind,
        Kind::VariantCase
    );
    let followed = "match on 0 { case _ {} case 0 through 2 {} }";
    assert_eq!(
        scarp::compile(followed).unwrap_err().kind,
        Kind::MatchCoverage
    );
}

#[test]
fn range_meter_charges_both_bounds_and_retains_source_order() {
    let source = |arms: &str| {
        format!(
            r#"
        print("queued");
        match on 10 {{ {arms} case _ {{ print("fallback"); }} }}
    "#
        )
    };
    let first = source(
        r#"case 9 through 12 { print("hit"); } case 1 through 2 { print("no"); } case 3 { print("no"); }"#,
    );
    let last = source(
        r#"case 1 through 2 { print("no"); } case 3 { print("no"); } case 9 through 12 { print("hit"); }"#,
    );
    let run = |source: &str, max_steps| {
        let limits = ExecutionLimits {
            max_steps,
            ..ExecutionLimits::default()
        };
        let options = ExecutionOptions {
            limits,
            ..ExecutionOptions::default()
        };
        let mut bytes = Vec::new();
        let result = scarp::run_with_options(source, &mut bytes, options);
        if let Err(RunError::Diagnostic(error)) = &result {
            assert_eq!(error.kind, Kind::ExecutionLimit);
            assert!(bytes.is_empty());
        }
        (result.is_ok(), bytes)
    };
    let threshold = |source| (0..100).find(|&steps| run(source, steps).0).unwrap();
    let steps = threshold(&first);
    assert_eq!(threshold(&last), steps + 3);
    assert_eq!(run(&first, steps), (true, b"queued\nhit\n".to_vec()));
    assert_eq!(run(&last, steps + 2), (false, Vec::new()));
}

#[test]
fn intervals_do_not_expand_and_the_subject_only_runs_once() {
    let source = r#"
        funcra compute() -> u128 {
            print("once");
            return to_u128(bigint("340282366920938463463374607431768211455"));
        }
        match on compute() {
            case 0 through 340282366920938463463374607431768211455 { print("all"); }
            case _ { print("unexpected"); }
        }
    "#;
    assert_eq!(execute(source), "once\nall\n");
}
