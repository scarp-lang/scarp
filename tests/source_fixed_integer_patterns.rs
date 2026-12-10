use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn every_fixed_integer_subject_selects_its_exact_boundaries() {
    for (kind, low, high) in [
        ("i8", "-128", "127"),
        ("u8", "0", "255"),
        ("i16", "-32768", "32767"),
        ("u16", "0", "65535"),
        ("i32", "-2147483648", "2147483647"),
        ("u32", "0", "4294967295"),
        ("i64", "-9223372036854775808", "9223372036854775807"),
        ("u64", "0", "18446744073709551615"),
        ("isize", "-9223372036854775808", "9223372036854775807"),
        ("usize", "0", "18446744073709551615"),
        (
            "i128",
            "-170141183460469231731687303715884105728",
            "170141183460469231731687303715884105727",
        ),
        ("u128", "0", "340282366920938463463374607431768211455"),
    ] {
        let source = format!(
            r#"
            pure funcra name(value:{kind}) -> string {{
                match on value {{
                    case {low} {{ return "low"; }}
                    case {high} {{ return "high"; }}
                    case _ {{ return "inside"; }}
                }}
            }}
            print(name(to_{kind}(bigint("{low}"))));
            print(name(to_{kind}(bigint("{high}"))));
            print(name(to_{kind}(1)));
        "#
        );
        assert_eq!(output(&source), "low\nhigh\ninside\n", "{kind}");
    }
}

#[test]
fn wide_radix_spellings_match_and_different_high_words_do_not_alias() {
    let source = r#"
        match on to_u128(bigint("340282366920938463463374607431768211455")) {
            case 0xffffffffffffffff { print("low word only"); }
            case 0x7fffffffffffffffffffffffffffffff { print("signed max"); }
            case 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF { print("full width"); }
            case _ { print("other"); }
        }
        match on to_i128(bigint("-170141183460469231731687303715884105728")) {
            case -0x80000000000000000000000000000000 { print("signed min"); }
            case _ { print("other"); }
        }
        match on to_u8(0) {
            case -0 { print("canonical zero"); }
            case _ { print("other"); }
        }
    "#;
    assert_eq!(output(source), "full width\nsigned min\ncanonical zero\n");
}

#[test]
fn fixed_literal_ranges_are_checked_in_the_case_not_the_subject() {
    for (kind, literal) in [
        ("i8", "-129"),
        ("i8", "128"),
        ("u8", "-1"),
        ("u8", "0x100"),
        ("i64", "-9223372036854775809"),
        ("u64", "18446744073709551616"),
        ("i128", "-170141183460469231731687303715884105729"),
        ("i128", "170141183460469231731687303715884105728"),
        ("u128", "-340282366920938463463374607431768211455"),
        ("u128", "340282366920938463463374607431768211456"),
    ] {
        let source =
            format!("// नमस्ते\nmatch on to_{kind}(0) {{ case {literal} {{}} case _ {{}} }}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, Kind::InvalidInteger, "{source}: {error:?}");
        assert_eq!(&source[error.span.start..error.span.end], literal);
    }
}

#[test]
fn wide_duplicates_report_both_literal_spans_after_normalization() {
    for (kind, left, right) in [
        (
            "u128",
            "0xffffffffffffffffffffffffffffffff",
            "340282366920938463463374607431768211455",
        ),
        (
            "i128",
            "-0x80000000000000000000000000000000",
            "-170141183460469231731687303715884105728",
        ),
        ("u8", "-0", "0b0"),
        ("i16", "-10", "-0b1010"),
    ] {
        let source =
            format!("match on to_{kind}(0) {{ case {left} {{}} case {right} {{}} case _ {{}} }}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, Kind::MatchCoverage, "{source}: {error:?}");
        assert_eq!(&source[error.span.start..error.span.end], right);
        assert_eq!(error.related.len(), 1);
        let first = error.related[0].span;
        assert_eq!(&source[first.start..first.end], left);
    }
}

#[test]
fn fixed_type_patterns_keep_scalar_coverage_and_native_boundaries() {
    for (cases, expected) in [
        ("case 2 {}", Kind::MatchCoverage),
        ("case _ {} case 1 {}", Kind::MatchCoverage),
        ("case 2(x) {} case _ {}", Kind::VariantCase),
        (r#"case "2" {} case _ {}"#, Kind::TypeMismatch),
    ] {
        let source = format!("match on to_u128(1) {{ {cases} }}");
        assert_eq!(scarp::compile(&source).unwrap_err().kind, expected);
    }
    let program = scarp::compile("match on to_u8(7) { case 7 {} case _ {} }").unwrap();
    assert_eq!(
        scarp::c_backend::emit_program(&program).unwrap_err().kind,
        Kind::NativeUnsupported
    );
}

#[test]
fn fixed_match_uses_one_probe_per_considered_arm_and_is_atomic() {
    let program = |cases: &str| {
        format!(
            r#"
        bind value=to_u128(bigint("340282366920938463463374607431768211455"));
        print("queued");
        match on value {{ {cases} case _ {{ print("bad"); }} }}
    "#
        )
    };
    let match_case = r#"case 0xffffffffffffffffffffffffffffffff { print("ok"); }"#;
    let head = program(&format!(
        "{match_case} case 1 {{ print(\"bad\"); }} case 2 {{ print(\"bad\"); }}"
    ));
    let tail = program(&format!(
        "case 1 {{ print(\"bad\"); }} case 2 {{ print(\"bad\"); }} {match_case}"
    ));
    let run = |source: &str, max_steps| {
        let mut output = Vec::new();
        let limits = ExecutionLimits {
            max_steps,
            ..ExecutionLimits::default()
        };
        let options = ExecutionOptions {
            limits,
            ..ExecutionOptions::default()
        };
        let result = scarp::run_with_options(source, &mut output, options);
        if let Err(RunError::Diagnostic(ref error)) = result {
            assert_eq!(error.kind, Kind::ExecutionLimit);
            assert!(output.is_empty());
        }
        (result.is_ok(), output)
    };
    let threshold = |source| (0..1024).find(|&limit| run(source, limit).0).unwrap();
    let budget = threshold(&head);
    assert_eq!(threshold(&tail), budget + 2);
    assert_eq!(run(&head, budget), (true, b"queued\nok\n".to_vec()));
    assert_eq!(run(&tail, budget), (false, Vec::new()));
}

#[test]
fn fixed_subject_is_evaluated_once_before_dispatch() {
    let source = r#"
        funcra read() -> u64 {
            print("once");
            return to_u64(bigint("18446744073709551615"));
        }
        match on read() {
            case 3 { print("wrong"); }
            case 18446744073709551615 { print("matched"); }
            case _ { print("wrong"); }
        }
    "#;
    assert_eq!(output(source), "once\nmatched\n");
}
