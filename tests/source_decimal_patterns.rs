use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionLimits, ExecutionOptions, RunError};

fn output(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn exact_literals_and_cross_scale_intervals_preserve_decimal_values() {
    let source = r#"
        pure funcra classify(price:decimal) -> string {
            match on price {
                case -9999999999999999999999999999.0d through -0.000000000000000001d { return "negative"; }
                case -0.000d { return "zero"; }
                case 0.000000000000000001d through 0.299999999999999999d { return "below"; }
                case 0.300000000000000000d { return "exact"; }
                case 0.300000000000000001d through 9999999999999999999999999999.0d { return "above"; }
                case _ { return "other"; }
            }
        }
        print(classify(-0.000000000000000001d), classify(0.0d));
        print(classify(0.299999999999999999d), classify(0.1d + 0.2d));
        print(classify(0.300000000000000001d), classify(9999999999999999999999999999.0d));
    "#;
    assert_eq!(output(source), "negative zero\nbelow exact\nabove above\n");
}

#[test]
fn enclosing_interval_uses_exact_order_at_the_high_precision_boundary() {
    let source = r#"
        pure funcra classify(n:decimal) -> integer {
            match on n {
                case 99999999999999999999999999.90d through 99999999999999999999999999.98d { return 1; }
                case 99999999999999999999999999.99d { return 2; }
                case _ { return 3; }
            }
        }
        print(classify(99999999999999999999999999.90d),
              classify(99999999999999999999999999.98d),
              classify(99999999999999999999999999.99d),
              classify(99999999999999999999999999.89d));
        match on 0.01d {
            case 0.0100d through 0.01d { print("singleton"); }
            case _ { print("miss"); }
        }
    "#;
    assert_eq!(output(source), "1 1 2 3\nsingleton\n");
}

#[test]
fn normalized_aliases_and_overlaps_have_both_precise_source_spans() {
    for (prior, new, overlap) in [
        ("-0.0d", "0.000d", false),
        ("1.20d", "1.2d", false),
        ("-0.03d through -0.01d", "-0.0100d", true),
        ("-0.1d", "-0.2d through -0.1d", true),
        ("0.1d through 0.2d", "0.2d through 0.3d", true),
        ("-0.1d through 0.1d", "-0.02d through 0.02d", true),
        ("5.0d through 9.0d", "6.1d through 6.2d", true),
    ] {
        let source =
            format!("// नमस्ते\nmatch on 0.0d {{ case {prior} {{}} case {new} {{}} case _ {{}} }}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, Kind::MatchCoverage);
        assert!(error
            .message
            .contains(if overlap { "overlaps" } else { "duplicate" }));
        assert_eq!(&source[error.span.start..error.span.end], new);
        assert_eq!(error.related.len(), 1);
        let first = error.related[0].span;
        assert_eq!(&source[first.start..first.end], prior);
    }
}

#[test]
fn type_precision_and_syntax_fail_at_the_responsible_case_or_endpoint() {
    for (subject, pattern, selected, kind) in [
        ("0.0d", "1", "1", Kind::TypeMismatch),
        ("0", "-1.2d", "-1.2d", Kind::TypeMismatch),
        ("0.0d", "1 through 2.0d", "2.0d", Kind::UnexpectedToken),
        ("0.0d", "1.0d through 2", "2", Kind::UnexpectedToken),
        ("0.0d", "1.0d through 2.0", "2.0", Kind::UnexpectedToken),
        (
            "0.0d",
            "0.0000000000000000001d",
            "0.0000000000000000001d",
            Kind::DecimalLimit,
        ),
        (
            "0.0d",
            "0.0d through -10000000000000000000000000000.0d",
            "-10000000000000000000000000000.0d",
            Kind::DecimalLimit,
        ),
        ("0.0d", "1.0d through -2.0d", "-2.0d", Kind::MatchCoverage),
        (
            "0.0d",
            "0.0d through no_bound",
            "no_bound",
            Kind::UnexpectedToken,
        ),
        ("0.0d", "\"decimal\"", "\"decimal\"", Kind::TypeMismatch),
    ] {
        let source = format!("// नमस्ते\nmatch on {subject} {{ case {pattern} {{}} case _ {{}} }}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, kind, "{source}: {error:?}");
        assert_eq!(
            &source[error.span.start..error.span.end],
            selected,
            "{source}"
        );
    }
}

#[test]
fn wildcard_and_native_gate_are_unchanged_and_subject_runs_once() {
    for source in [
        "match on 0.0d { case 2.0d {} }",
        "match on 0.0d { case _ {} case 2.0d {} }",
    ] {
        assert_eq!(
            scarp::compile(source).unwrap_err().kind,
            Kind::MatchCoverage
        );
    }
    let source = r#"
        funcra read() -> decimal {
            print("once");
            return 0.17d;
        }
        match on read() {
            case 0.23d through 0.45d { print("unexpected"); }
            case 0.1d through 0.2d { print("selected"); }
            case _ { print("unexpected"); }
        }
    "#;
    assert_eq!(output(source), "once\nselected\n");
    let compiled = scarp::compile(source).unwrap();
    assert_eq!(
        scarp::c_backend::emit_program(&compiled).unwrap_err().kind,
        Kind::NativeUnsupported
    );
    assert_eq!(output("match on 5.1d { case _ { print(3); } }"), "3\n");
}

#[test]
fn scalar_meter_preserves_fixed_bounds_and_keeps_queued_output_private() {
    let run = |cases: &str, max_steps| {
        let source =
            format!(r#"print("queued"); match on 0.2d {{ {cases} case _ {{ print("no"); }} }}"#);
        let limits = ExecutionLimits {
            max_steps,
            ..ExecutionLimits::default()
        };
        let options = ExecutionOptions {
            limits,
            ..ExecutionOptions::default()
        };
        let mut bytes = Vec::new();
        match scarp::run_with_options(&source, &mut bytes, options) {
            Ok(_) => {
                assert_eq!(bytes, b"queued\nok\n");
                true
            }
            Err(RunError::Diagnostic(error)) => {
                assert_eq!(error.kind, Kind::ExecutionLimit);
                assert!(bytes.is_empty());
                false
            }
            Err(error) => panic!("unexpected result: {error:?}"),
        }
    };
    let first =
        r#"case 0.1d through 0.3d { print("ok"); } case -1.0d through 0.0d {} case 0.9d {}"#;
    let last = r#"case -1.0d through 0.0d {} case 0.9d {} case 0.1d through 0.3d { print("ok"); }"#;
    let threshold = |cases| (0..100).find(|&steps| run(cases, steps)).unwrap();
    let steps = threshold(first);
    assert_eq!(threshold(last), steps + 3);
    assert!(!run(last, steps + 2));
}
