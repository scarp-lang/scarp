use scarp::diagnostics::DiagnosticKind;

fn execute(source: &str) -> String {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

#[test]
fn every_supported_integer_type_checks_exact_extrema() {
    let types = [
        ("integer", 64, true),
        ("i8", 8, true),
        ("u8", 8, false),
        ("i16", 16, true),
        ("u16", 16, false),
        ("i32", 32, true),
        ("u32", 32, false),
        ("i64", 64, true),
        ("u64", 64, false),
        ("isize", 64, true),
        ("usize", 64, false),
        ("i128", 128, true),
        ("u128", 128, false),
    ];
    for (kind, width, signed) in types {
        let limit = 1_u128 << (width - 1);
        let max = if signed {
            limit - 1
        } else {
            u128::MAX >> (128 - width)
        };
        let min = if signed {
            format!("-{limit}")
        } else {
            "0".into()
        };
        let split = if signed { 1 } else { limit };
        let middle = if signed {
            "-1".into()
        } else {
            (split - 1).to_string()
        };
        let zero_arm = if signed { "case -0 { return 3; }" } else { "" };
        let argument = |value: &str| {
            if kind == "integer" {
                value.to_owned()
            } else {
                format!(r#"to_{kind}(bigint("{value}"))"#)
            }
        };
        let source = format!(
            r#"
            pure funcra classify(n:{kind}) -> integer {{
                match on n {{
                    case {split} through {max} {{ return 2; }}
                    {zero_arm}
                    case {min} through {middle} {{ return 1; }}
                }}
            }}
            print(classify({}), classify({}), classify({}), classify({}));
            "#,
            argument(&min),
            argument(&middle),
            argument(&split.to_string()),
            argument(&max.to_string())
        );
        assert_eq!(execute(&source), "1 1 2 2\n", "{kind}");
    }
}

#[test]
fn first_uncovered_value_is_exact_for_prefix_internal_and_suffix_gaps() {
    for (kind, cases, gap) in [
        ("i8", "case -127 through 127 {}", "-128"),
        ("i8", "case -128 through -2 {} case 0 through 127 {}", "-1"),
        ("i8", "case 1 through 127 {} case -128 through -1 {}", "0"),
        ("i8", "case -128 through 126 {}", "127"),
        ("u8", "case 1 through 255 {}", "0"),
        ("u8", "case 130 through 255 {} case 0 through 128 {}", "129"),
        ("u8", "case 0 through 254 {}", "255"),
        (
            "u128",
            "case 0 through 340282366920938463463374607431768211454 {}",
            "340282366920938463463374607431768211455",
        ),
        (
            "i128",
            "case -170141183460469231731687303715884105727 through 170141183460469231731687303715884105727 {}",
            "-170141183460469231731687303715884105728",
        ),
    ] {
        let statement = format!("match on to_{kind}(0) {{ {cases} }}");
        let source = format!("// नमस्ते\nprint(999);\n{statement}");
        let error = scarp::compile(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::MatchCoverage, "{source}");
        assert_eq!(
            error.message,
            format!("non-exhaustive {kind} match: {gap} is not covered")
        );
        assert_eq!(&source[error.span.start..error.span.end], statement);
    }
}

#[test]
fn runtime_keeps_written_order_and_does_not_require_generated_fallback_work() {
    let body = r#"case 64 through 255 { print("last"); }
                   case 0 through 63 { print("first"); }"#;
    let program = |tail| format!("match on to_u8(30) {{ {body} {tail} }} print(\"joining\");");
    let source = program("");
    let fallback = program(r#"case _ { print("unreachable"); }"#);
    let threshold = |program: &str| {
        (1..100)
            .find(|&max_steps| {
                let options = scarp::ExecutionOptions {
                    limits: scarp::ExecutionLimits {
                        max_steps,
                        ..scarp::ExecutionLimits::default()
                    },
                    ..scarp::ExecutionOptions::default()
                };
                scarp::run_with_options(program, &mut Vec::new(), options).is_ok()
            })
            .unwrap()
    };
    assert_eq!(threshold(&source), threshold(&fallback));
    assert_eq!(execute(&source), "first\njoining\n");
    assert_eq!(execute(&fallback), execute(&source));
}
