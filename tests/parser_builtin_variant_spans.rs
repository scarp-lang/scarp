use scarp::{ast::Statement, diagnostics::DiagnosticKind};

#[test]
fn synthesized_variants_keep_complete_distinct_payload_type_spans() {
    let source = "// हिंदी 🎯\n        bind option_value = new option<tuple<integer,string>>::None();\n        bind result_value = new result<tuple<boolean,integer>,array<float,2>>::Ok((true,1));";
    let tree = scarp::parse(source).unwrap();
    let mut found = Vec::new();
    for statement in &tree.statements {
        let Statement::Variant(variant) = statement else {
            continue;
        };
        for case in &variant.cases {
            if let Some(payload) = &case.payload {
                found.push((
                    case.name.as_str(),
                    &source[payload.span.start..payload.span.end],
                ));
            }
        }
    }
    assert_eq!(
        found,
        [
            ("Some", "tuple<integer,string>"),
            ("Ok", "tuple<boolean,integer>"),
            ("Err", "array<float,2>"),
        ]
    );
}

#[test]
fn undefined_result_error_payload_uses_its_own_utf8_byte_span() {
    let source = "// हिंदी 🎯\nbind x = new result<integer, record Missing>::Ok(1);";
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::RecordDefinition);
    assert_eq!(error.message, "unknown record \"Missing\"");
    let start = source.find("record Missing").unwrap();
    assert_eq!(error.span.start, start);
    assert_eq!(error.span.end, start + "record Missing".len());
}

#[test]
fn a_missing_nested_option_type_keeps_the_whole_option_payload_span() {
    let source = "bind x = new option<list<record Missing>>::None();";
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::RecordDefinition);
    assert_eq!(
        &source[error.span.start..error.span.end],
        "list<record Missing>"
    );
}
