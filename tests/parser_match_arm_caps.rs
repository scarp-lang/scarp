use scarp::{
    ast::{MatchLiteral, Statement},
    diagnostics::DiagnosticKind,
};

fn match_head(count: usize) -> String {
    let cases: String = (0..count)
        .map(|index| format!("case {index} {{}} "))
        .collect();
    format!("// हिन्दी 🌍\r\nmatch on 99 {{ {cases}")
}

#[test]
fn exactly_33_scalar_match_arms_resolves_and_executes_wildcard() {
    let source = match_head(32) + "case _ { print(7); } }";
    let ast = scarp::parse(&source).unwrap();
    let Statement::Match(statement) = &ast.statements[0] else {
        panic!("expected match");
    };
    assert_eq!(statement.arms.len(), 33);
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"7\n");
}

#[test]
fn excess_arms_point_at_complete_labels_without_inspecting_their_values() {
    let big = format!("\"{}\"", "नमस्ते 🌍".repeat(14_000));
    for label in [
        big.as_str(),
        "- 9223372036854775808",
        "- 9223372036854775809",
        "9223372036854775808",
        "_",
        "VariantName",
    ] {
        let prefix = match_head(33) + "case ";
        let source = format!("{prefix}{label} {{}} }}");
        let error = scarp::parse(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::MatchCoverage, "{label}");
        assert_eq!(error.message, "match supports at most 33 arms");
        assert_eq!(error.span.start, prefix.len());
        assert_eq!(error.span.end, prefix.len() + label.len());
        assert_eq!(&source[error.span.start..error.span.end], label);
    }
}

#[test]
fn in_budget_labels_keep_original_integer_checks_and_decoded_text() {
    for label in ["9223372036854775808", "-9223372036854775809"] {
        let prefix = match_head(32) + "case ";
        let source = format!("{prefix}{label} {{}} }}");
        let error = scarp::parse(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::InvalidInteger);
        assert_eq!(&source[error.span.start..error.span.end], label);
    }

    let source = r#"match on "नमस्ते🚀" { case "नमस्ते\u{1F680}" { print(9); } case _ {} }"#;
    let ast = scarp::parse(source).unwrap();
    let Statement::Match(statement) = &ast.statements[0] else {
        panic!("expected string match");
    };
    assert!(
        matches!(&statement.arms[0].literal, Some(MatchLiteral::Text(value)) if value == "नमस्ते🚀")
    );
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"9\n");
}
