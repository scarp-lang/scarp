use scarp::{diagnostics::DiagnosticKind, lexer::TokenKind};

fn unexpected_after_print_argument(token: &str) -> String {
    let source = format!("// हिन्दी 🧪\nprint(1 {token});");
    let error = scarp::parse(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
    assert_eq!(&source[error.span.start..error.span.end], token);
    error.message
}

#[test]
fn preview_omits_long_payload_and_preserves_the_whole_span() {
    let many = "7".repeat(65536);
    for (token, label) in [
        (format!("identifier_{many}"), "identifier"),
        (many.clone(), "integer"),
        (format!("0.{many}"), "float"),
        (format!("0.{many}d"), "decimal"),
    ] {
        let message = unexpected_after_print_argument(&token);
        assert!(message.contains(&format!("found {label}(")));
        assert!(message.ends_with("…)"));
        assert!(message.len() < 120, "{label}");
    }
}

#[test]
fn string_preview_does_not_split_utf8_and_quotes_control_characters() {
    let prefix = format!("{}\\n", "a".repeat(62));
    let message = unexpected_after_print_argument(&format!("\"{prefix}🧪UNSHOWN\""));
    assert_eq!(
        message,
        format!("expected ')', found string(\"{prefix}\"…)")
    );
    let message = unexpected_after_print_argument(&format!("\"{}🧪UNSHOWN\"", "a".repeat(62)));
    assert_eq!(
        message,
        format!("expected ')', found string(\"{}\"…)", "a".repeat(62))
    );
}

#[test]
fn short_tokens_and_public_lexer_display_keep_existing_spelling() {
    let exact = "x".repeat(64);
    for (token, spelling) in [
        ("name".to_owned(), "identifier(name)".to_owned()),
        ("12".to_owned(), "integer(12)".to_owned()),
        ("1.25".to_owned(), "float(1.25)".to_owned()),
        ("1.25d".to_owned(), "decimal(1.25)".to_owned()),
        ("\"hi\\t\"".to_owned(), "string(\"hi\\t\")".to_owned()),
        (exact.clone(), format!("identifier({exact})")),
    ] {
        assert_eq!(
            unexpected_after_print_argument(&token),
            format!("expected ')', found {spelling}")
        );
    }
    let long = "z".repeat(100);
    assert_eq!(
        TokenKind::Identifier(long.clone()).to_string(),
        format!("identifier({long})")
    );
    assert_eq!(
        scarp::parse("print(1").unwrap_err().message,
        "expected ')', found <eof>"
    );
}
