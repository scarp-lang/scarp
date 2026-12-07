use scarp::{
    diagnostics::{DiagnosticKind, Span},
    lexer::{lex, TokenKind},
};

#[test]
fn long_verbatim_utf8_keeps_bytes_without_treating_unicode_separators_as_line_endings() {
    let body = "नमस्ते 🌍 café e\u{301}\u{2028}\u{0085}".repeat(2048);
    let source = format!("\"{body}\"; token");
    let tokens = lex(&source).unwrap();
    assert_eq!(tokens[0].kind, TokenKind::String(body.clone()));
    assert_eq!(tokens[0].span, Span::new(0, body.len() + 2));
    assert_eq!(tokens[1].kind, TokenKind::Semicolon);
    assert_eq!(tokens[1].span.start, body.len() + 2);
}

#[test]
fn escape_boundaries_keep_all_plain_runs_between_decoded_scalars() {
    let source = r#""\u{1F680}नमस्ते\"शब्द\\\n🌍\t\r\u{0}終" "#;
    let tokens = lex(source).unwrap();
    assert_eq!(
        tokens[0].kind,
        TokenKind::String("🚀नमस्ते\"शब्द\\\n🌍\t\r\0終".into())
    );
    assert_eq!(tokens[0].span, Span::new(0, source.trim_end().len()));
}

#[test]
fn invalid_escaped_unicode_scalar_stays_one_whole_byte_span() {
    let prefix = "\"valid 🌍".to_owned() + &"हिंदी".repeat(8192);
    let source = format!("{prefix}\\🚀 next\"");
    let error = lex(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::InvalidEscape);
    assert_eq!(
        error.span,
        Span::new(prefix.len(), prefix.len() + "\\🚀".len())
    );
    assert_eq!(&source[error.span.start..error.span.end], "\\🚀");
}

#[test]
fn late_raw_eof_and_crlf_keep_the_previous_unterminated_ranges() {
    let prefix = "\"plain 🌍".to_owned() + &"x".repeat(32_768);
    for ending in ["", "\r\n", "\n", "\r", "\\", "\\\r\n"] {
        let source = format!("{prefix}{ending}");
        let error = lex(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::UnterminatedString);
        let expected_end = prefix.len() + usize::from(ending.starts_with('\\'));
        assert_eq!(error.span, Span::new(0, expected_end), "{ending:?}");
    }
}

#[test]
fn ordinary_text_evaluates_with_adjacent_unicode_and_simple_escapes() {
    let source = r#"print("one\tα\\" + "🌍\u{1F680}\nend");"#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, "one\tα\\🌍🚀\nend\n".as_bytes());
}
