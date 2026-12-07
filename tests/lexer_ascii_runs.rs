use scarp::{
    diagnostics::{DiagnosticKind, Span},
    lexer::{lex, TokenKind},
};

#[test]
fn ascii_runs_finish_before_unicode_whitespace_and_keep_token_bytes() {
    let source = "\u{feff}長"; // A BOM is special only at byte zero.
    let diagnostic = lex(source).unwrap_err();
    assert_eq!(diagnostic.kind, DiagnosticKind::InvalidCharacter);
    assert_eq!(diagnostic.span, Span::new(3, source.len()));

    let source = "\u{feff}abc_90\u{a0}0Xc_F\u{2003}0b10_01\t12.50d\r\n9.1E-03 .field";
    let tokens = lex(source).unwrap();
    let expected = [
        ("abc_90", TokenKind::Identifier("abc_90".into())),
        ("0Xc_F", TokenKind::Integer("0Xc_F".into())),
        ("0b10_01", TokenKind::Integer("0b10_01".into())),
        ("12.50d", TokenKind::Decimal("12.50".into())),
        ("9.1E-03", TokenKind::Float("9.1E-03".into())),
        (".", TokenKind::Dot),
        ("field", TokenKind::Identifier("field".into())),
    ];
    assert_eq!(tokens.len(), expected.len() + 1);
    let mut previous_end = 0;
    for (token, (spelling, kind)) in tokens.iter().zip(expected) {
        assert_eq!(token.kind, kind);
        assert_eq!(&source[token.span.start..token.span.end], spelling);
        assert!(token.span.start >= previous_end);
        previous_end = token.span.end;
    }
    assert_eq!(
        tokens.last().unwrap().span,
        Span::new(source.len(), source.len())
    );
}

#[test]
fn line_comment_separator_policy_preserves_byte_offsets() {
    for delimiter in ["\n", "\r", "\r\n"] {
        let source = format!("// सूर्य\u{0085}x\u{2028}y{delimiter}bind name_7 = 0;");
        let tokens = lex(&source).unwrap();
        assert_eq!(tokens[0].kind, TokenKind::Identifier("bind".into()));
        assert_eq!(tokens[0].span.start, source.find("bind").unwrap());
        assert_eq!(tokens[1].kind, TokenKind::Identifier("name_7".into()));
    }
    let source = "// अंतिम 🌍\u{2028}still a comment";
    let tokens = lex(source).unwrap();
    assert_eq!(tokens.len(), 1);
    assert_eq!(tokens[0].kind, TokenKind::Eof);
    assert_eq!(tokens[0].span, Span::new(source.len(), source.len()));
}

#[test]
fn malformed_numeric_ascii_tails_stop_before_nonascii_scalars() {
    for (source, spelling, kind) in [
        ("12dfoo_90é", "12dfoo_90", DiagnosticKind::InvalidDecimal),
        ("3.125more.0é", "3.125more.0", DiagnosticKind::InvalidFloat),
        ("7e+é", "7e+", DiagnosticKind::InvalidFloat),
        ("9.é", "9.", DiagnosticKind::InvalidFloat),
        (".5é", ".5", DiagnosticKind::InvalidFloat),
    ] {
        let error = lex(source).unwrap_err();
        assert_eq!(error.kind, kind, "{source}");
        assert_eq!(error.span, Span::new(0, spelling.len()), "{source}");
        assert_eq!(&source[error.span.start..error.span.end], spelling);
    }
}

#[test]
fn long_ascii_runs_do_not_absorb_the_next_token_or_diagnostic() {
    let identifier = format!("x{}", "_A1".repeat(4096));
    let source = format!("{identifier}\u{a0}=17;");
    let tokens = lex(&source).unwrap();
    assert_eq!(tokens[0].kind, TokenKind::Identifier(identifier.clone()));
    assert_eq!(tokens[0].span, Span::new(0, identifier.len()));
    assert_eq!(tokens[1].kind, TokenKind::Equal);

    // The lexer reports a malformed exponent rather than copying a giant
    // candidate float payload or consuming the Unicode whitespace following it.
    let spelling = format!("1e9{}", "_Z".repeat(4096));
    let source = format!("{spelling}\u{2003}print(7);");
    let error = lex(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::InvalidFloat);
    assert_eq!(error.span, Span::new(0, spelling.len()));
}
