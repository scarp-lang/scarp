use scarp::{
    diagnostics::{DiagnosticKind, Span},
    lexer::{lex, Token, TokenKind},
};

#[test]
fn every_unicode_whitespace_scalar_retains_exact_byte_positions() {
    let all_whitespace: Vec<_> = (0..=char::MAX as u32)
        .filter_map(char::from_u32)
        .filter(|ch| ch.is_whitespace())
        .collect();
    assert_eq!(all_whitespace.len(), 25);
    for ch in all_whitespace {
        let source = format!("\u{feff} \t\u{000b}\r\n{ch} \u{000c}\tname{ch}\t\r\n");
        let start = source.find("name").unwrap();
        assert_eq!(
            lex(&source).unwrap(),
            [
                Token {
                    kind: TokenKind::Identifier("name".into()),
                    span: Span::new(start, start + 4),
                },
                Token {
                    kind: TokenKind::Eof,
                    span: Span::new(source.len(), source.len()),
                },
            ],
            "{ch:?}"
        );
    }
}

#[test]
fn non_whitespace_nearby_scalars_and_mid_file_bom_remain_errors() {
    for ch in [
        '\u{001c}', '\u{007f}', '\u{0080}', '\u{200b}', '\u{feff}', '🧪',
    ] {
        let source = format!(" \t\u{000b}\r\n\u{2003} \r\n{ch}");
        let error = lex(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::InvalidCharacter, "{ch:?}");
        assert_eq!(
            error.span,
            Span::new(source.len() - ch.len_utf8(), source.len())
        );
    }
}

#[test]
fn whitespace_runs_do_not_consume_comment_or_string_bodies() {
    let source = " \t\u{000b}\r\n\u{00a0}\t/* comment */ \tprint(\"हाँ  🧪\");";
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(output, "हाँ  🧪\n".as_bytes());
}

#[test]
fn megabyte_of_whitespace_before_source_keeps_full_offsets() {
    let pad = " \t\u{000b}\r\n".repeat(250_000);
    let source = format!("{pad}print(3);");
    let tokens = lex(&source).unwrap();
    assert_eq!(tokens.len(), 6);
    assert_eq!(tokens[0].span, Span::new(pad.len(), pad.len() + 5));
    assert_eq!(
        tokens.last().unwrap().span,
        Span::new(source.len(), source.len())
    );
}
