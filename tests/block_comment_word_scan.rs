use scarp::{
    diagnostics::{DiagnosticKind, Span},
    lexer::{lex, TokenKind},
};

/// Reference scans characters rather than bytes or words. The initial
/// expected state is inside a comment after its two-byte opening delimiter.
fn reference_closed_end(source: &str) -> Option<usize> {
    let mut iter = source[2..].char_indices().peekable();
    let mut depth = 1;
    while let Some((_, ch)) = iter.next() {
        match (ch, iter.peek().map(|&(_, next)| next)) {
            ('/', Some('*')) => {
                depth += 1;
                iter.next();
            }
            ('*', Some('/')) => {
                depth -= 1;
                let (close, _) = iter.next().unwrap();
                if depth == 0 {
                    return Some(close + 3);
                }
            }
            _ => {}
        }
    }
    None
}

#[test]
fn every_small_marker_word_agrees_with_scalar_nesting_reference() {
    let alphabet = ['a', '/', '*', '🌙'];
    for width in 0..=7 {
        for mut id in 0usize..alphabet.len().pow(width) {
            let prefix = "x".repeat(id % 17);
            let mut source = format!("/*{prefix}");
            for _ in 0..width {
                source.push(alphabet[id % alphabet.len()]);
                id /= alphabet.len();
            }
            // End the potentially nested candidate and continue into an
            // unambiguous valid token, or deliberately leave it unterminated.
            source.push_str("*/x");
            if let Some(end) = reference_closed_end(&source) {
                let expected = lex(&source[end..]).map_err(|mut error| {
                    error.span.start += end;
                    error.span.end += end;
                    error
                });
                let actual = lex(&source);
                match (expected, actual) {
                    (Ok(mut expected), Ok(actual)) => {
                        for token in &mut expected {
                            token.span.start += end;
                            token.span.end += end;
                        }
                        assert_eq!(actual, expected, "{source:?}");
                    }
                    (Err(expected), Err(actual)) => assert_eq!(actual, expected, "{source:?}"),
                    (expected, actual) => panic!("{source:?}: {expected:?} != {actual:?}"),
                }
            } else {
                let error = lex(&source).unwrap_err();
                assert_eq!(error.kind, DiagnosticKind::UnterminatedBlockComment);
                assert_eq!(error.span, Span::new(0, 2), "{source:?}");
            }
        }
    }
}

#[test]
fn markers_straddling_every_word_alignment_keep_exact_unicode_byte_spans() {
    for length in 0..=64 {
        let fill = "é🌐\r\n".repeat(65) + &"x".repeat(length);
        let closed = format!("/*{fill}/*{fill}*/*{fill}*/println(42);");
        let expected = closed.find("println").unwrap();
        assert_eq!(reference_closed_end(&closed), Some(expected));
        let tokens = lex(&closed).unwrap();
        assert_eq!(tokens[0].kind, TokenKind::Identifier("println".into()));
        assert_eq!(tokens[0].span, Span::new(expected, expected + 7));
        assert_eq!(tokens[2].kind, TokenKind::Integer("42".into()));
        for incomplete in [
            format!("/*{fill}/*{fill}*"),
            format!("/*{fill}/*{fill}*/"),
            format!("/*{fill}/"),
        ] {
            let error = lex(&incomplete).unwrap_err();
            assert_eq!(error.kind, DiagnosticKind::UnterminatedBlockComment);
            assert_eq!(error.span, Span::new(0, 2));
        }
    }
}

#[test]
fn long_marker_dense_and_sparse_comments_preserve_comment_lexing() {
    let long = "xé🌐".repeat(75_000);
    for source in [
        format!("/*{long}*/println(42);"),
        format!(
            "/*{}{}*/println(42);",
            "/*".repeat(15_000),
            "*/".repeat(15_000)
        ),
        format!(
            "/*{}{}*/println(42);",
            "*".repeat(75_000),
            "ß".repeat(10_000)
        ),
        format!(
            "/*{}{}*/println(42);",
            "/".repeat(75_000),
            "ß".repeat(10_000)
        ),
    ] {
        let mut output = Vec::new();
        scarp::run(&source, &mut output).unwrap();
        assert_eq!(output, b"42\n");
    }
}
