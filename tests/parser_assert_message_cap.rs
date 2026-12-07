use scarp::{
    ast::{Statement, MAX_ASSERT_MESSAGE_BYTES},
    diagnostics::DiagnosticKind,
};

#[test]
fn assertion_cap_applies_to_decoded_bytes_not_escape_spelling() {
    let escaped = r"\u{1F680}".repeat(MAX_ASSERT_MESSAGE_BYTES / '🚀'.len_utf8());
    let source = format!("// हिन्दी 🧪\nassert(true,\"{escaped}\"); print(7);");
    let tree = scarp::parse(&source).unwrap();
    let Statement::Assert {
        message: Some(message),
        ..
    } = &tree.statements[0]
    else {
        panic!("expected assertion message");
    };
    assert_eq!(message.len(), MAX_ASSERT_MESSAGE_BYTES);
    assert!(message.chars().all(|ch| ch == '🚀'));
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"7\n");
}

#[test]
fn a_single_extra_decoded_byte_points_at_the_original_full_literal() {
    let body = r"\u{1F680}".repeat(MAX_ASSERT_MESSAGE_BYTES / 4) + "!";
    let literal = format!("\"{body}\"");
    let source = format!("// हिन्दी 🧪\r\nassert(true,{literal});");
    let error = scarp::parse(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::CallArguments);
    let offset = source.find(&literal).unwrap();
    assert_eq!(error.span.start, offset);
    assert_eq!(error.span.end, offset + literal.len());
    assert_eq!(
        error.message,
        format!("assertion message exceeds {MAX_ASSERT_MESSAGE_BYTES} UTF-8 bytes")
    );
}

#[test]
fn oversized_ordinary_and_raw_messages_fail_before_any_stdout() {
    let body = "हिंदी 🌍".repeat(12_000);
    for literal in [format!("\"{body}\""), format!("r#\"{body}\"#")] {
        let source = format!("print(7); assert(true,{literal});");
        let error = scarp::parse(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::CallArguments);
        assert_eq!(&source[error.span.start..error.span.end], literal);
        assert!(!error.message.contains("हिंदी"));
        let mut out = Vec::new();
        assert!(scarp::run(&source, &mut out).is_err());
        assert!(out.is_empty());
    }
}
