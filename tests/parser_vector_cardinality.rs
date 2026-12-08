use scarp::{diagnostics::DiagnosticKind, value::MAX_VECTOR_LENGTH};

fn vector_source(tag: &str, suffix: &str) -> String {
    format!(
        "// हिन्दी 🧪\nprint([{tag}{}{suffix}",
        vec!["0"; MAX_VECTOR_LENGTH].join(",")
    )
}

#[test]
fn float_and_integer_vectors_accept_the_exact_limit_and_trailing_comma() {
    for tag in ["", "integer:"] {
        let source = vector_source(tag, ",]);");
        let tree = scarp::parse(&source).expect("exact limit with a trailing comma");
        assert_eq!(tree.statements.len(), 1);
    }
}

#[test]
fn excess_vector_item_reports_its_first_token_without_parsing_it() {
    for tag in ["", "integer:"] {
        for (suffix, first) in [
            (",12 + 34]);", "12"),
            (",[list:]]);", "["),
            (",funcra]);", "funcra"),
        ] {
            let source = vector_source(tag, suffix);
            let error = scarp::parse(&source).unwrap_err();
            assert_eq!(error.kind, DiagnosticKind::VectorLength, "{tag}{suffix}");
            assert_eq!(&source[error.span.start..error.span.end], first);
            assert_eq!(error.message, "vector literal exceeds 65536 elements");
        }
    }
}

#[test]
fn truncated_input_at_the_limit_keeps_the_eof_syntax_error() {
    for tag in ["", "integer:"] {
        for suffix in ["", ","] {
            let source = vector_source(tag, suffix);
            let error = scarp::parse(&source).unwrap_err();
            assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
            assert!(error.message.contains("<eof>"), "{error}");
        }
    }
}
