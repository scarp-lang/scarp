//! Regression coverage for iterative consecutive-brace parsing.
//! These are semantic equivalence tests: compact brace-only chains must behave
//! exactly like ordinary nested statement blocks with real source byte spans.
use scarp::{ast::Statement, diagnostics::DiagnosticKind, parser::MAX_BLOCK_DEPTH};

fn output(source: &str) -> Vec<u8> {
    let mut bytes = Vec::new();
    scarp::run(source, &mut bytes).unwrap();
    bytes
}

#[test]
fn compact_nested_blocks_preserve_every_delimiter_byte_span() {
    let source = "{{{print(42);}}}";
    let program = scarp::parse(source).unwrap();
    assert_eq!(program.statements.len(), 1);
    let mut statement = &program.statements[0];
    for opening in 0..3 {
        let Statement::Block { statements, span } = statement else {
            panic!("expected nested block at layer {opening}");
        };
        assert_eq!(span.start, opening);
        assert_eq!(span.end, source.len() - opening);
        assert_eq!(statements.len(), 1);
        statement = &statements[0];
    }
    assert!(matches!(
        statement,
        Statement::Println { .. } | Statement::Output { .. }
    ));
}
#[test]
fn exactly_maximum_nested_braces_are_accepted() {
    let source = format!(
        "{}print(42);{}",
        "{".repeat(MAX_BLOCK_DEPTH),
        "}".repeat(MAX_BLOCK_DEPTH),
    );
    let program = scarp::parse(&source).unwrap();
    assert_eq!(program.statements.len(), 1);
    assert_eq!(output(&source), b"42\n");
}
#[test]
fn one_excessive_block_is_rejected_with_existing_diagnostic() {
    let source = format!(
        "{}print(42);{}",
        "{".repeat(MAX_BLOCK_DEPTH + 1),
        "}".repeat(MAX_BLOCK_DEPTH + 1),
    );
    let error = scarp::parse(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::BlockNesting);
    assert_eq!(&source[error.span.start..error.span.end], "{",);
}
#[test]
fn brace_chain_with_outer_siblings_uses_general_statement_parser() {
    let source = "{{print(1);} print(2);}";
    assert_eq!(output(source), b"1\n2\n");
    let program = scarp::parse(source).unwrap();
    let Statement::Block { statements, .. } = &program.statements[0] else {
        panic!("expected outer block");
    };
    assert_eq!(statements.len(), 2);
    assert!(matches!(statements[0], Statement::Block { .. }));
    assert!(matches!(
        statements[1],
        Statement::Output { .. } | Statement::Println { .. }
    ));
}
#[test]
fn brace_chain_with_nested_conditionals_preserves_all_branches() {
    let source = "{{ if true { print(1); } else { print(99); } print(2); }}";
    assert_eq!(output(source), b"1\n2\n");
}
#[test]
fn nested_blocks_with_destructuring_preserve_scope_retirement() {
    let source = "{{ {bind (a, b) = (3, 4); print(a+b);} } } print(7);";
    assert_eq!(output(source), b"7\n7\n");
}
#[test]
fn all_nested_blocks_without_statements_are_valid() {
    assert!(scarp::parse("{{{{}}}}").is_ok());
    assert_eq!(output("{{{{}}}}"), b"");
}
#[test]
fn missing_closing_delimiters_still_error_cleanly() {
    for source in ["{{ print(1); }", "{{{ print(1); }}", "{{{ print(1); }"] {
        assert!(scarp::parse(source).is_err(), "{source}");
    }
}
#[test]
fn unicode_trivia_does_not_shift_the_nested_byte_spans() {
    let source = "// 🌍\n{{print(\"हिंदी\");}}";
    let ast = scarp::parse(source).unwrap();
    let Statement::Block { statements, span } = &ast.statements[0] else {
        panic!("expected outer block");
    };
    assert_eq!(span.start, source.find('{').unwrap());
    assert_eq!(span.end, source.len());
    let Statement::Block { span, .. } = &statements[0] else {
        panic!("expected inner block");
    };
    assert_eq!(span.start, source.find("{{").unwrap() + 1);
    assert_eq!(span.end, source.len() - 1);
    assert_eq!(output(source), "हिंदी\n".as_bytes());
}

#[test]
fn compact_preflight_reuse_preserves_large_bodies_and_each_sibling() {
    // The sibling immediately after the innermost block makes the compact
    // check back off repeatedly for shorter suffixes of the opening run.
    let depth = 24;
    let body = "print(1);".repeat(128);
    let source = format!(
        "{}{body}{} print(8);",
        "{".repeat(depth),
        "} print(7);".repeat(depth - 1) + "}",
    );
    let mut expected = b"1\n".repeat(128);
    expected.extend(b"7\n".repeat(depth - 1));
    expected.extend(b"8\n");
    assert_eq!(output(&source), expected);

    let program = scarp::parse(&source).unwrap();
    let mut current = &program.statements[0];
    for layer in 0..depth {
        let Statement::Block { statements, span } = current else {
            panic!("expected brace at layer {layer}");
        };
        assert_eq!(span.start, layer);
        assert_eq!(source.as_bytes()[span.end - 1], b'}');
        if layer + 1 < depth {
            assert_eq!(statements.len(), 2);
            current = &statements[0];
        } else {
            assert_eq!(statements.len(), 128);
        }
    }
}

#[test]
fn missing_innermost_closer_stays_an_eof_diagnostic_across_fallbacks() {
    for trailing in ["", "{print(2);}", "if true {print(2);}"] {
        let source = format!("{}print(1);{trailing}", "{".repeat(16));
        let error = scarp::parse(&source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
        assert_eq!(error.span.start, source.len());
        assert_eq!(error.span.end, source.len());
    }
}

#[test]
fn overdepth_brace_run_selects_first_excess_opening_even_when_unfinished() {
    // The ordinary block parser enters each unambiguous brace before looking
    // at the remainder. Finish with either a valid body or a syntax error.
    let prefix = "if true { ";
    for tail in ["print(1);", "print(;"] {
        let source = format!("{prefix}{}{tail}", "{".repeat(MAX_BLOCK_DEPTH + 2),);
        let error = scarp::parse(&source).unwrap_err();
        let first_excess = prefix.len() + MAX_BLOCK_DEPTH - 1;
        assert_eq!(error.kind, DiagnosticKind::BlockNesting);
        assert_eq!(error.span.start, first_excess);
        assert_eq!(error.span.end, first_excess + 1);
    }
}
