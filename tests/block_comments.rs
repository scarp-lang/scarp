use scarp::{
    diagnostics::{DiagnosticKind as Kind, Span},
    lexer::{lex, TokenKind},
    modules::{
        self,
        cache::{TokenCache, TokenCacheLimits},
        MemorySourceLoader, ModuleLimits,
    },
    ExecutionOptions, RunError,
};

fn execute(source: &str) -> Vec<u8> {
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert!(scarp::check(source).is_ok());
    output
}

#[test]
fn nested_comments_can_hide_unbalanced_program_syntax_and_imports() {
    let source = "\u{feff}/* outer: import \"missing.srp\" as ignored;\r\n\
        /* inner: }} broken \" 👋 // */ unexpected @ */\n\
        bind/* token separator */value = 42; /* tail */ print(value);";
    assert_eq!(execute(source), b"42\n");
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", source).unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let mut output = Vec::new();
    program
        .execute(&mut output, &mut Vec::new(), ExecutionOptions::default())
        .unwrap();
    assert_eq!(output, b"42\n");
}

#[test]
fn delimiters_inside_strings_or_line_comments_do_not_start_blocks() {
    assert_eq!(
        execute("print(\"/* string */\"); // /* not opened\r\nprint(84/2);"),
        b"/* string */\n42\n"
    );
    assert_eq!(execute("var i=84; i/=2; print(i);"), b"42\n");
    assert_eq!(execute("print(84/**//2);"), b"42\n");
    assert_eq!(execute("print(84/ /**/ 2);"), b"42\n");
}

#[test]
fn skipped_comment_bytes_preserve_token_spans_and_do_not_merge_tokens() {
    let source = "1/* आ🌍\n/* more */ */2";
    let tokens = lex(source).unwrap();
    assert_eq!(tokens.len(), 3);
    assert_eq!(tokens[0].kind, TokenKind::Integer("1".into()));
    assert_eq!(tokens[0].span, Span::new(0, 1));
    assert_eq!(tokens[1].kind, TokenKind::Integer("2".into()));
    assert_eq!(tokens[1].span, Span::new(source.len() - 1, source.len()));
    assert_eq!(tokens[2].kind, TokenKind::Eof);
    assert_eq!(tokens[2].span, Span::new(source.len(), source.len()));
}

#[test]
fn comment_looking_markers_must_not_share_a_byte() {
    assert_eq!(lex("/**/").unwrap().len(), 1);
    assert_eq!(lex("/*/**/*/").unwrap().len(), 1);
    for source in ["/*", "/*/", "/* /*/", "/* /**/", "/* 🧪\n // stays inside"] {
        let err = lex(source).unwrap_err();
        assert_eq!(err.kind, Kind::UnterminatedBlockComment);
        assert_eq!(err.span, Span::new(0, 2));
    }
}

#[test]
fn an_unclosed_comment_prevents_all_execution_and_reports_the_opener() {
    let source = "\u{feff}print(\"would not run\");\r\n/* α /* inner */ still open";
    let expected = scarp::check(source).unwrap_err();
    let open = source.find("/*").unwrap();
    assert_eq!(expected.kind, Kind::UnterminatedBlockComment);
    assert_eq!(expected.span, Span::new(open, open + 2));
    assert!(expected.render("main.srp", source).contains("main.srp:2:1"));
    let mut output = Vec::new();
    let RunError::Diagnostic(runtime) = scarp::run(source, &mut output).unwrap_err() else {
        panic!("expected a lexer diagnostic");
    };
    assert_eq!(runtime, expected);
    assert!(output.is_empty());
}

#[test]
fn nested_comments_do_not_consume_parser_recursion_or_tokens() {
    let depth = 30_000;
    let mut source = "/*".repeat(depth);
    source.push_str("ignored");
    source.push_str(&"*/".repeat(depth));
    source.push_str("print(7);");
    assert_eq!(execute(&source), b"7\n");
}

#[test]
fn cached_modules_retain_diagnostic_ownership_after_comment_edits() {
    let mut cache = TokenCache::new(TokenCacheLimits::default());
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "main.srp",
            "import \"lib.srp\" as lib; print(lib.answer());",
        )
        .unwrap();
    loader
        .set_document(
            "lib.srp",
            "/* okay */ pub pure funcra answer()->integer {return 42;}",
            1,
        )
        .unwrap();
    for _ in 0..2 {
        let graph = modules::load_with_token_cache(
            "main.srp",
            &loader,
            ModuleLimits::default(),
            &mut cache,
        )
        .unwrap();
        let program = modules::resolve(graph).unwrap();
        let mut output = Vec::new();
        program
            .execute(&mut output, &mut Vec::new(), ExecutionOptions::default())
            .unwrap();
        assert_eq!(output, b"42\n");
    }
    assert_eq!(cache.stats().hits, 2);
    loader
        .set_document("lib.srp", "// α\r\n/* not closed", 2)
        .unwrap();
    let error =
        modules::load_with_token_cache("main.srp", &loader, ModuleLimits::default(), &mut cache)
            .unwrap_err();
    let rendered = error.render();
    assert!(rendered.contains("E0092"), "{rendered}");
    assert!(rendered.contains("lib.srp:2:1"), "{rendered}");
}
