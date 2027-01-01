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

fn fence(body: &str, count: usize) -> String {
    let hashes = "#".repeat(count);
    format!("r{hashes}\"{body}\"{hashes}")
}

fn execute(source: &str) -> Vec<u8> {
    let mut output = Vec::new();
    scarp::check(source).unwrap();
    scarp::run(source, &mut output).unwrap();
    output
}

#[test]
fn fenced_raw_values_preserve_literal_quotes_slashes_and_line_endings() {
    let body = "भारत 🌍 \"quoted\"# \\u{1f30d} C:\\new\\files\r\n// here\r/* here */\n";
    let literal = fence(body, 2);
    let source = format!("bind answer: string = {literal}; print(answer);");
    assert_eq!(execute(&source), format!("{body}\n").into_bytes());
    let strings: Vec<_> = lex(&source)
        .unwrap()
        .into_iter()
        .filter(|token| matches!(token.kind, TokenKind::String(_)))
        .collect();
    assert_eq!(strings.len(), 1);
    let token = &strings[0];
    assert_eq!(token.kind, TokenKind::String(body.into()));
    assert_eq!(&source[token.span.start..token.span.end], literal);
}

#[test]
fn every_supported_fence_length_accepts_shorter_delimiters_and_empty_values() {
    for len in 1..=16 {
        let body = format!(" \"{}quote \"// ends", "#".repeat(len - 1));
        let source = format!("print({}, {});", fence(&body, len), fence("", len));
        assert_eq!(execute(&source), format!("{body} \n").into_bytes());
    }
}

#[test]
fn sixteen_is_the_maximum_and_extra_closing_hashes_are_not_silently_eaten() {
    let too_wide = fence("okay", 17);
    let error = lex(&too_wide).unwrap_err();
    assert_eq!(error.kind, Kind::RawStringFenceLimit);
    assert_eq!(error.span, Span::new(0, 19));
    assert_eq!(error.kind.code(), "E0093");

    let extra = format!("{}#", fence("okay", 3));
    let error = lex(&extra).unwrap_err();
    assert_eq!(error.kind, Kind::InvalidCharacter);
    assert_eq!(error.span, Span::new(extra.len() - 1, extra.len()));
}

#[test]
fn unterminated_fence_points_to_opener_in_utf8_and_prevents_all_output() {
    let opener = "r###\"";
    let source = format!("// ā 🌍\r\nprint(\"prefix\"); {opener}one \"##\r\ntwo");
    let start = source.find(opener).unwrap();
    let error = scarp::check(&source).unwrap_err();
    assert_eq!(error.kind, Kind::UnterminatedString);
    assert_eq!(error.span, Span::new(start, start + opener.len()));
    let rendered = error.render("probe.srp", &source);
    assert!(rendered.contains("probe.srp:2:18"), "{rendered}");
    assert!(
        rendered.contains("close the literal with \"###"),
        "{rendered}"
    );
    let mut output = Vec::new();
    let RunError::Diagnostic(observed) = scarp::run(&source, &mut output).unwrap_err() else {
        panic!("expected a lexer diagnostic");
    };
    assert_eq!(observed, error);
    assert!(output.is_empty());
}

#[test]
fn identifiers_and_existing_string_styles_are_not_reinterpreted() {
    assert_eq!(
        execute(r#"bind r = 7; bind raw = r"\n"; print(r, raw, "\n");"#),
        b"7 \\n \n\n"
    );
    let source = "print(\"\"\"row 1\r\nrow 2\"\"\");";
    assert_eq!(execute(source), b"row 1\r\nrow 2\n");
    for text in ["r #", "r#tag", "rr#\"not a literal\"#", "r###"] {
        let error = lex(text).unwrap_err();
        assert_eq!(error.kind, Kind::InvalidCharacter);
        let hash = text.find('#').unwrap();
        assert_eq!(error.span, Span::new(hash, hash + 1));
    }
    assert_eq!(
        lex("r\"first\nsecond\"").unwrap_err().kind,
        Kind::UnterminatedString
    );
}

#[test]
fn fenced_raw_literal_scans_past_many_near_closers_without_recursive_work() {
    let body = "\"###############".repeat(12_000);
    let source = format!("{}; 42", fence(&body, 16));
    let tokens = lex(&source).unwrap();
    assert_eq!(tokens[0].kind, TokenKind::String(body));
    assert_eq!(tokens[1].kind, TokenKind::Semicolon);
    assert_eq!(tokens[2].kind, TokenKind::Integer("42".into()));
}

#[test]
fn module_graph_retains_fenced_imports_and_invalidation_diagnostic_ownership() {
    let mut loader = MemorySourceLoader::new();
    let mut cache = TokenCache::new(TokenCacheLimits::default());
    loader
        .insert(
            "main.srp",
            r##"import r#"lib.srp"# as lib; print(lib.message());"##,
        )
        .unwrap();
    loader
        .set_document(
            "lib.srp",
            r###"
        pub pure funcra message() -> string {
            return r##"This is "quoted"# text"##;
        }
    "###,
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
        assert_eq!(output, b"This is \"quoted\"# text\n");
    }
    assert_eq!(cache.stats().hits, 2);
    loader
        .set_document("lib.srp", "// text\r\nr##\"unterminated", 2)
        .unwrap();
    let error =
        modules::load_with_token_cache("main.srp", &loader, ModuleLimits::default(), &mut cache)
            .unwrap_err()
            .render();
    assert!(error.contains("E0002"), "{error}");
    assert!(error.contains("lib.srp:2:1"), "{error}");
}

#[test]
fn unfenced_raw_stops_at_exact_first_quote_or_line_terminator() {
    let prefix = "// 😀 भारत\r\n";
    let body = "aä中🌍\\text/*comment*/".repeat(500);
    let literal = format!("r\"{body}\"");
    let source = format!("{prefix}{literal}; 19");
    let result = lex(&source).unwrap();
    assert_eq!(result[0].kind, TokenKind::String(body.clone()));
    assert_eq!(
        result[0].span,
        Span::new(prefix.len(), prefix.len() + literal.len())
    );
    assert_eq!(result[1].kind, TokenKind::Semicolon);
    for ending in ["", "\r", "\n", "\r\n"] {
        let source = format!("{prefix}r\"{body}{ending}");
        let diagnostic = lex(&source).unwrap_err();
        assert_eq!(diagnostic.kind, Kind::UnterminatedString);
        assert_eq!(
            diagnostic.span,
            Span::new(prefix.len(), prefix.len() + 2 + body.len()),
        );
    }
}

#[test]
fn unfenced_multiline_keeps_near_delimiters_and_exact_utf8_byte_spans() {
    let prefix = "\u{feff}// 앞\r\n";
    let body = "पहले\"\r\n🌍\"\"#後\n".repeat(1_000);
    let literal = format!("\"\"\"{body}\"\"\"");
    let source = format!("{prefix}{literal}; \n44");
    let result = lex(&source).unwrap();
    assert_eq!(result[0].kind, TokenKind::String(body.clone()));
    assert_eq!(
        result[0].span,
        Span::new(prefix.len(), prefix.len() + literal.len())
    );
    assert_eq!(result[1].kind, TokenKind::Semicolon);
    assert_eq!(result[2].kind, TokenKind::Integer("44".into()));
    for suffix in ["", "\"", "\"\""] {
        let source = format!("{prefix}\"\"\"{body}{suffix}");
        let diagnostic = lex(&source).unwrap_err();
        assert_eq!(diagnostic.kind, Kind::UnterminatedString);
        assert_eq!(diagnostic.span, Span::new(prefix.len(), source.len()));
    }
}
