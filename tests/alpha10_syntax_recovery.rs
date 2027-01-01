//! Bounded syntax diagnostics use the same lexer and statement parser as
//! ordinary compilation, without admitting partial syntax as valid code.

use scarp::{
    diagnostics::{location, DiagnosticKind, Span},
    lexer::lex,
    parser::{diagnose, MAX_SYNTAX_DIAGNOSTICS},
};

fn assert_first_preserved(source: &str) {
    let scan = diagnose(source);
    match scarp::parse(source) {
        Ok(_) => assert!(scan.diagnostics.is_empty(), "{source:?}: {scan:?}"),
        Err(first) => assert_eq!(scan.diagnostics.first(), Some(&first), "{source:?}"),
    }
    assert!(scan.diagnostics.len() <= MAX_SYNTAX_DIAGNOSTICS);
    for error in scan.diagnostics {
        assert!(error.span.start <= error.span.end, "{error:?}");
        assert!(error.span.end <= source.len(), "{source:?}: {error:?}");
        assert!(source.is_char_boundary(error.span.start));
        assert!(source.is_char_boundary(error.span.end));
        for note in error.related {
            assert!(note.span.start <= note.span.end);
            assert!(note.span.end <= source.len());
            assert!(source.is_char_boundary(note.span.start));
            assert!(source.is_char_boundary(note.span.end));
        }
    }
}

fn error_texts(source: &str) -> Vec<&str> {
    let result = diagnose(source);
    assert!(result.complete, "{result:?}");
    result
        .diagnostics
        .into_iter()
        .map(|error| &source[error.span.start..error.span.end])
        .collect()
}

#[test]
fn independent_invalid_characters_recover_on_utf8_boundaries() {
    let source = "@ \u{754c} \u{00d7} \u{2019} #";
    assert_eq!(
        error_texts(source),
        ["@", "\u{754c}", "\u{00d7}", "\u{2019}", "#"]
    );
    assert!(diagnose(source)
        .diagnostics
        .iter()
        .all(|d| d.kind == DiagnosticKind::InvalidCharacter));
    assert_first_preserved(source);
}

#[test]
fn lexical_recovery_does_not_parse_an_incomplete_token_stream() {
    let source = "bind = 1; @ print(2; #";
    let result = diagnose(source);
    assert_eq!(result.diagnostics.len(), 2);
    assert!(result
        .diagnostics
        .iter()
        .all(|d| d.kind == DiagnosticKind::InvalidCharacter));
    assert_eq!(error_texts(source), ["@", "#"]);
}

#[test]
fn invalid_escape_recovery_ignores_remaining_string_contents() {
    let source = r#"print("bad\q @ \" #"); print("ok"); @"#;
    assert_eq!(error_texts(source), ["\\q", "@"]);
    assert_first_preserved(source);
}

#[test]
fn invalid_escape_followed_by_newline_recovers() {
    let source = "print(\"bad\\q\n@";
    assert_eq!(error_texts(source), ["\\q", "@"]);
    assert_first_preserved(source);
}

#[test]
fn invalid_unicode_escape_recovers_over_the_remaining_string() {
    let source = r#"print("\u{Z} @"); #"#;
    // The test source includes an invalid character after the string.
    let errors = diagnose(source);
    assert_eq!(errors.diagnostics.len(), 2);
    assert_eq!(errors.diagnostics[0].kind, DiagnosticKind::InvalidEscape);
    assert_eq!(errors.diagnostics[1].kind, DiagnosticKind::InvalidCharacter);
    assert_first_preserved(source);
}

#[test]
fn malformed_unicode_escape_stops_at_the_closing_quote() {
    let source = r#"print("\u{123"); @"#;
    assert_eq!(error_texts(source), ["\\u{123", "@"]);
    assert_first_preserved(source);
}

#[test]
fn unterminated_ordinary_string_recovers_at_line_break() {
    let source = "print(\"open\n@";
    let errors = diagnose(source);
    assert_eq!(errors.diagnostics.len(), 2);
    assert_eq!(
        errors.diagnostics[0].kind,
        DiagnosticKind::UnterminatedString
    );
    assert_eq!(errors.diagnostics[1].kind, DiagnosticKind::InvalidCharacter);
    assert_first_preserved(source);
}

#[test]
fn unterminated_simple_raw_string_recovers_at_crlf() {
    let source = "print(r\"open\r\n@";
    let errors = diagnose(source);
    assert_eq!(errors.diagnostics.len(), 2);
    assert_eq!(
        errors.diagnostics[0].kind,
        DiagnosticKind::UnterminatedString
    );
    assert_eq!(error_texts(source)[1], "@");
    assert_first_preserved(source);
}

#[test]
fn unterminated_fenced_string_owns_the_rest_of_the_source() {
    let source = "r##\" body @ \n #";
    let errors = diagnose(source);
    assert!(errors.complete);
    assert_eq!(errors.diagnostics.len(), 1);
    assert_eq!(
        errors.diagnostics[0].kind,
        DiagnosticKind::UnterminatedString
    );
    assert_first_preserved(source);
}

#[test]
fn unterminated_triple_string_owns_the_rest_of_the_source() {
    let source = "\"\"\" body @ \n #";
    assert_eq!(diagnose(source).diagnostics.len(), 1);
    assert_first_preserved(source);
}

#[test]
fn unterminated_nested_comment_does_not_lex_its_contents() {
    let source = "@ /* nested /* @ */ #";
    let errors = diagnose(source);
    assert_eq!(errors.diagnostics.len(), 2);
    assert_eq!(
        errors.diagnostics[1].kind,
        DiagnosticKind::UnterminatedBlockComment
    );
    assert_eq!(error_texts(source), ["@", "/*"]);
    assert_first_preserved(source);
}

#[test]
fn overlong_raw_fence_recovers_after_matching_delimiter() {
    let fence = "#".repeat(17);
    let source = format!("r{fence}\" @ body # \"{fence} @");
    let errors = diagnose(&source);
    assert_eq!(errors.diagnostics.len(), 2);
    assert_eq!(
        errors.diagnostics[0].kind,
        DiagnosticKind::RawStringFenceLimit
    );
    assert_eq!(error_texts(&source)[1], "@");
    assert_first_preserved(&source);
}

#[test]
fn overlong_unclosed_raw_fence_does_not_scan_raw_contents() {
    let source = format!("r{}\" @ body #", "#".repeat(17));
    let errors = diagnose(&source);
    assert_eq!(errors.diagnostics.len(), 1);
    assert!(errors.complete);
    assert_eq!(
        errors.diagnostics[0].kind,
        DiagnosticKind::RawStringFenceLimit
    );
    assert_first_preserved(&source);
}

#[test]
fn malformed_float_recovers_before_next_token() {
    let source = "1e+; @ .5d; #";
    let result = diagnose(source);
    assert_eq!(result.diagnostics.len(), 4);
    assert_eq!(result.diagnostics[0].kind, DiagnosticKind::InvalidFloat);
    assert_eq!(result.diagnostics[2].kind, DiagnosticKind::InvalidDecimal);
    assert_first_preserved(source);
}

#[test]
fn byte_order_mark_is_not_accepted_mid_source() {
    let source = "\u{feff}print(1); \u{feff}@";
    assert_eq!(error_texts(source), ["\u{feff}", "@"]);
    assert_first_preserved(source);
}

#[test]
fn typographic_punctuation_has_specific_repair_hints() {
    for (character, hint) in [
        ('\u{00d7}', "multiplication"),
        ('\u{00f7}', "division"),
        ('\u{2260}', "'!='"),
        ('\u{2264}', "'<='"),
        ('\u{2265}', "'>='"),
        ('\u{ff08}', "'('"),
        ('\u{ff09}', "')'"),
        ('\u{ff3b}', "'['"),
        ('\u{ff3d}', "']'"),
        ('\u{ff5b}', "'{'"),
        ('\u{ff5d}', "'}'"),
        ('\u{ff0c}', "separator"),
        ('\u{ff1b}', "terminator"),
        ('\u{ff1a}', "annotations"),
        ('\u{2019}', "double quotes"),
        ('\'', "double quotes"),
        ('\u{0939}', "ASCII"),
    ] {
        let source = format!("print(1);{character}");
        let d = lex(&source).unwrap_err();
        assert_eq!(&source[d.span.start..d.span.end], character.to_string());
        assert!(d.help.unwrap().contains(hint), "{character}");
        assert_first_preserved(&source);
    }
}

#[test]
fn lexer_diagnostic_limit_reports_incomplete_scan() {
    let source = "@".repeat(MAX_SYNTAX_DIAGNOSTICS + 8);
    let result = diagnose(&source);
    assert_eq!(result.diagnostics.len(), MAX_SYNTAX_DIAGNOSTICS);
    assert!(!result.complete);
    assert_first_preserved(&source);
}

#[test]
fn lexer_diagnostic_limit_at_eof_is_complete() {
    let source = "@".repeat(MAX_SYNTAX_DIAGNOSTICS);
    let result = diagnose(&source);
    assert_eq!(result.diagnostics.len(), MAX_SYNTAX_DIAGNOSTICS);
    assert!(result.complete);
}

#[test]
fn independent_missing_initializers() {
    let source = "bind a = ; var b = ; print(2);";
    assert_eq!(error_texts(source), [";", ";"]);
    assert_first_preserved(source);
}

#[test]
fn missing_semicolon_resumes_at_next_declaration() {
    let source = "bind a = 1 bind b = ; print(2);";
    assert_eq!(error_texts(source), ["bind", ";"]);
    assert_first_preserved(source);
}

#[test]
fn missing_semicolon_resumes_at_output_statement() {
    let source = "bind a = 1 print(); var b = ;";
    let result = diagnose(source);
    // The first diagnostic must be the fail-fast missing semicolon.
    assert_eq!(
        result.diagnostics.first(),
        scarp::parse(source).err().as_ref()
    );
    assert!(result.diagnostics.len() >= 2);
    assert!(result.complete);
}

#[test]
fn missing_semicolon_before_assignment_can_resume_at_assignment() {
    let source = "var a = 1 a = ; bind b = ;";
    assert_eq!(error_texts(source), ["a", ";", ";"]);
    assert_first_preserved(source);
}

#[test]
fn missing_call_closer_resumes_after_semicolon() {
    let source = "print(1; bind z = ;";
    assert_eq!(error_texts(source), [";", ";"]);
    assert_first_preserved(source);
}

#[test]
fn missing_collection_closer_resumes_after_semicolon() {
    let source = "bind x = [1, 2; var y = ;";
    let result = diagnose(source);
    assert_eq!(result.diagnostics.len(), 2);
    assert_first_preserved(source);
}

#[test]
fn nested_failed_block_does_not_report_inner_statements_as_toplevel() {
    let source = "if true { bind = 1; var x = ; } bind y = ;";
    assert_eq!(error_texts(source), ["=", ";"]);
    assert_first_preserved(source);
}

#[test]
fn failed_if_skips_else_and_elif_continuation() {
    let source = "if true { bind = 1; } elif false { var x = ; } else { var z = ; } bind y = ;";
    assert_eq!(error_texts(source), ["=", ";"]);
    assert_first_preserved(source);
}

#[test]
fn failed_function_skips_its_body_before_next_file_declaration() {
    let source = "funcra bad(: integer) -> integer { return ; } bind y = ;";
    assert_eq!(diagnose(source).diagnostics.len(), 2);
    assert_first_preserved(source);
}

#[test]
fn failure_in_generic_type_does_not_leak_pending_fragments() {
    let source = "bind x: list<list<integer>>=; var y = ;";
    assert_eq!(error_texts(source), [";", ";"]);
    assert_first_preserved(source);
}

#[test]
fn broken_literal_with_braces_resumes_past_trailing_semicolon() {
    let source = "bind x = if true { 1 + } else { 2 }; var y = ;";
    assert_eq!(diagnose(source).diagnostics.len(), 2);
    assert_first_preserved(source);
}

#[test]
fn stray_closer_then_malformed_declaration() {
    let source = "} bind x = ;";
    assert_eq!(error_texts(source), ["}", ";"]);
    assert_first_preserved(source);
}

#[test]
fn unterminated_block_reaches_eof_without_inventing_scope() {
    let source = "if true { bind x = 2; print(3);";
    let scan = diagnose(source);
    assert!(scan.complete);
    assert_eq!(scan.diagnostics.len(), 1);
    assert_eq!(
        scan.diagnostics[0].span,
        Span::new(source.len(), source.len())
    );
    assert_first_preserved(source);
}

#[test]
fn missing_delimiter_notes_preserve_innermost_opening_span() {
    let source = "print((1 + 2; bind x = ;";
    let result = diagnose(source);
    assert_eq!(result.diagnostics.len(), 2);
    assert!(!result.diagnostics[0].related.is_empty());
    assert_first_preserved(source);
}

#[test]
fn malformed_utf8_offsets_are_not_character_columns() {
    let source = "print(\"\u{0928}\u{092e}\u{0938}\u{094d}\u{0924}\u{0947}\");\r\n@ \u{2212}";
    let result = diagnose(source);
    let first = result.diagnostics[0].span.start;
    assert_eq!(location(source, first).line, 2);
    assert_eq!(location(source, first).column, 1);
    assert_eq!(error_texts(source), ["@", "\u{2212}"]);
    assert_first_preserved(source);
}

#[test]
fn valid_empty_and_trivia_only_sources() {
    for source in ["", "\u{feff}", "// comment", "/* /* nested */ */\n"] {
        let result = diagnose(source);
        assert!(result.complete);
        assert!(result.diagnostics.is_empty());
        assert_first_preserved(source);
    }
}

#[test]
fn valid_source_recovery_api_accepts_supported_literal_forms() {
    let source = r####"
        print("hello\u{1f600}");
        print(r##" @ # "quote" "##);
        print(0x10 + 0b11);
        print(1.5e2, 0.125d);
    "####;
    assert!(scarp::parse(source).is_ok());
    assert_first_preserved(source);
}

#[test]
fn valid_control_flow_and_nested_type_annotations() {
    let source = "bind x: list<list<integer>> = [list:<list<integer>>]; if true { print(2); } else { print(3); }";
    assert!(scarp::parse(source).is_ok());
    assert_first_preserved(source);
}

#[test]
fn syntax_diagnostic_limit_reports_incomplete_scan() {
    let source = "bind x = ;".repeat(MAX_SYNTAX_DIAGNOSTICS + 8);
    let result = diagnose(&source);
    assert_eq!(result.diagnostics.len(), MAX_SYNTAX_DIAGNOSTICS);
    assert!(!result.complete);
    assert_first_preserved(&source);
}

#[test]
fn syntax_diagnostic_limit_at_end_is_complete() {
    let source = "bind x = ;".repeat(MAX_SYNTAX_DIAGNOSTICS);
    let result = diagnose(&source);
    assert_eq!(result.diagnostics.len(), MAX_SYNTAX_DIAGNOSTICS);
    assert!(result.complete);
    assert_first_preserved(&source);
}

#[test]
fn malformed_token_combinations_preserve_first_diagnostic() {
    let fragments = [
        "", "bind", "var", "=", ";", "}", "{", "(", ")", "[", "]", "list<", ">>=", "if", "else",
        "funcra", "print", "1", "1e+", "\"ह\"", "@", "/*", "r#\"abc", ",", "->", "?", "0xZ",
        "0.1d", "not", "match",
    ];
    for left in fragments {
        for right in fragments {
            let source = format!("{left} {right}; bind final_value = ;");
            assert_first_preserved(&source);
        }
    }
}

#[test]
fn valid_parse_remains_fail_fast_and_execution_remains_atomic() {
    let source = "print(1); bind x = ; print(2);";
    let first = scarp::parse(source).unwrap_err();
    assert_eq!(diagnose(source).diagnostics[0], first);
    let mut output = Vec::new();
    assert!(scarp::run(source, &mut output).is_err());
    assert!(output.is_empty());
}

#[test]
fn underscore_identifiers_remain_legal_tokens() {
    let source = "bind _name = 123; var n_1 = _name; print(n_1);";
    assert!(scarp::parse(source).is_ok());
    assert_first_preserved(source);
}

#[test]
fn unexpected_large_identifier_has_bounded_message_and_full_span() {
    let name = "x".repeat(10_000);
    let source = format!("bind a = 1 {name};");
    let error = scarp::parse(&source).unwrap_err();
    assert!(error.message.contains("identifier("));
    assert!(error.message.contains("..."));
    assert!(error.message.len() < 200);
    assert_eq!(&source[error.span.start..error.span.end], name);
}

#[test]
fn unexpected_large_unicode_string_has_bounded_message_and_full_span() {
    let text = "\u{754c}".repeat(10_000);
    let source = format!("bind a = 1 \"{text}\";");
    let error = scarp::parse(&source).unwrap_err();
    assert!(error.message.contains("string("));
    assert!(error.message.contains("..."));
    assert!(error.message.len() < 400);
    assert_eq!(
        &source[error.span.start..error.span.end],
        format!("\"{text}\"")
    );
}

#[test]
fn unexpected_small_token_retains_original_display() {
    let source = "bind a = 1 abc;";
    let error = scarp::parse(source).unwrap_err();
    assert!(error.message.contains("identifier(abc)"));
    assert!(!error.message.contains("..."));
}

#[test]
fn multiple_user_defined_record_and_variant_declarations_match_parser() {
    let source = r#"
        record Item { state: variant State }
        variant State { Empty, Number(integer), Label(string) }
        bind x: record Item = new Item { state: new State::Label("ready") };
        print(x->state);
        match on x->state {
            case Empty { print("empty"); }
            case Number(n) { print(n); }
            case Label(s) { print(s); }
        }
        bind y: record Item = x;
        print(y);
    "#;
    assert!(scarp::parse(source).is_ok());
    assert_first_preserved(source);
    for fixture in [
        include_str!("../examples/variant_validation.srp"),
        include_str!("../examples/app_state.srp"),
    ] {
        assert!(scarp::parse(fixture).is_ok());
        assert_first_preserved(fixture);
    }
}

#[test]
fn generic_and_concrete_variant_references_across_statements_match_parser() {
    let source = r#"
        pure funcra wrap<T>(x: T) -> option<T> { return new option<T>::Some(x); }
        bind a: option<integer> = wrap(2);
        bind b: option<integer> = a;
        bind c: result<integer, string> = new result<integer, string>::Ok(2);
        print(b, c);
    "#;
    // Ensure this fixture truly tests the accepted grammar, not two
    // equally failing parsing paths.
    assert!(
        scarp::parse(source).is_ok(),
        "{:?}",
        scarp::parse(source).err()
    );
    assert_first_preserved(source);
}

#[test]
fn source_units_with_nested_import_relationships_match_parser() {
    let units = [
        r#"import "lib.srp" as lib; bind x = lib.twice(3); print(x);"#,
        r#"import "base.srp" as base; pub funcra twice(x: integer) -> integer { return base.inc(x) + base.inc(x); }"#,
        r#"pub funcra inc(x: integer) -> integer { return x + 1; }"#,
    ];
    for source in units {
        assert!(scarp::parse(source).is_ok());
        assert_first_preserved(source);
    }
}

#[test]
fn illegal_nested_import_with_following_top_level_error() {
    let source = r#"if true { import "nested.srp" as nested; } bind z = ;"#;
    let errors = diagnose(source);
    assert_eq!(errors.diagnostics.len(), 2);
    assert_eq!(errors.diagnostics[0].kind, DiagnosticKind::ModuleSyntax);
    assert_first_preserved(source);
}

#[test]
fn long_flat_leaf_sequence_has_no_artificial_statement_limit() {
    let source = "print(1);".repeat(10_000);
    assert!(scarp::parse(&source).is_ok());
    let report = diagnose(&source);
    assert!(report.complete);
    assert!(report.diagnostics.is_empty());
}

fn many_variants(count: usize) -> String {
    (0..count)
        .map(|n| format!("bind value_{n}: option<array<integer,{n}>> = 0;"))
        .collect()
}

#[test]
fn global_concrete_variant_limit_is_not_bypassed_by_dropping_ast_statements() {
    let source = many_variants(4097);
    let error = scarp::parse(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::VariantDefinition);
    assert!(
        error.message.contains("4096 concrete option/result types"),
        "{error:?}"
    );
    let report = diagnose(&source);
    assert_eq!(report.diagnostics, [error]);
    assert!(report.complete);
}

#[test]
fn failed_statement_rolls_back_only_its_new_concrete_variants() {
    let mut source = many_variants(4095);
    source.push_str("bind bad: option<array<integer,4095>> = ;");
    source.push_str("bind good: option<array<integer,4096>> = 0;");
    source.push_str("bind repeated: option<array<integer,0>> = 0;");
    source.push_str("bind too_many: result<integer,string> = 0;");
    let report = diagnose(&source);
    assert_eq!(report.diagnostics.len(), 2, "{report:?}");
    assert!(report.diagnostics[1]
        .message
        .contains("4096 concrete option/result types"));
    assert!(report.complete);
    assert_first_preserved(&source);
}
