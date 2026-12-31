//! Variant and destructuring syntax diagnostics. Keep the innermost opener
//! and exact source bytes, including in UTF-8 / CRLF source files.

use scarp::{
    diagnostics::{location, Diagnostic, DiagnosticKind, Span},
    lexer::{lex, TokenKind},
    parser, RunError,
};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const MISMATCH: &str =
    "check that the closing delimiter matches the corresponding opening delimiter";

fn parse_both(source: &str) -> Diagnostic {
    let expected = scarp::parse(source).unwrap_err();
    let mut tokens = lex(source).unwrap();
    assert_eq!(tokens.pop().unwrap().kind, TokenKind::Eof);
    assert_eq!(parser::parse(&tokens).unwrap_err(), expected, "{source}");
    expected
}

fn assert_location(
    source: &str,
    primary: &str,
    opening: &str,
    context: &str,
    message: &str,
) -> Diagnostic {
    let error = parse_both(source);
    assert_eq!(error.kind, DiagnosticKind::UnexpectedToken, "{error:?}");
    let at = if primary.is_empty() {
        source.len()
    } else {
        source.rfind(primary).unwrap()
    };
    assert_eq!(error.span, Span::new(at, at + primary.len()), "{source}");
    let opener = source.rfind(opening).unwrap() + opening.len() - 1;
    assert_eq!(error.related.len(), 1, "{source}: {error:?}");
    assert_eq!(error.related[0].span, Span::new(opener, opener + 1));
    assert_eq!(error.related[0].message, format!("this opens {context}"));
    assert!(
        error.message.contains(message),
        "{source}: {error:?}; expected {message:?}"
    );
    error
}

#[test]
fn variant_declaration_boundaries_follow_the_innermost_type_or_case_list() {
    for (source, primary, opening, context) in [
        ("variant Event {]", "]", "{", "the variant declaration"),
        ("variant Event {", "", "{", "the variant declaration"),
        (
            "variant Event { Ready, )",
            ")",
            "{",
            "the variant declaration",
        ),
        ("variant Event { Ready,", "", "{", "the variant declaration"),
        (
            "variant Event { Ready ]",
            "]",
            "{",
            "the variant declaration",
        ),
        (
            "variant Event { Ready(]",
            "]",
            "Ready(",
            "the variant payload type",
        ),
        (
            "variant Event { Ready(",
            "",
            "Ready(",
            "the variant payload type",
        ),
        (
            "variant Event { Ready(integer}",
            "}",
            "Ready(",
            "the variant payload type",
        ),
        (
            "variant Event { Ready(integer",
            "",
            "Ready(",
            "the variant payload type",
        ),
        (
            "variant Event { Ready(list<integer)",
            ")",
            "list<",
            "the list type",
        ),
    ] {
        let source = format!("// \u{732b}\u{1f642}\r\n{source}");
        let error = assert_location(&source, primary, opening, context, "expected");
        if !primary.is_empty() && !context.contains("list type") {
            assert_eq!(error.help.as_deref(), Some(MISMATCH), "{source}");
        }
    }
}

#[test]
fn case_separator_and_empty_payload_type_have_distinct_repairs() {
    for source in [
        "variant Event { Ready Failed }",
        "variant Event { Ready(integer) Failed }",
    ] {
        let error = assert_location(
            source,
            "Failed",
            "{",
            "the variant declaration",
            "',' between variant cases",
        );
        assert!(error
            .help
            .as_deref()
            .unwrap()
            .contains("separate variant cases"));
    }
    let error = assert_location(
        "variant Event { Ready() }",
        ")",
        "Ready(",
        "the variant payload type",
        "a payload type",
    );
    assert!(error.help.as_deref().unwrap().contains("omit parentheses"));
}

#[test]
fn malformed_specialized_constructors_are_parsed_as_types_not_as_new_variables() {
    let source = "bind value = new option<list<integer>:Some(3);";
    let error = assert_location(
        source,
        ":",
        "option<",
        "the option or result type",
        "'>' after a type",
    );
    assert!(error.help.as_deref().unwrap().contains("option or result"));
    let source = "bind value = new result<integer>::Ok(3);";
    let error = parse_both(source);
    assert_eq!(&source[error.span.start..error.span.end], ">");
    assert!(error.message.contains("',' between result type arguments"));
    let source = "bind value = new option<unknown>::Some(3);";
    let error = parse_both(source);
    assert_eq!(&source[error.span.start..error.span.end], "unknown");

    // There is intentionally no lookahead token-count bound masking the
    // actual type-depth limit; the type parser reports the incoming type.
    let source = format!(
        "bind value = new option<{}integer{}>::Some(3);",
        "list<".repeat(40),
        ">".repeat(40)
    );
    let error = parse_both(&source);
    assert!(error.message.contains("nesting exceeds"), "{error:?}");
    assert_eq!(&source[error.span.start..error.span.end], "list");
}

#[test]
fn colon_separator_requires_adjacency_even_across_comments() {
    for name in ["State", "lib.State", "option<integer>"] {
        for separator in [": :", ":/* note */:", ":\r\n:"] {
            let source = format!("bind value = new {name}{separator}Ready();");
            let error = parse_both(&source);
            assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
            assert_eq!(&source[error.span.start..error.span.end], separator);
            assert!(error
                .message
                .contains("must not contain whitespace or comments"));
        }
    }
    for source in [
        "bind value = new State:Ready();",
        "bind value = new option<integer>:Ready();",
    ] {
        let error = parse_both(source);
        assert_eq!(&source[error.span.start..error.span.end], "Ready");
        assert!(error
            .help
            .as_deref()
            .unwrap()
            .contains("two adjacent colons"));
    }
}

#[test]
fn constructor_payload_closers_and_extra_arguments_point_to_payload_opener() {
    for (source, primary, opening, context) in [
        (
            "bind item = new State::Ready(]",
            "]",
            "Ready(",
            "the variant constructor payload",
        ),
        (
            "bind item = new State::Ready(",
            "",
            "Ready(",
            "the variant constructor payload",
        ),
        (
            "bind item = new State::Ready(1}",
            "}",
            "Ready(",
            "the variant constructor payload",
        ),
        (
            "bind item = new State::Ready([list: 1)",
            ")",
            "[",
            "the list literal",
        ),
        (
            "bind item = new option<integer>::Some(2",
            "",
            "Some(",
            "the variant constructor payload",
        ),
    ] {
        assert_location(source, primary, opening, context, "expected");
    }
    let error = assert_location(
        "bind item = new State::Ready(1, 2);",
        ",",
        "Ready(",
        "the variant constructor payload",
        "')' after the payload",
    );
    assert!(error.help.as_deref().unwrap().contains("tuple expression"));
}

#[test]
fn match_cases_distinguish_body_closer_and_nested_binding_pattern_errors() {
    for (source, primary, opening, context, message) in [
        ("match on x {", "", "{", "the match cases", "'case' or '}'"),
        (
            "match on x { case Ready {} ]",
            "]",
            "x {",
            "the match cases",
            "'case' or '}'",
        ),
        (
            "match on x { case Ready(]",
            "]",
            "Ready(",
            "the match payload pattern",
            "a payload pattern",
        ),
        (
            "match on x { case Ready(a]",
            "]",
            "Ready(",
            "the match payload pattern",
            "')' after",
        ),
        (
            "match on x { case Ready((a, [b, c)",
            ")",
            "[",
            "the array destructuring pattern",
            "']'",
        ),
        (
            "match on x { case Ready({left: a right: b}) {} }",
            "right",
            "Ready({",
            "the record destructuring pattern",
            "',' between",
        ),
    ] {
        let source = format!("// \u{732b}\r\n{source}");
        assert_location(&source, primary, opening, context, message);
    }
    for (source, primary, help) in [
        ("match on x { case Ready() {} }", ")", "use '_'"),
        (
            "match on x { case Ready(a, b) {} }",
            ",",
            "nested tuple pattern",
        ),
    ] {
        let error = assert_location(
            source,
            primary,
            "Ready(",
            "the match payload pattern",
            "expected",
        );
        assert!(error.help.as_deref().unwrap().contains(help));
    }
}

#[test]
fn missing_record_field_binding_retains_its_group_and_does_not_blame_outer_tuple() {
    for (source, primary) in [
        ("bind (outer, {field:", ""),
        ("bind (outer, {field:]", "]"),
        ("bind (outer, {field:}) = item;", "}"),
        ("bind (outer, {field:,}) = item;", ","),
    ] {
        let error = assert_location(
            source,
            primary,
            "{",
            "the record destructuring pattern",
            "a binding pattern after ':'",
        );
        if primary == "]" {
            assert_eq!(error.help.as_deref(), Some(MISMATCH));
        }
    }
}

#[test]
fn valid_nested_payload_and_pattern_execute_unchanged() {
    let source = r#"
        record Pair { left: integer, right: integer }
        variant Event { Missing, Ready(tuple<record Pair, integer>), }
        bind e = new Event::Ready((new Pair { left: 7, right: 11 }, 3));
        match on e {
            case Missing { print("none"); }
            case Ready(({left: a, right: b,}, c)) { print(a + b + c); }
        }
        bind nested = new option<result<integer, string>>::Some(new result<integer, string>::Ok(19));
        match on nested {
            case Some(r) {
                match on r { case Ok(n) { print(n); } case Err(_) { print("err"); } }
            }
            case None { print("none"); }
        }
    "#;
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(output, b"21\n19\n");
}

#[test]
fn malformed_program_has_no_output_even_after_valid_print() {
    let source = "println(14); match on x { case Ready((a, [b, c) }";
    let mut output = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut output).unwrap_err() else {
        panic!("expected a parse diagnostic");
    };
    assert!(output.is_empty());
    assert_eq!(error, scarp::parse(source).unwrap_err());
}

static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "scarp-alpha5-parser-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn inspect_ast_text_and_json_show_only_innermost_pattern_opener() {
    let source = "// \u{732b}\r\nmatch on x { case Ready(({field: [v, ]}, [a, b})) {} }";
    let bad = source.find("b}").unwrap() + 1;
    let opening = source.rfind('[').unwrap();
    let where_bad = location(source, bad);
    let where_open = location(source, opening);
    let fixture = Fixture::new();
    let file = fixture.0.join("pattern.srp");
    fs::write(&file, source).unwrap();
    for json in [false, true] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_scarp"));
        command.args(["inspect", "ast"]);
        if json {
            command.arg("--diagnostic-format=json");
        }
        let output = command.arg(&file).output().unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(
            stderr
                .matches("this opens the array destructuring pattern")
                .count(),
            1
        );
        assert!(!stderr.contains("this opens the match payload pattern"));
        if json {
            assert!(stderr.contains("\"code\":\"E0004\""));
            assert!(stderr.contains(&format!("\"span\":[{bad},{}]", bad + 1)));
            assert!(stderr.contains(&format!(
                "\"start\":{{\"line\":{},\"column\":{}}}",
                where_bad.line, where_bad.column
            )));
            assert!(stderr.contains(&format!(
                "\"span\":[{opening},{}],\"start\":{{\"line\":{},\"column\":{}}}",
                opening + 1,
                where_open.line,
                where_open.column
            )));
        } else {
            assert!(stderr.contains(MISMATCH));
        }
    }
}
