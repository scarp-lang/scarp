use scarp::{
    diagnostics::{location, Diagnostic, DiagnosticKind, Span},
    lexer::{lex, TokenKind},
    parser,
};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const MISMATCH: &str =
    "check that the closing delimiter matches the corresponding opening delimiter";

fn parse_error(source: &str, explicit_eof: bool) -> Diagnostic {
    let mut tokens = lex(source).expect("fixture should tokenize");
    if !explicit_eof {
        assert_eq!(tokens.pop().expect("EOF token").kind, TokenKind::Eof);
    }
    parser::parse(&tokens).expect_err(source)
}

fn assert_related(error: &Diagnostic, context: &str, opening: usize) {
    assert_eq!(error.related.len(), 1, "{error:?}");
    assert_eq!(error.related[0].span, Span::new(opening, opening + 1));
    assert_eq!(error.related[0].message, format!("this opens {context}"));
}

struct BoundaryCase {
    source: &'static str,
    context: &'static str,
    opening: &'static str,
    closing: char,
}

#[test]
fn wrong_closer_at_list_boundaries_preserves_inner_context() {
    let cases = [
        BoundaryCase {
            source: "print(]",
            context: "the output arguments",
            opening: "(",
            closing: ']',
        },
        BoundaryCase {
            source: "print(1, }",
            context: "the output arguments",
            opening: "(",
            closing: '}',
        },
        BoundaryCase {
            source: "bind a = lookup(]",
            context: "the call arguments",
            opening: "(",
            closing: ']',
        },
        BoundaryCase {
            source: "bind a = lookup(1, ]",
            context: "the call arguments",
            opening: "(",
            closing: ']',
        },
        BoundaryCase {
            source: "bind a = lookup(1 }",
            context: "the call arguments",
            opening: "(",
            closing: '}',
        },
        BoundaryCase {
            source: "funcra example(]",
            context: "the function parameter list",
            opening: "(",
            closing: ']',
        },
        BoundaryCase {
            source: "funcra example(value: integer, }",
            context: "the function parameter list",
            opening: "(",
            closing: '}',
        },
        BoundaryCase {
            source: "bind a = [)",
            context: "the vector literal",
            opening: "[",
            closing: ')',
        },
        BoundaryCase {
            source: "bind a = [integer: 1, )",
            context: "the vector literal",
            opening: "[",
            closing: ')',
        },
        BoundaryCase {
            source: "bind a = [array: )",
            context: "the array literal",
            opening: "[",
            closing: ')',
        },
        BoundaryCase {
            source: "bind a = [array: 1, }",
            context: "the array literal",
            opening: "[",
            closing: '}',
        },
        BoundaryCase {
            source: "bind a = [list: 1, )",
            context: "the list literal",
            opening: "[",
            closing: ')',
        },
        BoundaryCase {
            source: "bind a = [map: 1: 2, }",
            context: "the map literal",
            opening: "[",
            closing: '}',
        },
        BoundaryCase {
            source: "bind a = (1, ]",
            context: "the tuple literal",
            opening: "(",
            closing: ']',
        },
        BoundaryCase {
            source: "bind a = (]",
            context: "the expression group",
            opening: "(",
            closing: ']',
        },
        BoundaryCase {
            source: "bind a = values[)",
            context: "the index",
            opening: "[",
            closing: ')',
        },
        BoundaryCase {
            source: "assert(]",
            context: "the assertion arguments",
            opening: "(",
            closing: ']',
        },
        BoundaryCase {
            source: "assert(true, }",
            context: "the assertion arguments",
            opening: "(",
            closing: '}',
        },
    ];
    for case in cases {
        let source = format!("// \u{732b}\r\n{}", case.source);
        let open = source.find(case.opening).unwrap();
        let wrong = source.rfind(case.closing).unwrap();
        for explicit_eof in [false, true] {
            let error = parse_error(&source, explicit_eof);
            assert_eq!(
                error.kind,
                DiagnosticKind::UnexpectedToken,
                "{source}: {error:?}"
            );
            assert_eq!(error.span, Span::new(wrong, wrong + 1), "{source}");
            assert_eq!(error.help.as_deref(), Some(MISMATCH), "{source}: {error:?}");
            assert_related(&error, case.context, open);
            let rendered = error.render("fixture.srp", &source);
            assert!(
                rendered.contains(&format!("this opens {}", case.context)),
                "{rendered}"
            );
            assert!(rendered.contains("fixture.srp:2:"), "{rendered}");
        }
    }
}

#[test]
fn missing_comma_between_values_points_to_next_value_and_opening() {
    for (source, context, opener, unexpected) in [
        ("print(1 2);", "the output arguments", "(", "2"),
        ("bind a = lookup(1 2);", "the call arguments", "(", "2"),
        (
            "funcra test(x: integer y: integer) -> unit {}",
            "the function parameter list",
            "(",
            "y:",
        ),
        ("bind a = [1 2];", "the vector literal", "[", "2"),
        ("bind a = [integer: 1 2];", "the vector literal", "[", "2"),
        ("bind a = [array: 1 2];", "the array literal", "[", "2"),
        ("bind a = [list: 1 2];", "the list literal", "[", "2"),
        ("bind a = [map: 1: 2 3: 4];", "the map literal", "[", "3:"),
        ("bind a = (1, 2 3);", "the tuple literal", "(", "3"),
    ] {
        let error = parse_error(source, true);
        assert_eq!(
            error.kind,
            DiagnosticKind::UnexpectedToken,
            "{source}: {error:?}"
        );
        let at = source.find(unexpected).unwrap();
        assert_eq!(error.span, Span::new(at, at + 1), "{source}");
        assert!(error.message.contains("',' or"), "{source}: {error:?}");
        assert!(
            error
                .help
                .as_deref()
                .unwrap_or_default()
                .contains("separate"),
            "{source}: {error:?}"
        );
        assert_related(&error, context, source.find(opener).unwrap());
    }
}

#[test]
fn nested_list_error_does_not_point_to_the_outer_call_or_list() {
    let source = "print(lookup([list: 1, ]), [array: 2, ));";
    let first_bad = source.rfind(')').unwrap();
    // The first expression is fine; the second has a wrong closer immediately
    // after a comma in an array. The outer calls must not steal its repair.
    let wrong = source.find("));").unwrap();
    assert!(wrong < first_bad);
    let error = parse_error(source, true);
    assert_eq!(error.span, Span::new(wrong, wrong + 1));
    assert_related(&error, "the array literal", source.rfind('[').unwrap());
}

#[test]
fn eof_in_nested_groups_indices_and_assertions_is_token_representation_independent() {
    for (source, context, opener) in [
        ("bind a = lookup([1,", "the vector literal", "["),
        ("bind a = (", "the expression group", "("),
        ("bind a = values[", "the index", "["),
        ("assert(", "the assertion arguments", "("),
        ("assert(true,", "the assertion arguments", "("),
        ("bind a = [map: 1: 2,", "the map literal", "["),
    ] {
        let explicit = parse_error(source, true);
        let implicit = parse_error(source, false);
        assert_eq!(explicit, implicit, "{source}");
        assert_eq!(explicit.span, Span::new(source.len(), source.len()));
        assert_related(&explicit, context, source.rfind(opener).unwrap());
    }
}

#[test]
fn typed_empty_collection_closer_relates_to_the_actual_type_opening() {
    for (source, context) in [
        ("bind a = [array: <integer]", "the empty array element type"),
        ("bind a = [list: <integer]", "the empty list element type"),
        ("bind a = [map: <integer, string]", "the empty map types"),
        (
            "bind a = [list: <list<integer>]",
            "the empty list element type",
        ),
    ] {
        let error = parse_error(source, true);
        let bad = source.rfind(']').unwrap();
        assert_eq!(error.span, Span::new(bad, bad + 1), "{source}");
        assert!(error.message.contains("'>' after a type"), "{error:?}");
        assert!(
            error.help.as_deref().unwrap().contains(context),
            "{error:?}"
        );
        assert_related(&error, context, source.find('<').unwrap());
    }
}

#[test]
fn tensor_axis_eof_and_mismatches_are_not_incorrect_extent_errors() {
    for source in [
        "bind matrix: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, )",
        "bind matrix: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0)",
        "bind matrix: tensor<float, 2, 2> = [[1.0, 2.0], [",
        "bind matrix: tensor<float, 2, 2> = [[1.0, 2.0], [3.0,",
        "bind matrix: tensor<float, 2, 2> = [[1.0, 2.0], [3.0, 4.0",
        "bind matrix = [tensor: <float, 2, 2> [[1.0, 2.0], [3.0, 4.0)",
    ] {
        let error = parse_error(source, true);
        let expected = if source.ends_with(')') {
            Span::new(source.len() - 1, source.len())
        } else {
            Span::new(source.len(), source.len())
        };
        assert_eq!(
            error.kind,
            DiagnosticKind::UnexpectedToken,
            "{source}: {error:?}"
        );
        assert_eq!(error.span, expected, "{source}");
        assert_related(&error, "the tensor axis", source.rfind('[').unwrap());
        assert!(!error.message.contains("requires exactly"), "{error:?}");
        assert_eq!(error, parse_error(source, false), "{source}");
    }
}

#[test]
fn real_tensor_shape_errors_and_missing_comma_are_distinct() {
    let short = "bind a: tensor<float, 2> = [1.0];";
    let early = parse_error(short, true);
    assert_eq!(early.kind, DiagnosticKind::TensorShape);
    assert!(
        early.message.contains("requires 2 entries, found 1"),
        "{early:?}"
    );
    let extra = "bind a: tensor<float, 2> = [1.0, 2.0, 3.0];";
    let excess = parse_error(extra, true);
    let at = extra.find("3.0").unwrap();
    assert_eq!(excess.kind, DiagnosticKind::TensorShape);
    assert_eq!(excess.span, Span::new(at, at + 3));
    assert_related(&excess, "the tensor axis", extra.find('[').unwrap());
    let missing = "bind a: tensor<float, 2> = [1.0 2.0];";
    let separator = parse_error(missing, true);
    assert_eq!(separator.kind, DiagnosticKind::UnexpectedToken);
    assert!(separator
        .message
        .contains("',' between tensor cells or rows"));
    assert_related(&separator, "the tensor axis", missing.find('[').unwrap());
}

#[test]
fn zero_cell_tensor_payload_retains_its_own_opener() {
    for source in [
        "bind t: tensor<float, 0> = [)",
        "bind t: tensor<float, 2, 0> = [",
        "bind t = [tensor: <float, 0> [)",
    ] {
        let error = parse_error(source, true);
        assert_eq!(
            error.kind,
            DiagnosticKind::UnexpectedToken,
            "{source}: {error:?}"
        );
        assert_related(
            &error,
            "the empty tensor payload",
            source.rfind('[').unwrap(),
        );
    }
}

#[test]
fn valid_delimiters_and_trailing_commas_are_not_changed() {
    for source in [
        "print(1, 2,);",
        "bind a = lookup(1, 2,);",
        "funcra f(a: integer, b: integer,) -> integer { return a + b; }",
        "bind a = [integer: 1, 2,];",
        "bind a = [array: 1, 2,];",
        "bind a = [list: 1, 2,];",
        "bind a = [map: 1: 2, 3: 4,];",
        "bind a = (1, 2,);",
        "bind a = (1);",
        "bind a = values[1];",
        "assert(true, \"ok\");",
        "bind a = [array: <integer>];",
        "bind a = [list: <list<integer>>];",
        "bind a = [map: <integer, list<integer>>];",
        "bind a: tensor<float, 2, 2> = [[1.0, 2.0,], [3.0, 4.0,],];",
        "bind a: tensor<float, 0> = [];",
        "bind a = [tensor: <float> 2.0];",
    ] {
        assert!(
            scarp::parse(source).is_ok(),
            "{source}: {:?}",
            scarp::parse(source)
        );
    }
}

static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let location = std::env::temp_dir().join(format!(
            "scarp-collection-delimiter-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&location).unwrap();
        Self(location)
    }
    fn inspect(&self, source: &str, json: bool) -> Output {
        let path = self.0.join("fixture.srp");
        fs::write(&path, source).unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_scarp"));
        command.args(["inspect", "ast"]);
        if json {
            command.arg("--diagnostic-format=json");
        }
        command.arg(path).output().unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn failure(output: Output) -> String {
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn inspect_ast_text_and_json_agree_on_unicode_crlf_inner_opener() {
    let fixture = Fixture::new();
    let line = "print(\"\u{732b}\", lookup([list: 1, )))";
    let source = format!("// prefix\r\n{line}");
    let open = source.rfind('[').unwrap();
    let bad = source.find(")))").unwrap();
    let opener = location(&source, open);
    let primary = location(&source, bad);
    let json = failure(fixture.inspect(&source, true));
    assert!(json.contains("\"code\":\"E0004\""), "{json}");
    assert!(
        json.contains(&format!("\"span\":[{bad},{}]", bad + 1)),
        "{json}"
    );
    assert!(
        json.contains(&format!(
            "\"start\":{{\"line\":{},\"column\":{}}}",
            primary.line, primary.column,
        )),
        "{json}"
    );
    let related = json.split_once("\"related\":[").unwrap().1;
    assert!(
        related.starts_with("{\"message\":\"this opens the list literal\""),
        "{json}"
    );
    assert!(
        related.contains(&format!(
            "\"span\":[{open},{}],\"start\":{{\"line\":{},\"column\":{}}}",
            open + 1,
            opener.line,
            opener.column,
        )),
        "{json}"
    );
    let human = failure(fixture.inspect(&source, false));
    assert!(human.contains(MISMATCH), "{human}");
    assert_eq!(
        human.matches("this opens the list literal").count(),
        1,
        "{human}"
    );
    assert!(!human.contains("this opens the call arguments"), "{human}");
}
