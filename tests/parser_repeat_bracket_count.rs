use scarp::{
    ast::{Statement, Statement::Repeat},
    diagnostics::DiagnosticKind,
};

fn run(source: &str) -> Vec<u8> {
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    out
}

#[test]
fn a_bracket_literal_can_begin_an_integer_repeat_count() {
    let source = r#"
        var repeat = (7, 11);
        repeat [0] = 8;
        print(repeat);
        repeat [integer: 3][0] as i { print(i); }
        repeat [array: 2][0] as j { print(j + 10); }
    "#;
    let tree = scarp::parse(source).unwrap();
    assert!(matches!(
        tree.statements[1],
        Statement::Assign { index: Some(_), .. }
    ));
    assert!(matches!(tree.statements[3], Repeat { .. }));
    assert!(matches!(tree.statements[4], Repeat { .. }));
    assert_eq!(run(source), b"(8, 11)\n0\n1\n2\n10\n11\n");
}

#[test]
fn nested_brackets_and_quotes_do_not_terminate_repeat_lookahead_early() {
    let source = r#"
        repeat [array:[array:if text_len("]; हिन्दी🌍") > 0 { 2 } else { 1 }]][0][0] as i {
            print(i);
        }
    "#;
    assert_eq!(run(source), b"0\n1\n");
}

#[test]
fn contextual_assignments_keep_original_index_and_operator_diagnostics() {
    let source = "var repeat=(7,11); repeat[(1)]=9; print(repeat);";
    assert_eq!(run(source), b"(7, 9)\n");
    let source = "var repeat=(7,11); repeat[computed]=9;";
    let error = scarp::parse(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TupleIndex);
    assert_eq!(&source[error.span.start..error.span.end], "computed");
    let source = "var repeat=(7,11); repeat [0] += 9;";
    let error = scarp::parse(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
    assert_eq!(&source[error.span.start..error.span.end], "+=");
    assert!(error.message.contains("indexed tuple assignment"));
}

#[test]
fn lookahead_walks_a_wide_literal_without_recursive_bracket_parsing() {
    let body = "0,".repeat(32_768);
    let source = format!("repeat [integer: 1,{body}][0] as i {{ print(i); }}");
    let tree = scarp::parse(&source).unwrap();
    assert_eq!(tree.statements.len(), 1);
    assert!(matches!(tree.statements[0], Repeat { .. }));
}

#[test]
fn malformed_count_does_not_capture_following_statement() {
    let source = "repeat [integer: 3 as i { print(i); } print(42);";
    let error = scarp::parse(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
    assert_eq!(&source[error.span.start..error.span.end], "as");
}
