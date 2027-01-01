use scarp::{
    ast::{ExpressionKind, Statement},
    diagnostics::DiagnosticKind,
};

#[test]
fn long_not_chains_preserve_each_original_operator_span_without_recursion() {
    let expected_depth = 8192;
    let prefix = "not /* हिन्दी 🧪 */ ";
    let source = format!("bind x = {}false;", prefix.repeat(expected_depth));
    let ast = scarp::parse(&source).unwrap();
    let Statement::Declaration { initializer, .. } = &ast.statements[0] else {
        panic!("expected binding");
    };
    let mut current = initializer.root();
    for offset in 0..expected_depth {
        let node = &initializer.nodes()[current];
        let ExpressionKind::Not {
            operand,
            operator_span,
        } = node.kind
        else {
            panic!("expected prefix at offset {offset}");
        };
        let expected_byte = "bind x = ".len() + offset * prefix.len();
        assert_eq!(operator_span.start, expected_byte);
        assert_eq!(operator_span.end, expected_byte + 3);
        assert_eq!(&source[operator_span.start..operator_span.end], "not");
        assert_eq!(node.span.start, expected_byte);
        assert_eq!(node.span.end, source.len() - 1);
        assert!(operand < current);
        current = operand;
    }
    assert!(matches!(
        initializer.nodes()[current].kind,
        ExpressionKind::Boolean(false)
    ));
}

#[test]
fn not_chains_bind_to_comparisons_before_and_or() {
    let src = "print(not false and false, not (false and false), not 1 < 2, not not true, not false or false);";
    let mut out = Vec::new();
    scarp::run(src, &mut out).unwrap();
    assert_eq!(out, b"false true false true true\n");
}

#[test]
fn malformed_not_operands_keep_precise_byte_diagnostics() {
    let source = "// शून्य\nbind a = not /* 👋 */ not ,;";
    let error = scarp::parse(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
    let comma = source.find(',').unwrap();
    assert_eq!(error.span.start, comma);
    assert_eq!(error.span.end, comma + 1);
}

#[test]
fn tokens_after_an_explicit_generic_call_do_not_join_the_not_range() {
    let source = r#"
        pure funcra id<T>(value:T)->T { return value; }
        print(not id::<boolean>(true) and not not id::<boolean>(false));
        print(not id::<boolean>(false));
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"false\ntrue\n");
}
