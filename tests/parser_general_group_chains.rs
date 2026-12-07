use scarp::{
    ast::{ExpressionKind, Statement},
    diagnostics::DiagnosticKind,
    parser::MAX_EXPRESSION_DEPTH,
};

fn grouping(depth: usize, leaf: &str) -> String {
    format!("{}{leaf}{}", "(".repeat(depth), ")".repeat(depth))
}

#[test]
fn max_depth_noninteger_group_wrappers_keep_every_byte_span() {
    let prefix = "// हिंदी 🧪\r\nbind value = ";
    let literal = "\"नमस्ते )(\"";
    let source = format!("{prefix}{};", grouping(MAX_EXPRESSION_DEPTH, literal));
    let ast = scarp::parse(&source).unwrap();
    let Statement::Declaration { initializer, .. } = &ast.statements[0] else {
        panic!("expected binding");
    };
    let nodes = initializer.nodes();
    let mut index = initializer.root();
    for level in 0..MAX_EXPRESSION_DEPTH {
        let node = &nodes[index];
        let ExpressionKind::Group { expression } = node.kind else {
            panic!("missing group at level {level}");
        };
        assert_eq!(node.span.start, prefix.len() + level);
        assert_eq!(node.span.end, source.len() - level - 1);
        assert!(expression < index);
        index = expression;
    }
    assert_eq!(
        &source[nodes[index].span.start..nodes[index].span.end],
        literal,
    );
}

#[test]
fn innermost_tuple_call_and_conditional_use_the_normal_grammar() {
    let pair = grouping(20, "add(2, 7), \"text\"");
    let pick = grouping(20, "if true { pair[0] } else { 17 }");
    let collection = grouping(20, "[array: pair[0], 4]");
    let source = format!(
        "pure funcra add(x:integer,y:integer)->integer{{return x+y;}}\n\
         bind pair = {pair}; bind selected={pick}; bind xs={collection};\n\
         print(pair[1], selected, xs[1]);"
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"text 9 4\n");
}

#[test]
fn wrappers_with_operator_and_tuple_siblings_reenter_the_full_parser() {
    let leaf = grouping(12, "\"Scarp\"");
    let tuple = format!("({leaf}, 8)");
    let arithmetic = format!("({} * 5)", grouping(12, "2 + 3"));
    let source = format!("bind x = ({tuple}); print(x[0] + \" Lang\", x[1], {arithmetic});");
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"Scarp Lang 8 25\n");
}

#[test]
fn overdepth_and_broken_inner_tokens_keep_their_own_diagnostic_bytes() {
    let prefix = "// विश्व\nbind x = ";
    let source = format!("{prefix}{};", grouping(MAX_EXPRESSION_DEPTH + 1, "true"));
    let err = scarp::parse(&source).unwrap_err();
    assert_eq!(err.kind, DiagnosticKind::ExpressionNesting);
    assert_eq!(err.span.start, prefix.len() + MAX_EXPRESSION_DEPTH);
    assert_eq!(err.span.end, err.span.start + 1);

    let source = format!("{prefix}{};", grouping(12, "true and ,"));
    let err = scarp::parse(&source).unwrap_err();
    assert_eq!(err.kind, DiagnosticKind::UnexpectedToken);
    assert_eq!(&source[err.span.start..err.span.end], ",");
}

#[test]
fn unmatched_parentheses_without_terminal_eof_remain_precise() {
    let source = format!("bind x = {}false{}", "(".repeat(16), ")".repeat(4));
    let mut tokens = scarp::lexer::lex(&source).unwrap();
    let expected = scarp::parser::parse(&tokens).unwrap_err();
    tokens.pop();
    let actual = scarp::parser::parse(&tokens).unwrap_err();
    assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
    assert_eq!(actual.span.start, source.len());
}

#[test]
fn legal_deep_noninteger_groups_fit_a_small_embedded_host_stack() {
    let source = format!("bind x = {};", grouping(MAX_EXPRESSION_DEPTH, "true"));
    std::thread::Builder::new()
        .name("group-parser-small-stack".into())
        .stack_size(96 * 1024)
        .spawn(move || assert_eq!(scarp::parse(&source).unwrap().statements.len(), 1))
        .unwrap()
        .join()
        .unwrap();
}
