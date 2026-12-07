use scarp::{ast::Statement, diagnostics::DiagnosticKind, lexer, parser};

#[test]
fn every_split_boundary_through_max_depth_preserves_assignment_and_type_span() {
    let mut source = String::from("// हिंदी 🧪\n");
    for depth in 1..=scarp::types::MAX_COMPOSITE_DEPTH {
        let kind = format!("{}integer{}", "tuple<".repeat(depth), ">".repeat(depth));
        let value = format!("{}7{}", "(".repeat(depth), ",)".repeat(depth));
        source.push_str(&format!("bind x{depth}:{kind}={value};\n"));
    }
    let ast = scarp::parse(&source).unwrap();
    assert_eq!(ast.statements.len(), scarp::types::MAX_COMPOSITE_DEPTH);
    for (offset, statement) in ast.statements.iter().enumerate() {
        let Statement::Declaration {
            annotation: Some(annotation),
            initializer,
            ..
        } = statement
        else {
            panic!("expected an annotated binding");
        };
        let depth = offset + 1;
        assert_eq!(
            &source[annotation.span.start..annotation.span.end],
            format!("{}integer{}", "tuple<".repeat(depth), ">".repeat(depth)),
        );
        assert_eq!(source.as_bytes()[annotation.span.end], b'=');
        let span = initializer.nodes()[initializer.root()].span;
        assert_eq!(
            &source[span.start..span.end],
            format!("{}7{}", "(".repeat(depth), ",)".repeat(depth))
        );
    }
    scarp::compile(&source).unwrap();
}

#[test]
fn wrong_closer_and_missing_closer_highlight_only_the_virtual_byte() {
    for (kind, run, offending_offset) in [
        ("tuple<integer", ">>=", 1),
        ("tuple<tuple<integer", ">>>=", 2),
        ("tuple<tuple<integer", ">=", 1),
        ("tuple<tuple<tuple<integer", ">>=", 2),
    ] {
        let prefix = format!("// हिंदी 🧪\r\nbind x:{kind}");
        let text = format!("{prefix}{run}(2,);");
        let diagnostic = scarp::parse(&text).unwrap_err();
        assert_eq!(diagnostic.kind, DiagnosticKind::UnexpectedToken);
        assert_eq!(diagnostic.span.start, prefix.len() + offending_offset);
        assert_eq!(diagnostic.span.end, prefix.len() + offending_offset + 1);
    }
}

#[test]
fn nested_call_types_do_not_split_surrounding_arithmetic_operators() {
    let source = r#"
        pure funcra echo<T>(x:T)->T { return x; }
        var n=64;
        n>>>=1;
        n>>=1;
        bind value=echo::<tuple<tuple<integer>>>(((n,),));
        print(value[0][0],64>>>2,64>>2,64>=2);
    "#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"16 16 16 true\n");
}

#[test]
fn split_assignment_preserves_optional_eof_token_contract() {
    let source = "bind x:tuple<tuple<tuple<integer>>>=(((3,),),);";
    let mut tokens = lexer::lex(source).unwrap();
    let with_eof = parser::parse(&tokens).unwrap();
    tokens.pop();
    let without_eof = parser::parse(&tokens).unwrap();
    assert_eq!(format!("{with_eof:?}"), format!("{without_eof:?}"));
}
