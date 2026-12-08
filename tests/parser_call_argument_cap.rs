use scarp::{
    ast::{ExpressionKind, PrintArgument, Statement},
    diagnostics::DiagnosticKind,
};

fn repeated(value: &str, count: usize) -> String {
    vec![value; count].join(",")
}

#[test]
fn maximum_variadic_call_and_trailing_comma_still_execute() {
    let args = repeated("6", 1024);
    let source = format!("print(integer_gcd({args},));");
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"6\n");
}

#[test]
fn first_excess_argument_is_reported_before_parsing_its_expression() {
    let args = repeated("1", 1024);
    for (suffix, marker) in [
        ("999);", "999"),
        ("extra: [list:] );", "extra"),
        ("extra: )", "extra"),
    ] {
        let source = format!("// हिन्दी 🧪\ninteger_gcd({args},{suffix}");
        let error = match scarp::parse(&source) {
            Ok(_) => panic!("parsed excess argument: {suffix}"),
            Err(error) => error,
        };
        assert_eq!(
            error.kind,
            DiagnosticKind::CallArguments,
            "{suffix}: {error}"
        );
        assert_eq!(&source[error.span.start..error.span.end], marker);
        assert!(error.message.contains("1024 arguments"));
    }
}

#[test]
fn late_missing_parenthesis_keeps_the_syntax_diagnostic() {
    let args = repeated("1", 1024);
    let source = format!("integer_gcd({args},");
    let error = scarp::parse(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
    assert!(error.message.contains("<eof>"));
}

#[test]
fn qualified_generic_call_obeys_the_bound_and_keeps_the_label_position() {
    let args = repeated("1", 1024);
    let source = format!("lib.fn_name::<integer>({args}, overflow: 3);");
    let error = match scarp::parse(&source) {
        Ok(_) => panic!("parsed excess qualified-call argument"),
        Err(error) => error,
    };
    assert_eq!(error.kind, DiagnosticKind::CallArguments);
    assert_eq!(&source[error.span.start..error.span.end], "overflow");
}

#[test]
fn output_forms_remain_outside_the_call_arity_limit() {
    let args = repeated("1", 1025);
    let source = format!("print({args});");
    let tree = scarp::parse(&source).unwrap();
    let Statement::Output { arguments, .. } = &tree.statements[0] else {
        panic!("expected multi-value output");
    };
    assert_eq!(arguments.len(), 1025);
    assert!(matches!(&arguments[1024], PrintArgument::Expression(value)
        if matches!(value.nodes()[value.root()].kind, ExpressionKind::Integer(1))));
}
