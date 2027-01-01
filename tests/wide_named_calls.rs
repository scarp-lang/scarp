use scarp::diagnostics::DiagnosticKind;

const WIDTH: usize = 96;

fn parameters(first_type: &str, remaining_type: &str) -> String {
    (0..WIDTH)
        .map(|n| {
            let kind = if n == 0 { first_type } else { remaining_type };
            format!("p{n:02}:{kind}")
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn named_values(skip: Option<usize>) -> String {
    (0..WIDTH)
        .rev()
        .filter(|&n| skip != Some(n))
        .map(|n| format!("p{n:02}:{n}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn numeric_function() -> String {
    format!(
        "pure funcra wide({})->integer{{return p00*1000+p95;}} ",
        parameters("integer", "integer")
    )
}

#[test]
fn wide_named_calls_evaluate_values_in_source_order_not_lookup_order() {
    let args = named_values(None)
        .replace("p95:95", "p95:observe(95)")
        .replace("p00:0", "p00:observe(3)");
    let source = format!(
        "funcra observe(n:integer)->integer{{print(n);return n;}} {}print(wide({args}));",
        numeric_function(),
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"95\n3\n3095\n");
}

#[test]
fn wide_named_context_guides_nested_return_only_generic_inference() {
    let args = named_values(None).replace("p00:0", "p00:empty()");
    let source = format!(
        "pure funcra empty<T>()->list<T>{{return [list: <T>];}}\n\
         pure funcra wide({})->list<integer>{{return p00;}}\n\
         bind x:list<integer>=wide({args}); print(list_len(x));",
        parameters("list<integer>", "integer"),
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"0\n");
}

#[test]
fn wide_named_errors_retain_first_supplied_missing_and_unknown_spans() {
    let definition = numeric_function();
    let args = named_values(None);
    let source = format!("{definition}print(wide({args},p95:0));");
    let error = scarp::compile(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::CallArguments);
    assert!(error.message.contains("was supplied twice"));
    assert_eq!(error.span.start, source.rfind("p95:0").unwrap());
    assert_eq!(error.related[0].span.start, source.find("p95:95").unwrap());

    let source = format!("{definition}print(wide({}));", named_values(Some(50)));
    let error = scarp::compile(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::CallArguments);
    assert_eq!(error.message, "missing required argument \"p50\"");
    let parameter = error.related[0].span;
    assert_eq!(parameter.start, definition.find("p50:integer").unwrap());
    assert_eq!(&source[parameter.start..parameter.end], "p50");

    let source = format!("{definition}print(wide({args},unknown:0));");
    let error = scarp::compile(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::CallArguments);
    assert_eq!(&source[error.span.start..error.span.end], "unknown");
    assert!(error.message.contains("unknown parameter"));
}

#[test]
fn dense_named_prefix_does_not_allow_a_later_positional_argument() {
    let source = format!(
        "{}print(wide({},1+2));",
        numeric_function(),
        named_values(None)
    );
    let error = scarp::compile(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::CallArguments);
    assert_eq!(
        error.message,
        "positional arguments must precede named arguments"
    );
    assert_eq!(&source[error.span.start..error.span.end], "1+2");
    let first = error.related[0].span;
    assert_eq!(&source[first.start..first.end], "p95");
}
