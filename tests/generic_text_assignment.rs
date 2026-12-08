use scarp::diagnostics::DiagnosticKind;

const PRELUDE: &str = "pure funcra never<T>() -> T { return never::<T>(); }";

#[test]
fn text_multiply_assignment_contextualizes_a_generic_count_as_integer() {
    let source = format!(
        "{PRELUDE}
         var text = \"hé\";
         bind previous = text;
         text *= if false {{ never() }} else {{ 3 }};
         print(previous, text);
         text *= if false {{ never() }} else {{ 0 }};
         print(text_len(text));"
    );
    let mut output = Vec::new();
    scarp::run(&source, &mut output).unwrap();
    assert_eq!(output, "hé héhéhé\n0\n".as_bytes());
}

#[test]
fn concatenation_and_shifts_keep_their_own_contexts() {
    let source = format!(
        "{PRELUDE}
         var text = \"a\";
         text += if false {{ never() }} else {{ \"b\" }};
         var word = to_u8(2);
         word <<= if false {{ never() }} else {{ 2 }};
         print(text, word);"
    );
    let mut output = Vec::new();
    scarp::run(&source, &mut output).unwrap();
    assert_eq!(output, b"ab 8\n");
}

#[test]
fn explicit_wrong_type_in_text_multiply_reports_both_operator_and_target() {
    let source = format!("{PRELUDE}\nvar value = \"hi\";\nvalue *= never::<string>();");
    let error = scarp::compile(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TypeMismatch);
    assert!(error.message.contains("expected integer, found string"));
    assert_eq!(&source[error.span.start..error.span.end], "*=");
    assert_eq!(error.related.len(), 1);
    let declaration = error.related[0].span;
    assert_eq!(&source[declaration.start..declaration.end], "value");
}

#[test]
fn failing_text_repetition_does_not_commit_preceding_output() {
    let source = format!(
        "{PRELUDE}
         var text = \"abc\";
         print(\"pending\");
         text *= if false {{ never() }} else {{ -1 }};
         print(text);"
    );
    let mut output = Vec::new();
    let error = scarp::run(&source, &mut output).unwrap_err();
    let check = scarp::check(&source).unwrap_err();
    assert_eq!(check.kind, DiagnosticKind::TextConstruction);
    assert!(check.message.contains("must be nonnegative"));
    assert!(matches!(error, scarp::RunError::Diagnostic(error) if error == check));
    assert!(output.is_empty());
}
