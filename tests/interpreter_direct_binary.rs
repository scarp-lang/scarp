use std::io::Cursor;

use scarp::{diagnostics::DiagnosticKind, RunError};

#[test]
fn direct_leaves_preserve_numeric_and_immutable_operand_types() {
    let source = r#"
        bind i = 3;
        bind f = 2.5;
        bind a = [array: 1, 2];
        bind b = [array: 1, 2];
        bind x = "α";
        bind y = "β";
        print(i + 4, f * 2.0, true != false, a == b, x + y);
        print(i < 4, f / 0.5);
    "#;
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(output, "7 5.0 true true αβ\ntrue 5.0\n".as_bytes());
    scarp::check(source).unwrap();
}

#[test]
fn nested_impure_operands_keep_the_suspending_path_and_source_order() {
    let source = r#"
        funcra get(label: string) -> string {
            print(label);
            return read_line();
        }
        bind suffix = "!";
        print(get("first") + get("second") + suffix);
    "#;
    let mut reader = Cursor::new(b"left\nright\n");
    let (mut output, mut error) = (Vec::new(), Vec::new());
    scarp::run_with_input(source, &mut reader, &mut output, &mut error).unwrap();
    assert_eq!(output, b"first\nsecond\nleftright!\n");
    assert!(error.is_empty());
    assert_eq!(reader.position(), 11);
}

#[test]
fn direct_division_error_uses_the_operator_span_and_discards_output() {
    let source = "print(\"pending\"); bind zero = 0; print(8 / zero);";
    let mut output = Vec::new();
    let RunError::Diagnostic(error) = scarp::run(source, &mut output).unwrap_err() else {
        panic!("expected division diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::DivisionByZero);
    assert_eq!(&source[error.span.start..error.span.end], "/");
    assert!(output.is_empty());
    assert_eq!(scarp::check(source).unwrap_err(), error);
}

#[test]
fn direct_integer_dispatch_keeps_fixed_width_comparisons_and_error_contracts() {
    let mut output = Vec::new();
    scarp::run(
        r#"
        bind two = 2;
        bind negative = -1;
        bind shift = 63;
        print(two == 2, two != 3, negative >>> shift, two & 3);
        "#,
        &mut output,
    )
    .unwrap();
    assert_eq!(output, b"true true 1 2\n");

    for (source, kind, operator) in [
        (
            "bind count = 64; print(1 << count);",
            DiagnosticKind::InvalidShift,
            "<<",
        ),
        (
            "bind m = -9223372036854775808; bind n = -1; print(m / n);",
            DiagnosticKind::ArithmeticOverflow,
            "/",
        ),
        (
            "bind m = -9223372036854775808; bind n = -1; print(m % n);",
            DiagnosticKind::ArithmeticOverflow,
            "%",
        ),
    ] {
        output.clear();
        let RunError::Diagnostic(error) = scarp::run(source, &mut output).unwrap_err() else {
            panic!("expected integer arithmetic diagnostic");
        };
        assert_eq!(error.kind, kind);
        assert_eq!(&source[error.span.start..error.span.end], operator);
        assert_eq!(scarp::check(source).unwrap_err(), error);
        assert!(output.is_empty());
    }
}
