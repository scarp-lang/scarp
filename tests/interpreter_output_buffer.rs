use scarp::{
    diagnostics::DiagnosticKind,
    interpreter::{execute_with_io, execute_with_io_and_options},
    ExecutionOptions, RunError,
};

#[test]
fn delayed_print_arguments_keep_nested_outputs_in_execution_order() {
    let program = scarp::compile(
        r#"
        funcra middle() -> string {
            print("inside");
            ewrite("diagnostic");
            return "middle";
        }
        print();
        write("one");
        print("left", middle(), "right");
        eprint("done");
        "#,
    )
    .unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    execute_with_io(&program, &mut out, &mut err).unwrap();
    assert_eq!(out, b"\noneinside\nleft middle right\n");
    assert_eq!(err, b"diagnosticdone\n");
}

#[test]
fn inline_and_spilled_output_respect_identical_run_and_check_budget_boundaries() {
    let source = r#"
        write("é");
        eprint(true, false);
        print();
    "#;
    let program = scarp::compile(source).unwrap();
    // Each snapshot contains a 64-byte event overhead. Charges include the
    // arguments, the separator between booleans and the no-argument newline.
    let exact = (64 + 2) + (64 + 8) + (64 + 1) + (64 + 8) + 64;
    for bytes in [exact - 1, exact] {
        let options = ExecutionOptions {
            max_capture_bytes: bytes,
            ..ExecutionOptions::default()
        };
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let run = execute_with_io_and_options(&program, &mut out, &mut err, options);
        let check = scarp::check_with_options(source, options);
        if bytes == exact {
            assert!(run.is_ok());
            assert!(check.is_ok());
            assert_eq!(out, "é\n".as_bytes());
            assert_eq!(err, b"true false\n");
        } else {
            let RunError::Diagnostic(error) = run.unwrap_err() else {
                panic!("expected capture-limit diagnostic");
            };
            assert_eq!(error.kind, DiagnosticKind::CaptureLimit);
            assert_eq!(check.unwrap_err(), error);
            assert!(out.is_empty() && err.is_empty());
        }
    }
}

#[test]
fn nested_multi_value_print_keeps_the_suspended_outer_buffer_separate() {
    let program = scarp::compile(
        r#"
        funcra inner() -> string {
            print("inside", 2, "values");
            return "inner-result";
        }
        print("outer prefix", 1, inner(), "outer tail");
        print("again", 3, true);
        "#,
    )
    .unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    execute_with_io(&program, &mut out, &mut err).unwrap();
    assert_eq!(
        out,
        b"inside 2 values\nouter prefix 1 inner-result outer tail\nagain 3 true\n"
    );
    assert!(err.is_empty());
}
