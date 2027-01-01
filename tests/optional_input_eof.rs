use std::io::Cursor;

use scarp::{diagnostics::DiagnosticKind, ExecutionOptions, InputLimits, RunError};

#[test]
fn prompting_fallback_distinguishes_eof_from_a_valid_empty_line() {
    for (bytes, expected) in [
        (b"".as_slice(), b"prompt> fallback\n".as_slice()),
        (b"\r\n".as_slice(), b"prompt> \n".as_slice()),
    ] {
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        scarp::run_with_interactive_input(
            r#"print(ask_or("prompt> ", "fallback"));"#,
            &mut Cursor::new(bytes),
            &mut stdout,
            &mut stderr,
        )
        .unwrap();
        assert_eq!(stdout, expected);
        assert!(stderr.is_empty());
    }
}

#[test]
fn prompting_fallback_never_swallows_malformed_input() {
    let mut reader = Cursor::new(b"bad:\xff\n next\n");
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let error = scarp::run_with_interactive_input(
        r#"print("pending"); print(ask_or("prompt> ", "fallback"));"#,
        &mut reader,
        &mut stdout,
        &mut stderr,
    )
    .unwrap_err();
    let RunError::Diagnostic(error) = error else {
        panic!("expected invalid input encoding diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::InputEncoding);
    assert_eq!(reader.position(), 6);
    assert_eq!(stdout, b"prompt> ");
    assert!(stderr.is_empty());
}

#[test]
fn handled_eof_attempts_still_count_against_the_read_quota() {
    let source = r#"
        print(read_line_or("first"));
        print(try_read_line());
        print(read_line_or("third"));
    "#;
    for max_reads in [2, 3] {
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        let result = scarp::run_with_input_and_options(
            source,
            &mut Cursor::new(b""),
            &mut stdout,
            &mut stderr,
            ExecutionOptions::default(),
            InputLimits {
                max_reads,
                ..InputLimits::default()
            },
        );
        if max_reads == 3 {
            result.unwrap();
            assert_eq!(stdout, b"first\n(false, \"\")\nthird\n");
        } else {
            let RunError::Diagnostic(error) = result.unwrap_err() else {
                panic!("expected input-limit diagnostic");
            };
            assert_eq!(error.kind, DiagnosticKind::InputLimit);
            assert!(stdout.is_empty());
        }
        assert!(stderr.is_empty());
    }
}
