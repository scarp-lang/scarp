use std::io::{BufRead, BufReader, Cursor};

use scarp::{diagnostics::DiagnosticKind, ExecutionOptions, InputLimits, RunError};

#[test]
fn buffered_and_fragmented_lines_agree_for_crlf_empty_and_final_unterminated_input() {
    let source = r#"
        print(read_line());
        print(read_line());
        print(try_read_line());
        print(try_read_line());
    "#;
    let payload = "éन\r\n\r\nlast\r".as_bytes();
    let mut contiguous = Cursor::new(payload);
    let mut fragmented = BufReader::with_capacity(1, Cursor::new(payload));
    for mut reader in [
        &mut contiguous as &mut dyn BufRead,
        &mut fragmented as &mut dyn BufRead,
    ] {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        scarp::run_with_input(source, &mut reader, &mut out, &mut err).unwrap();
        assert_eq!(out, "éन\n\n(true, \"last\\r\")\n(false, \"\")\n".as_bytes());
        assert!(err.is_empty());
    }
}

#[test]
fn invalid_complete_line_consumes_only_its_raw_bytes_and_never_writes_pending_output() {
    let payload = b"bad:\xff\r\nnext\n";
    let mut reader = Cursor::new(&payload[..]);
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let failure = scarp::run_with_input(
        "print(\"pending\"); print(read_line());",
        &mut reader,
        &mut out,
        &mut err,
    )
    .unwrap_err();
    let RunError::Diagnostic(error) = failure else {
        panic!("expected invalid UTF-8 diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::InputEncoding);
    assert_eq!(reader.position(), 7);
    assert!(out.is_empty() && err.is_empty());
    scarp::run_with_input("print(read_line());", &mut reader, &mut out, &mut err).unwrap();
    assert_eq!(out, b"next\n");
    assert_eq!(reader.position(), payload.len() as u64);
}

#[test]
fn buffered_line_pays_for_crlf_before_any_bytes_are_consumed() {
    let mut reader = Cursor::new("éन\r\nnext\n".as_bytes());
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let options = ExecutionOptions {
        max_text_bytes: 6,
        ..ExecutionOptions::default()
    };
    let failure = scarp::run_with_input_and_options(
        "print(\"pending\"); print(read_line());",
        &mut reader,
        &mut out,
        &mut err,
        options,
        InputLimits::default(),
    )
    .unwrap_err();
    let RunError::Diagnostic(error) = failure else {
        panic!("expected text allocation diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::TextConstruction);
    assert_eq!(reader.position(), 0);
    assert!(out.is_empty() && err.is_empty());
}
