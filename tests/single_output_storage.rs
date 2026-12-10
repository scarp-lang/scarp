use std::{
    cell::RefCell,
    io::{self, Cursor, Write},
};

use scarp::{diagnostics::DiagnosticKind, ExecutionOptions, RunError};

struct Writer<'a> {
    stream: &'static str,
    log: &'a RefCell<Vec<(&'static str, Vec<u8>)>>,
}

impl Write for Writer<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        assert!(!data.is_empty(), "empty writes must stay elided");
        self.log.borrow_mut().push((self.stream, data.to_vec()));
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.log.borrow_mut().push((self.stream, Vec::new()));
        Ok(())
    }
}

#[test]
fn single_values_preserve_stream_switches_nested_order_and_empty_writes() {
    let input = r#"
        funcra body() -> string { write("inner"); return "क"; }
        write("left"); ewrite(""); write("right"); eprint(body());
        print(""); write();
    "#;
    let log = RefCell::new(Vec::new());
    let stdout = &mut Writer {
        stream: "out",
        log: &log,
    };
    let stderr = &mut Writer {
        stream: "err",
        log: &log,
    };
    scarp::run_with_io(input, stdout, stderr).unwrap();
    let observed = log.into_inner();
    let expected = [
        ("out", "left"),
        ("out", "right"),
        ("out", "inner"),
        ("out", ""),
        ("err", "क"),
        ("err", "\n"),
        ("err", ""),
        ("out", "\n"),
    ];
    assert_eq!(
        observed,
        expected
            .into_iter()
            .map(|(stream, bytes)| (stream, bytes.as_bytes().to_vec()))
            .collect::<Vec<_>>(),
    );
}

#[test]
fn nested_explicit_flush_does_not_publish_outer_statement_or_other_stream() {
    let source = r#"
        funcra nested() -> string {
            ewrite("after");
            flush_stderr();
            return "result";
        }
        write("queued");
        print(nested());
        assert(false);
    "#;
    let log = RefCell::new(Vec::new());
    let stdout = &mut Writer {
        stream: "out",
        log: &log,
    };
    let stderr = &mut Writer {
        stream: "err",
        log: &log,
    };
    let RunError::Diagnostic(error) =
        scarp::run_with_interactive_input(source, &mut Cursor::new(b""), stdout, stderr)
            .unwrap_err()
    else {
        panic!("expected a runtime diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::AssertionFailure);
    assert_eq!(*log.borrow(), [("err", b"after".to_vec()), ("err", vec![])]);
}

#[test]
fn later_multi_argument_flush_does_not_publish_an_earlier_argument() {
    let source = r#"
        funcra fail() -> string {
            write("nested");
            flush_stdout();
            assert(false);
            return "unused";
        }
        write("top");
        print("private", fail());
    "#;
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let error =
        scarp::run_with_interactive_input(source, &mut Cursor::new(b""), &mut out, &mut err);
    assert!(matches!(error, Err(RunError::Diagnostic(_))));
    assert_eq!(out, b"topnested");
    assert!(err.is_empty());
}

#[test]
fn literal_and_expression_share_exact_capture_boundaries_with_check_mode() {
    for source in [
        r#"print("क");"#,
        r#"pure funcra payload() -> string { return "क"; } print(payload());"#,
    ] {
        let options = |max_capture_bytes| ExecutionOptions {
            max_capture_bytes,
            ..ExecutionOptions::default()
        };
        let mut output = Vec::new();
        let RunError::Diagnostic(error) =
            scarp::run_with_options(source, &mut output, options(66)).unwrap_err()
        else {
            panic!("expected capture diagnostic");
        };
        assert_eq!(error.kind, DiagnosticKind::CaptureLimit);
        assert_eq!(
            error,
            scarp::check_with_options(source, options(66)).unwrap_err()
        );
        assert!(output.is_empty());
        scarp::check_with_options(source, options(67)).unwrap();
        scarp::run_with_options(source, &mut output, options(67)).unwrap();
        assert_eq!(output, "क\n".as_bytes());
    }
}
