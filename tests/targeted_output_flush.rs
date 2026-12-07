use std::{
    cell::RefCell,
    io::{self, Cursor, Write},
    rc::Rc,
};

use scarp::{diagnostics::DiagnosticKind, RunError};

type Trace = Rc<RefCell<Vec<(bool, Vec<u8>)>>>;

struct Sink {
    stderr: bool,
    trace: Trace,
    fail_flush: bool,
}

impl Write for Sink {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.trace.borrow_mut().push((self.stderr, bytes.to_vec()));
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.trace.borrow_mut().push((self.stderr, Vec::new()));
        if self.fail_flush {
            return Err(io::Error::other("writer details should remain private"));
        }
        Ok(())
    }
}

fn execute(source: &str, fail_stdout_flush: bool) -> (Result<(), RunError>, Trace) {
    let trace = Trace::default();
    let (mut output, mut error) = (
        Sink {
            stderr: false,
            trace: trace.clone(),
            fail_flush: fail_stdout_flush,
        },
        Sink {
            stderr: true,
            trace: trace.clone(),
            fail_flush: false,
        },
    );
    let result =
        scarp::run_with_interactive_input(source, &mut Cursor::new(b""), &mut output, &mut error);
    (result, trace)
}

#[test]
fn empty_selected_flush_keeps_the_other_stream_ordered_and_still_flushes() {
    let source = r#"
        ewrite("a");
        flush_stdout();
        write("first");
        ewrite("b");
        flush_stdout();
        flush_stdout();
        ewrite("c");
        flush_stderr();
        flush_stderr();
        write("last");
    "#;
    let (result, trace) = execute(source, false);
    result.unwrap();
    assert_eq!(
        *trace.borrow(),
        [
            (false, vec![]),
            (false, b"first".to_vec()),
            (false, vec![]),
            (false, vec![]),
            (true, b"a".to_vec()),
            (true, b"b".to_vec()),
            (true, b"c".to_vec()),
            (true, vec![]),
            (true, vec![]),
            (false, b"last".to_vec()),
        ]
    );
}

#[test]
fn empty_selected_flush_reports_host_failure_without_publishing_the_other_stream() {
    let source = r#"ewrite("not visible"); flush_stdout();"#;
    let (result, trace) = execute(source, true);
    let RunError::Diagnostic(error) = result.unwrap_err() else {
        panic!("expected explicit stream flush diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::StreamFlush);
    assert_eq!(&source[error.span.start..error.span.end], "flush_stdout()");
    assert!(!error.message.contains("writer details"));
    assert_eq!(*trace.borrow(), [(false, vec![])]);
}
