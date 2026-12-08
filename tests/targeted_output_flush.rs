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

#[test]
fn compact_spacers_preserve_chunk_order_and_empty_value_writes_on_both_streams() {
    let source = r#"
        write("", "A", "", "B");
        flush_stdout();
        ewrite("C", "");
        flush_stderr();
        print("", "");
    "#;
    let (result, trace) = execute(source, false);
    result.unwrap();
    assert_eq!(
        *trace.borrow(),
        [
            (false, b" ".to_vec()),
            (false, b"A".to_vec()),
            (false, b" ".to_vec()),
            (false, b" ".to_vec()),
            (false, b"B".to_vec()),
            (false, vec![]),
            (true, b"C".to_vec()),
            (true, b" ".to_vec()),
            (true, vec![]),
            (false, b" ".to_vec()),
            (false, b"\n".to_vec()),
        ]
    );
}

#[test]
fn compact_empty_value_keeps_the_stream_switch_caused_by_its_leading_space() {
    let trace = Trace::default();
    let (mut stdout, mut stderr) = (
        Sink {
            stderr: false,
            trace: trace.clone(),
            fail_flush: false,
        },
        Sink {
            stderr: true,
            trace: trace.clone(),
            fail_flush: false,
        },
    );
    scarp::run_with_io(r#"ewrite("err"); write("", "");"#, &mut stdout, &mut stderr).unwrap();
    assert_eq!(
        *trace.borrow(),
        [
            (true, b"err".to_vec()),
            (true, vec![]),
            (false, b" ".to_vec()),
        ]
    );
}

#[test]
fn a_failing_space_write_never_writes_the_following_value() {
    #[derive(Default)]
    struct FailSpace(Vec<u8>);

    impl Write for FailSpace {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes == b" " {
                return Err(io::Error::other("private writer failure"));
            }
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let source = r#"write("A", "B"); ewrite("still pending"); flush_stdout();"#;
    let (mut stdout, mut stderr) = (FailSpace::default(), Vec::new());
    let result =
        scarp::run_with_interactive_input(source, &mut Cursor::new(b""), &mut stdout, &mut stderr);
    let RunError::Diagnostic(error) = result.unwrap_err() else {
        panic!("expected selected-stream write failure");
    };
    assert_eq!(error.kind, DiagnosticKind::StreamFlush);
    assert_eq!(&source[error.span.start..error.span.end], "flush_stdout()");
    assert_eq!(stdout.0, b"A");
    assert!(stderr.is_empty());
}

#[test]
fn suffix_then_interleaved_flushes_keep_every_prefix_byte_and_packed_space() {
    let source = r#"
        ewrite("first", "");
        ewrite("second");
        write("A", "", "B");
        flush_stdout();
        ewrite("third");
        write("C");
        ewrite("fourth");
        write("D");
        flush_stdout();
        flush_stderr();
        write("end");
    "#;
    let (result, trace) = execute(source, false);
    result.unwrap();
    assert_eq!(
        *trace.borrow(),
        [
            (false, b"A".to_vec()),
            (false, b" ".to_vec()),
            (false, b" ".to_vec()),
            (false, b"B".to_vec()),
            (false, vec![]),
            (false, b"C".to_vec()),
            (false, b"D".to_vec()),
            (false, vec![]),
            (true, b"first".to_vec()),
            (true, b" ".to_vec()),
            (true, b"second".to_vec()),
            (true, b"third".to_vec()),
            (true, b"fourth".to_vec()),
            (true, vec![]),
            (false, b"end".to_vec()),
        ]
    );
}

#[test]
fn each_selected_suffix_preserves_short_write_and_failed_flush_behavior() {
    struct Injected {
        budget: usize,
        bytes: Vec<u8>,
        flushes: usize,
        fail_flush: bool,
    }

    impl Write for Injected {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let count = self.budget.min(bytes.len());
            if count == 0 && !bytes.is_empty() {
                return Err(io::Error::other("private writer details"));
            }
            self.bytes.extend_from_slice(&bytes[..count]);
            self.budget -= count;
            Ok(count)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flushes += 1;
            if self.fail_flush {
                Err(io::Error::other("private flush details"))
            } else {
                Ok(())
            }
        }
    }

    for (side, matching, source) in [
        (
            false,
            "flush_stdout()",
            r#"ewrite("already visible"); flush_stderr();
               ewrite("held"); write("ABCD", "last"); flush_stdout();"#,
        ),
        (
            true,
            "flush_stderr()",
            r#"write("already visible"); flush_stdout();
               write("held"); ewrite("ABCD", "last"); flush_stderr();"#,
        ),
    ] {
        for (budget, fail_flush, expected, flushes) in [
            (2, false, b"AB".as_slice(), 0),
            (20, true, b"ABCD last".as_slice(), 1),
        ] {
            let mut injected = Injected {
                budget,
                bytes: Vec::new(),
                flushes: 0,
                fail_flush,
            };
            let mut opposite = Vec::new();
            let mut input = Cursor::new(b"");
            let result = if side {
                scarp::run_with_interactive_input(source, &mut input, &mut opposite, &mut injected)
            } else {
                scarp::run_with_interactive_input(source, &mut input, &mut injected, &mut opposite)
            };
            let RunError::Diagnostic(error) = result.unwrap_err() else {
                panic!("expected a flush diagnostic");
            };
            assert_eq!(error.kind, DiagnosticKind::StreamFlush);
            assert_eq!(&source[error.span.start..error.span.end], matching);
            assert!(!error.message.contains("private"));
            assert_eq!(injected.bytes, expected);
            assert_eq!(injected.flushes, flushes);
            assert_eq!(opposite, b"already visible");
        }
    }
}
