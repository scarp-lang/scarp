use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind},
    limits::ExecutionUsage,
    resolver::{CallableCatalog, HostArguments},
    value::Value,
    ExecutionOptions, RunError,
};
use std::mem::size_of;

const SNAPSHOT_OVERHEAD: usize = 64;
const SAMPLE: &str = "λ🧪";

fn bound(bytes: usize) -> ExecutionOptions {
    ExecutionOptions {
        max_capture_bytes: bytes,
        max_tuple_bytes: 0,
        ..ExecutionOptions::default()
    }
}

fn run(source: &str, bytes: usize) -> (Vec<u8>, Vec<u8>) {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::check_with_options(source, bound(bytes)).unwrap();
    scarp::run_with_io_and_options(source, &mut out, &mut err, bound(bytes)).unwrap();
    (out, err)
}

fn failure(source: &str, bytes: usize) -> Diagnostic {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let expected = scarp::check_with_options(source, bound(bytes)).unwrap_err();
    assert_eq!(expected.kind, DiagnosticKind::CaptureLimit);
    let RunError::Diagnostic(actual) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, bound(bytes)).unwrap_err()
    else {
        panic!("expected a capture diagnostic");
    };
    assert_eq!(actual, expected);
    assert!(
        out.is_empty() && err.is_empty(),
        "output must remain atomic"
    );
    actual
}

fn text_capture(text: &str) -> usize {
    // Nested text is quoted and may need up to six bytes per input byte.
    6 * text.len() + 2
}

fn list_capture() -> usize {
    SNAPSHOT_OVERHEAD + "[list: ]".len() + size_of::<Value>() + text_capture(SAMPLE)
}

fn map_capture() -> usize {
    SNAPSHOT_OVERHEAD
        + "map<integer, string>".len()
        + 8
        + size_of::<(Value, Value)>()
        + 8
        + text_capture(SAMPLE)
}

#[test]
fn list_snapshots_charge_their_full_logical_payload_before_publishing() {
    let source = r#"print([list: "λ🧪"]);"#;
    assert_eq!(
        run(source, list_capture()),
        ("[list: \"λ🧪\"]\n".as_bytes().to_vec(), Vec::new())
    );
    let error = failure(source, list_capture() - 1);
    assert_eq!(&source[error.span.start..error.span.end], source);
}

#[test]
fn map_snapshots_charge_their_full_logical_payload_before_publishing() {
    let source = r#"eprint([map: 2: "λ🧪"]);"#;
    assert_eq!(
        run(source, map_capture()),
        (Vec::new(), "[map: 2: \"λ🧪\"]\n".as_bytes().to_vec())
    );
    let error = failure(source, map_capture() - 1);
    assert_eq!(&source[error.span.start..error.span.end], source);
}

#[test]
fn shared_list_snapshots_and_pending_stdout_stderr_charge_independently() {
    let source = r#"bind original = [list: "λ🧪"];
        bind alias = original;
        print("keep"); eprint("keep");
        print(original, alias);"#;
    // Both aliases keep the same payload alive, but logical quota is per
    // snapshot, including the internal separator and both preceding events.
    let exact = 2 * (SNAPSHOT_OVERHEAD + "keep".len()) + 2 * list_capture() + SNAPSHOT_OVERHEAD + 1;
    assert_eq!(
        run(source, exact),
        (
            "keep\n[list: \"λ🧪\"] [list: \"λ🧪\"]\n"
                .as_bytes()
                .to_vec(),
            b"keep\n".to_vec()
        )
    );
    let diagnostic = failure(source, exact - 1);
    assert_eq!(
        &source[diagnostic.span.start..diagnostic.span.end],
        "print(original, alias);"
    );
}

#[test]
fn host_receipts_report_dynamic_collection_capture_on_success() {
    let source = r#"funcra emit() -> unit { print([list: "λ🧪"]); eprint([map: 2: "λ🧪"]); }"#;
    let emit = CallableCatalog::from_program(scarp::compile(source).unwrap())
        .bind_exact(0)
        .unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let mut usage = ExecutionUsage::default();
    let result = emit
        .invoke_bound_with_usage_and_options(
            HostArguments::positional(Vec::new()),
            &mut out,
            &mut err,
            bound(list_capture() + map_capture()),
            &mut usage,
        )
        .unwrap();
    assert_eq!(result, Value::Unit);
    assert_eq!(usage.capture_bytes, list_capture() + map_capture());
    assert_eq!(usage.prints, 2);
    assert_eq!(usage.tuple_bytes, 0);
    assert!(usage.array_bytes > 0);
    assert_eq!(out, "[list: \"λ🧪\"]\n".as_bytes());
    assert_eq!(err, "[map: 2: \"λ🧪\"]\n".as_bytes());
}
