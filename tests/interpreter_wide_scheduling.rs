use std::io::Cursor;

#[test]
fn a_wide_collection_resumes_input_without_losing_or_reordering_children() {
    let calls = std::iter::repeat("read_line()")
        .take(40)
        .collect::<Vec<_>>()
        .join(", ");
    let source = format!("bind items = [list: {calls}]; print(items[0], items[31], items[39]);");
    let input: String = (0..40).map(|index| format!("line-{index}\n")).collect();
    let mut reader = Cursor::new(input.as_bytes());
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_input(&source, &mut reader, &mut out, &mut err).unwrap();
    assert_eq!(reader.position(), input.len() as u64);
    assert_eq!(out, b"line-0 line-31 line-39\n");
    assert!(err.is_empty());
}

#[test]
fn a_wide_map_evaluates_keys_and_values_in_written_order_before_sorting() {
    let entries = (1..=20)
        .rev()
        .map(|key| format!("observe({key}): observe({})", key + 100))
        .collect::<Vec<_>>()
        .join(", ");
    let source = format!(
        "funcra observe(n: integer) -> integer {{ print(n); return n; }}\n\
         bind actual = [map: {entries}]; print(map_get_or(actual, 1, -1));"
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    let expected: String = (1..=20)
        .rev()
        .flat_map(|key| [key, key + 100])
        .chain([101])
        .map(|value| format!("{value}\n"))
        .collect();
    assert_eq!(out, expected.as_bytes());
}

#[test]
fn wide_input_failure_leaves_the_unvisited_line_unconsumed_and_output_pending() {
    let calls = std::iter::repeat("read_line()")
        .take(40)
        .collect::<Vec<_>>()
        .join(", ");
    let source = format!("print(\"pending\"); bind items = [array: {calls}];");
    let mut reader = Cursor::new(b"v\n".repeat(40));
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let result = scarp::run_with_input_and_options(
        &source,
        &mut reader,
        &mut out,
        &mut err,
        scarp::ExecutionOptions::default(),
        scarp::InputLimits {
            max_reads: 39,
            ..scarp::InputLimits::default()
        },
    );
    let scarp::RunError::Diagnostic(error) = result.unwrap_err() else {
        panic!("expected read limit diagnostic");
    };
    assert_eq!(error.kind, scarp::diagnostics::DiagnosticKind::InputLimit);
    assert_eq!(reader.position(), 39 * 2);
    assert!(out.is_empty() && err.is_empty());
}
