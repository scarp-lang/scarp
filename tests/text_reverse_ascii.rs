use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

#[test]
fn ascii_fast_path_preserves_exact_text_budget() {
    for size in [63, 64, 65, 127, 128, 129, 1024] {
        let text: String = "012abcXYZ!".chars().cycle().take(size).collect();
        let source = format!("print(text_reverse(\"{text}\"));");
        let expected = text.chars().rev().collect::<String>() + "\n";
        let mut options = ExecutionOptions {
            max_text_bytes: size * 2,
            ..ExecutionOptions::default()
        };
        let (mut out, mut err) = (Vec::new(), Vec::new());
        scarp::run_with_io_and_options(&source, &mut out, &mut err, options).unwrap();
        assert_eq!(out, expected.as_bytes());
        assert!(err.is_empty());

        options.max_text_bytes -= 1;
        out.clear();
        let RunError::Diagnostic(error) =
            scarp::run_with_io_and_options(&source, &mut out, &mut err, options).unwrap_err()
        else {
            panic!("expected text allocation diagnostic");
        };
        assert_eq!(error.kind, Kind::TextConstruction);
        assert!(out.is_empty() && err.is_empty());
    }
}

#[test]
fn long_mixed_utf8_still_reverses_scalar_values() {
    let text = format!("{}éक्ष🌍", "012abcXYZ!".repeat(16));
    let expected = text.chars().rev().collect::<String>() + "\n";
    let source = format!("print(text_reverse(\"{text}\"));");
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, expected.as_bytes());
}
