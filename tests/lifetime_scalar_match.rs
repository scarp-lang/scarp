use scarp::{diagnostics::DiagnosticKind, ExecutionOptions, InputLimits, RunError};
use std::io::Cursor;

fn invoke(source: &str, steps: u64) -> (Result<(), RunError>, Vec<u8>, Vec<u8>) {
    let mut input = Cursor::new(
        b"observed
",
    );
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut options = ExecutionOptions::default();
    options.limits.max_steps = steps;
    let result = scarp::run_with_input_and_options(
        source,
        &mut input,
        &mut stdout,
        &mut stderr,
        options,
        InputLimits::default(),
    );
    (result, stdout, stderr)
}

#[test]
fn literal_match_arm_is_still_validated_even_when_liveness_can_prune_it() {
    let source = r#"
        match on ("नमस्ते") {
            case "नमस्ते" { print("matched"); }
            case _ { print(missing_binding); }
        }
    "#;
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::UnknownName);
    assert_eq!(&source[error.span.start..error.span.end], "missing_binding");
}

#[test]
fn static_dispatch_still_charges_long_unmatched_utf8_cases_at_runtime() {
    let prefix = "é".repeat(90);
    let source = format!(
        r#"
        funcra f(payload: string) -> string {{
            bind line = read_line();
            print("pending");
            match on ("{prefix}c") {{
                case "{prefix}a" {{ print(payload); }}
                case "{prefix}b" {{ print("wrong"); }}
                case "{prefix}c" {{ print("selected"); }}
                case _ {{ print("fallback"); }}
            }}
            return line;
        }}
        print(f("unused"));
    "#
    );
    // Skipping comparisons in runtime would incorrectly make this equal to
    // the cost of a first-case hit.
    let one_fewer_case = source.replace(&format!("case \"{prefix}a\" {{ print(payload); }}"), "");
    let min_steps = |text: &str| {
        (1..200)
            .find(|&steps| invoke(text, steps).0.is_ok())
            .unwrap()
    };
    let complete = min_steps(&source);
    // One candidate plus ceil(181 UTF-8 bytes / 64) comparison work.
    assert_eq!(complete - min_steps(&one_fewer_case), 4);
    let (result, stdout, stderr) = invoke(&source, complete);
    result.unwrap();
    assert_eq!(stdout, b"pending\nselected\nobserved\n");
    assert!(stderr.is_empty());
    let (result, stdout, stderr) = invoke(&source, complete - 1);
    let RunError::Diagnostic(error) = result.unwrap_err() else {
        panic!("expected execution-limit diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::ExecutionLimit);
    assert!(stdout.is_empty());
    assert!(stderr.is_empty());
}
