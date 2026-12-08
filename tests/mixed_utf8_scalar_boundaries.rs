use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    numeric::{self, Builtin},
    value::Value,
    ExecutionOptions, RunError,
};

fn evaluate(
    operation: Builtin,
    text: &str,
    integers: &[i64],
    work: u64,
    bytes: usize,
) -> Result<Value, Diagnostic> {
    let args: Vec<_> = std::iter::once(Value::from(text))
        .chain(integers.iter().copied().map(Value::Integer))
        .collect();
    numeric::evaluate_with_text_limit(operation, &args, work, bytes)
}

#[test]
fn mixed_utf8_slices_keep_exact_metering_and_payload_bytes() {
    let text = "é🌏म\u{301}\0a".repeat(1024) + "𐀀";
    let scalars: Vec<_> = text.chars().collect();
    for (start, count) in [
        (1, 66),
        (63, 2),
        (64, 0),
        (65, 65),
        (2049, 1801),
        (6143, 2),
        (6145, 0),
    ] {
        let expected: String = scalars[start..start + count].iter().collect();
        let bounds = [start as i64, count as i64];
        let bytes = expected.len();
        let work = (text.len() + bytes.max(1)) as u64;
        assert_eq!(
            evaluate(Builtin::TextSlice, &text, &bounds, work, bytes)
                .unwrap()
                .as_str(),
            Some(expected.as_str())
        );
        assert_eq!(
            evaluate(Builtin::TextSlice, &text, &bounds, work - 1, bytes)
                .unwrap_err()
                .kind,
            Kind::ExecutionLimit
        );
        if bytes != 0 {
            assert_eq!(
                evaluate(Builtin::TextSlice, &text, &bounds, work, bytes - 1)
                    .unwrap_err()
                    .kind,
                Kind::TextConstruction
            );
        }
    }
}

#[test]
fn runtime_preserves_primary_argument_location_and_rolls_back_output() {
    let input = "é".repeat(64) + "🌏";
    for (bounds, selected) in [("66, 67", "66"), ("65, 67", "67"), ("64, 2", "2")] {
        let source = format!(
            "print(\"pending\"); eprint(\"pending\"); bind s=\"{input}\"; print(text_slice(s, {bounds}));"
        );
        let mut output = Vec::new();
        let mut errors = Vec::new();
        let RunError::Diagnostic(error) = scarp::run_with_io_and_options(
            &source,
            &mut output,
            &mut errors,
            ExecutionOptions::default(),
        )
        .unwrap_err() else {
            panic!("expected an out-of-range scalar diagnostic");
        };
        assert_eq!(error.kind, Kind::TextIndex);
        assert_eq!(&source[error.span.start..error.span.end], selected);
        assert!(output.is_empty() && errors.is_empty());
    }
}
