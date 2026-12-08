use scarp::{
    diagnostics::DiagnosticKind,
    numeric::{self, Builtin},
    value::Value,
    ExecutionOptions, RunError,
};

fn record(source: &str, work: u64, bytes: usize) -> Result<Value, DiagnosticKind> {
    numeric::evaluate_with_text_limit(Builtin::TextReverse, &[Value::from(source)], work, bytes)
        .map_err(|d| d.kind)
}

#[test]
fn ascii_reverse_is_a_byte_permutation_including_control_characters() {
    let mut random = 0xe645_71da_u32;
    for width in [
        0, 1, 7, 31, 32, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097, 65536,
    ] {
        let text: String = (0..width)
            .map(|_| {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                char::from((random & 127) as u8)
            })
            .collect();
        let expected: Vec<u8> = text.as_bytes().iter().rev().copied().collect();
        let work = 2 * (width as u64).max(1);
        let actual = record(&text, work, width).unwrap();
        assert_eq!(actual.as_str().unwrap().as_bytes(), expected);
        assert_eq!(
            record(actual.as_str().unwrap(), work, width)
                .unwrap()
                .as_str(),
            Some(text.as_str())
        );
    }
}

#[test]
fn a_nonascii_scalar_anywhere_preserves_scalar_reversal() {
    for offset in [0, 1, 7, 8, 62, 63, 64, 65, 127, 128, 4095, 4096] {
        for scalar in ['é', 'न', '\u{301}', '🌍', '\u{10ffff}'] {
            let text = format!(
                "{}{scalar}{}",
                "z".repeat(offset),
                "y".repeat(4096 - offset)
            );
            let expected = format!(
                "{}{scalar}{}",
                "y".repeat(4096 - offset),
                "z".repeat(offset)
            );
            let n = text.len();
            let value = record(&text, 2 * n as u64, n).unwrap();
            assert_eq!(value.as_str(), Some(expected.as_str()));
        }
    }
}

#[test]
fn both_paths_charge_exact_result_storage_and_work_in_the_existing_order() {
    for text in [
        "ab".repeat(31),
        "ab".repeat(32),
        "ab".repeat(2049),
        "ab".repeat(2049) + "🌍",
    ] {
        let n = text.len();
        let work = 2 * n as u64;
        assert!(record(&text, work, n).is_ok());
        assert_eq!(
            record(&text, work - 1, n),
            Err(DiagnosticKind::ExecutionLimit)
        );
        assert_eq!(
            record(&text, work, n - 1),
            Err(DiagnosticKind::TextConstruction)
        );
        assert_eq!(
            record(&text, n as u64 - 1, n - 1),
            Err(DiagnosticKind::ExecutionLimit)
        );
        assert_eq!(
            record(&text, n as u64, n - 1),
            Err(DiagnosticKind::TextConstruction)
        );
    }
}

#[test]
fn distinct_result_retains_input_and_does_not_expose_pending_output_on_quota_failure() {
    let input = "a".repeat(1024) + "b";
    let source = format!(
        "print(\"pending\"); eprint(\"warn\"); bind s=\"{input}\"; bind r=text_reverse(s); print(text_slice(s,0,1),text_slice(r,0,1));"
    );
    let mut out = Vec::new();
    let mut err = Vec::new();
    let limited = ExecutionOptions {
        max_text_bytes: 2 * input.len() - 1,
        ..ExecutionOptions::default()
    };
    let failure = scarp::run_with_io_and_options(&source, &mut out, &mut err, limited).unwrap_err();
    let RunError::Diagnostic(error) = failure else {
        panic!("expected a text budget diagnostic");
    };
    assert_eq!(error.kind, DiagnosticKind::TextConstruction);
    assert!(out.is_empty() && err.is_empty());

    let exact = ExecutionOptions {
        max_text_bytes: 2 * input.len() + 2,
        ..ExecutionOptions::default()
    };
    scarp::run_with_io_and_options(&source, &mut out, &mut err, exact).unwrap();
    assert_eq!(out, b"pending\na b\n");
    assert_eq!(err, b"warn\n");
}
