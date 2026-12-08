use scarp::{
    diagnostics::DiagnosticKind,
    numeric::{self, Builtin},
    value::Value,
    ExecutionOptions, RunError,
};

fn evaluate(
    operation: Builtin,
    text: &str,
    needle: &str,
    work: u64,
) -> Result<Value, DiagnosticKind> {
    numeric::evaluate_with_text_limit(
        operation,
        &[Value::from(text), Value::from(needle)],
        work,
        0,
    )
    .map_err(|error| error.kind)
}

#[test]
fn mixed_utf8_search_results_are_scalar_indices_but_probes_are_byte_metered() {
    for prefix in [0, 1, 7, 8, 9, 63, 64, 65, 4096] {
        let text = format!(
            "{}म🌍a𐀀\u{301}中a{}",
            "x".repeat(prefix),
            "Y".repeat(prefix)
        );
        let expected = text.chars().position(|ch| ch == 'a').unwrap() as i64;
        let expected_last = text
            .chars()
            .enumerate()
            .filter(|&(_, c)| c == 'a')
            .last()
            .unwrap()
            .0 as i64;
        let first = text.find('a').unwrap() as u64;
        let last = text.rfind('a').unwrap() as u64;
        let len = text.len() as u64;
        // Preprocessing costs eight; each candidate costs two. Finds
        // separately charge the byte prefix before reporting scalar index.
        for (operation, work, result) in [
            (
                Builtin::TextFind,
                8 + 2 * (first + 1) + first,
                Value::Integer(expected),
            ),
            (
                Builtin::TextRFind,
                8 + 2 * (len - last) + last,
                Value::Integer(expected_last),
            ),
            (
                Builtin::TextContains,
                8 + 2 * (first + 1),
                Value::Boolean(true),
            ),
            (Builtin::TextCount, 8 + 2 * len, Value::Integer(2)),
        ] {
            assert_eq!(evaluate(operation, &text, "a", work), Ok(result));
            assert_eq!(
                evaluate(operation, &text, "a", work - 1),
                Err(DiagnosticKind::ExecutionLimit)
            );
        }
        for (operation, expected) in [
            (Builtin::TextFind, Value::Integer(-1)),
            (Builtin::TextRFind, Value::Integer(-1)),
            (Builtin::TextContains, Value::Boolean(false)),
            (Builtin::TextCount, Value::Integer(0)),
        ] {
            assert_eq!(evaluate(operation, &text, "z", 8 + 2 * len), Ok(expected));
            assert_eq!(
                evaluate(operation, &text, "z", 7 + 2 * len),
                Err(DiagnosticKind::ExecutionLimit)
            );
        }
    }
}

#[test]
fn failed_second_pass_replacement_does_not_publish_stdout_or_stderr() {
    let text = "म".repeat(257) + "a" + &"🌍".repeat(255) + "a";
    let source = format!(
        "print(\"pending\"); eprint(\"pending\"); bind t=\"{text}\"; print(text_replace(t,\"a\",\"a🌍\"));"
    );
    let options = |max_steps| {
        let defaults = ExecutionOptions::default();
        ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps,
                ..defaults.limits
            },
            ..defaults
        }
    };
    let (mut low, mut high) = (0, 50_000);
    assert!(scarp::check_with_options(&source, options(high)).is_ok());
    while low < high {
        let tested = (low + high) / 2;
        if scarp::check_with_options(&source, options(tested)).is_ok() {
            high = tested;
        } else {
            low = tested + 1;
        }
    }
    let ok: String = text.replace('a', "a🌍") + "\n";
    for shortfall in [1, 2, 7, 8, 64, 257] {
        let limited = options(high - shortfall);
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let RunError::Diagnostic(diag) =
            scarp::run_with_io_and_options(&source, &mut out, &mut err, limited).unwrap_err()
        else {
            panic!("expected metered failure");
        };
        assert_eq!(diag.kind, DiagnosticKind::ExecutionLimit);
        assert!(out.is_empty() && err.is_empty());
    }
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_io_and_options(&source, &mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, ("pending\n".to_owned() + &ok).as_bytes());
    assert_eq!(err, b"pending\n");
}
