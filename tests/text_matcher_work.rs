//! Portable semantics and resource checks for allocation-free substring search.
use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::{self, Builtin as B},
    value::Value,
    ExecutionLimits, ExecutionOptions, RunError,
};

fn host(function: B, args: &[Value], steps: u64, bytes: usize) -> Value {
    numeric::evaluate_with_text_limit(function, args, steps, bytes).unwrap()
}

fn binary_words(max: usize, allow_empty: bool) -> Vec<String> {
    let mut words = Vec::new();
    for len in usize::from(!allow_empty)..=max {
        for mask in 0..(1 << len) {
            words.push(
                (0..len)
                    .map(|i| if mask >> i & 1 == 0 { 'a' } else { 'b' })
                    .collect(),
            );
        }
    }
    words
}

#[test]
fn all_short_binary_words_agree_with_naive_overlapping_and_nonoverlapping_scans() {
    let needles = binary_words(6, false);
    for text in binary_words(8, true) {
        let hay = Value::from(text.as_str());
        for needle in &needles {
            let args = [hay.clone(), Value::from(needle.as_str())];
            let positions: Vec<_> = text
                .as_bytes()
                .windows(needle.len())
                .enumerate()
                .filter_map(|(i, w)| (w == needle.as_bytes()).then_some(i))
                .collect();
            let mut last_end = 0;
            let count = positions
                .iter()
                .filter(|&&i| {
                    if i < last_end {
                        return false;
                    }
                    last_end = i + needle.len();
                    true
                })
                .count();
            for (op, expected) in [
                (B::TextFind, positions.first().map_or(-1, |&i| i as i64)),
                (B::TextRFind, positions.last().map_or(-1, |&i| i as i64)),
                (B::TextCount, count as i64),
            ] {
                assert_eq!(
                    host(op, &args, 200, 0).as_integer(),
                    Some(expected),
                    "{op:?}: {text:?}/{needle:?}"
                );
            }
        }
    }
}

#[test]
fn mixed_width_unicode_uses_scalar_indices_and_exact_literal_equality() {
    for (source, pattern, first, last, count, replaced) in [
        ("é🌍e\u{301}é🌍", "é🌍", 0, 4, 2, "X e\u{301}X "),
        ("अआअआअ", "अआअ", 0, 2, 1, "X आअ"),
        ("🌍🌍🌍", "🌍🌍", 0, 1, 1, "X 🌍"),
        ("é🌍é", "e\u{301}", -1, -1, 0, "é🌍é"),
        ("a\0ब\0a", "\0", 1, 3, 2, "aX बX a"),
    ] {
        let args = [Value::from(source), Value::from(pattern)];
        assert_eq!(host(B::TextFind, &args, 300, 0).as_integer(), Some(first));
        assert_eq!(host(B::TextRFind, &args, 300, 0).as_integer(), Some(last));
        assert_eq!(host(B::TextCount, &args, 300, 0).as_integer(), Some(count));
        assert_eq!(
            host(B::TextContains, &args, 300, 0),
            Value::Boolean(first >= 0)
        );
        let args = [args[0].clone(), args[1].clone(), Value::from("X ")];
        assert_eq!(
            host(B::TextReplace, &args, 400, replaced.len()).as_str(),
            Some(replaced)
        );
        if count > 0 {
            assert_eq!(
                numeric::evaluate_with_text_limit(B::TextReplace, &args, 400, replaced.len() - 1)
                    .unwrap_err()
                    .kind,
                Kind::TextConstruction
            );
        }
    }
}

#[test]
fn almost_matching_long_needle_has_linear_metered_work_without_scratch_allocation() {
    let prefix = "a".repeat(65_536);
    let hay = format!("{prefix}b");
    let needle = format!("{}b", "a".repeat(4096));
    let args = [Value::from(hay), Value::from(needle)];
    for op in [B::TextFind, B::TextRFind] {
        assert_eq!(host(op, &args, 400_000, 0).as_integer(), Some(61_440));
    }
    assert_eq!(host(B::TextCount, &args, 400_000, 0).as_integer(), Some(1));
    assert_eq!(
        host(B::TextContains, &args, 400_000, 0),
        Value::Boolean(true)
    );
    assert_eq!(
        numeric::evaluate_with_text_limit(B::TextFind, &args, 4_000, 0)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn repetitive_nonoverlapping_replacements_fit_bounded_work() {
    let args = [
        Value::from("ab".repeat(16_384)),
        Value::from("abab"),
        Value::from("🌍"),
    ];
    assert_eq!(
        host(B::TextCount, &args[..2], 100_000, 0).as_integer(),
        Some(8192)
    );
    let bytes = 8192 * 4;
    assert_eq!(
        host(B::TextReplace, &args, 200_000, bytes)
            .as_str()
            .unwrap(),
        "🌍".repeat(8192)
    );
    let same = [args[0].clone(), args[1].clone(), args[1].clone()];
    assert_eq!(host(B::TextReplace, &same, 5, 0), same[0]);
}

#[test]
fn a_second_pass_work_failure_discards_all_ordinary_output() {
    let source = r#"
        bind t=text_repeat("ab",500);
        print("not yet");
        eprint("not yet either");
        print(text_replace(t,"abab","🌍"));
    "#;
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 3_800,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(failure) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap_err()
    else {
        panic!("expected metered limit")
    };
    assert_eq!(failure.kind, Kind::ExecutionLimit);
    assert!(out.is_empty() && err.is_empty());
}
