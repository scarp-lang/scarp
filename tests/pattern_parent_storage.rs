use scarp::{diagnostics::DiagnosticKind, ExecutionOptions, RunError};

#[test]
fn deep_mixed_pattern_returns_to_remaining_array_record_and_tuple_siblings() {
    let source = r#"
        record Inner { pair: tuple<integer, string>, last: integer }
        record Outer { data: tuple<array<tuple<record Inner, integer>, 1>, string>, end_value: integer }
        bind snapshot = new Outer {
            data: ([array: (new Inner { pair: (3, "kept"), last: 7 }, 11)], "outer"),
            end_value: 13,
        };
        var {data: ([({last: after, pair: (first, label)}, nested)], marker), end_value: end_value} = snapshot;
        first += after;
        label = "changed";
        print(first, label, nested, marker, end_value);
        bind {data: ([({pair: (_, original_label)}, _)], _)} = snapshot;
        print(original_label);
    "#;
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(
        output,
        b"10 changed 11 outer 13
kept
"
    );
}

#[test]
fn deep_variant_and_plain_patterns_charge_before_a_binding_is_visible() {
    let source = r#"
        variant Signal {
            Active(tuple<tuple<tuple<tuple<tuple<tuple<integer, integer>, integer>, integer>, integer>, integer>, integer>),
            Quiet,
        }
        bind payload = ((((((1,2),4),8),16),32),64);
        bind stored = new Signal::Active(payload);
        print("queued");
        match on stored {
            case Active(((((((a,b),c),d),e),f),g)) { print(a+b+c+d+e+f+g); }
            case Quiet { print("quiet"); }
        }
        bind ((((((a,_),_),_),_),_),z) = payload;
        print(a,z);
    "#;
    let mut successful = 0;
    let mut rejected = 0;
    for steps in 0..180 {
        let mut output = Vec::new();
        let mut options = ExecutionOptions::default();
        options.limits.max_steps = steps;
        match scarp::run_with_options(source, &mut output, options) {
            Ok(()) => {
                successful += 1;
                assert_eq!(
                    output,
                    b"queued
127
1 64
"
                );
            }
            Err(RunError::Diagnostic(error)) => {
                rejected += 1;
                assert_eq!(error.kind, DiagnosticKind::ExecutionLimit);
                assert!(output.is_empty(), "step {steps} leaked output");
            }
            Err(error) => panic!("unexpected runtime failure: {error:?}"),
        }
    }
    assert!(successful > 0 && rejected > 0);
}
