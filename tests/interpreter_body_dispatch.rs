use scarp::{
    diagnostics::DiagnosticKind,
    limits::ExecutionUsage,
    resolver::{CallableCatalog, CallableSlotInvokeError, HostArguments},
    value::Value,
    ExecutionLimits, ExecutionOptions, RunError,
};

const BODY: &str = r#"
funcra run_body(count: integer) -> integer {
    println("pending");
    var total = 0;
    repeat count as row {
        repeat 6 as col {
            if col == 1 { continue; }
            if col == 4 { break; }
            {
                bind text = "π";
                assert(text == "π");
                total += row + col;
            }
        }
    }
    return total;
}"#;

#[test]
fn synchronous_operations_preserve_host_receipts_and_failure_atomicity() {
    let program = scarp::compile(BODY).unwrap();
    let signature = program.function_type_id(0).unwrap();
    let slot = CallableCatalog::from_program(program)
        .slot_bound(signature, 0)
        .unwrap();
    let mut first_success = None;
    for max_steps in 0..512 {
        let mut usage = ExecutionUsage::default();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let result = slot.invoke_with_usage_and_options(
            HostArguments::positional(vec![Value::Integer(3)]),
            &mut out,
            &mut err,
            ExecutionOptions {
                limits: ExecutionLimits {
                    max_steps,
                    ..ExecutionLimits::default()
                },
                ..ExecutionOptions::default()
            },
            &mut usage,
        );
        assert!(err.is_empty());
        // The host preflights all nine initial frame slots before charging.
        assert_eq!(usage.calls, u64::from(max_steps >= 9));
        assert_eq!(usage.steps, if max_steps < 9 { 0 } else { max_steps });
        match result {
            Ok(value) => {
                assert_eq!(value, Value::Integer(24));
                assert_eq!(out, b"pending\n");
                first_success = Some(max_steps);
                break;
            }
            Err(CallableSlotInvokeError::Runtime(RunError::Diagnostic(error))) => {
                assert_eq!(error.kind, DiagnosticKind::ExecutionLimit);
                assert!(out.is_empty());
                assert!(!BODY[error.span.start..error.span.end].is_empty());
            }
            Err(error) => panic!("unexpected host error: {error:?}"),
        }
    }
    assert_eq!(first_success, Some(329));
}

#[test]
fn switch_between_dispatch_and_nested_output_expression_without_reordering() {
    let source = r#"
funcra value(index: integer) -> integer {
    print(index);
    repeat 2 as inner {
        if inner == 0 { continue; }
        break;
    }
    return index + 10;
}
repeat 5 as index {
    if index == 1 { continue; }
    if index == 3 { break; }
    print(value(index));
}
println("done");
"#;
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(out, b"0\n10\n2\n12\ndone\n");
    scarp::check(source).unwrap();
}
