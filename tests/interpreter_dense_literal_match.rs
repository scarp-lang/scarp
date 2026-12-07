#[test]
fn hot_dense_literal_sites_preserve_subject_effects_and_default_branches() {
    let arms = (0..32)
        .rev()
        .map(|key| format!("case {key} {{ return {}; }}", key + 100))
        .collect::<Vec<_>>()
        .join(" ");
    let source = format!(
        "funcra observe(n: integer) -> integer {{ print(n); return n; }}\n\
         funcra select(n: integer) -> integer {{\n\
           match on observe(n) {{ {arms} case _ {{ return -1; }} }}\n\
         }}\n\
         print(select(31), select(0), select(16), select(-1), select(40));"
    );
    let mut out = Vec::new();
    scarp::run(&source, &mut out).unwrap();
    assert_eq!(out, b"31\n0\n16\n-1\n40\n131 100 116 -1 -1\n");
    scarp::check(&source).unwrap();
}

#[test]
fn a_hot_match_with_insufficient_work_spends_its_affordable_prefix() {
    use scarp::{
        diagnostics::DiagnosticKind,
        limits::ExecutionUsage,
        resolver::{CallableCatalog, CallableSlotInvokeError, HostArguments},
        value::Value,
        ExecutionLimits, ExecutionOptions, RunError,
    };

    let arms = (0..32)
        .rev()
        .map(|key| format!("case {key} {{ result_count += 1; }}"))
        .collect::<Vec<_>>()
        .join(" ");
    let source = format!(
        "funcra find(n: integer) -> integer {{\n\
            print(\"pending\");\n\
            var result_count = 0;\n\
            repeat 3 as index {{ match on n {{ {arms} case _ {{ result_count += 100; }} }} }}\n\
            return result_count;\n\
        }}"
    );
    let program = scarp::compile(&source).unwrap();
    let signature = program.function_type_id(0).unwrap();
    let slot = CallableCatalog::from_program(program)
        .slot_bound(signature, 0)
        .unwrap();
    let mut success = ExecutionUsage::default();
    assert_eq!(
        slot.invoke_with_usage_and_options(
            HostArguments::positional(vec![Value::Integer(0)]),
            &mut Vec::new(),
            &mut Vec::new(),
            ExecutionOptions::default(),
            &mut success,
        )
        .unwrap(),
        Value::Integer(3)
    );
    let rejected = (0..success.steps).rev().find(|&max_steps| {
        let mut used = ExecutionUsage::default();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let failure = slot.invoke_with_usage_and_options(
            HostArguments::positional(vec![Value::Integer(0)]),
            &mut out,
            &mut err,
            ExecutionOptions {
                limits: ExecutionLimits {
                    max_steps,
                    ..ExecutionLimits::default()
                },
                ..ExecutionOptions::default()
            },
            &mut used,
        );
        let Err(CallableSlotInvokeError::Runtime(RunError::Diagnostic(error))) = failure else {
            return false;
        };
        if error.kind == DiagnosticKind::ExecutionLimit
            && source[error.span.start..error.span.end].starts_with("match on")
        {
            assert_eq!(used.steps, max_steps);
            assert_eq!(used.calls, 1);
            assert!(out.is_empty() && err.is_empty());
            true
        } else {
            false
        }
    });
    assert!(
        rejected.is_some(),
        "must observe the hot match failure span"
    );
}
