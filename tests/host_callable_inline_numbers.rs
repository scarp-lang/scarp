use scarp::{
    decimal::Decimal,
    diagnostics::{Diagnostic, DiagnosticKind as Kind},
    embedding::{
        HostArgumentLimits, HostArgumentUsage, HostInvocationCaps, HostInvocationError,
        HostInvocationLedger, HostQuotaResource,
    },
    limits::ExecutionUsage,
    modules::{self, MemorySourceLoader, ModuleCallableCatalog, ModuleLimits},
    resolver::{CallableCatalog, HostArguments, NamedCallableRef},
    value::{FixedInteger, Value, WideFixedInteger},
    ExecutionOptions, RunError,
};

fn callable(source: &str) -> NamedCallableRef {
    CallableCatalog::from_program(scarp::compile(source).unwrap())
        .bind_exact(0)
        .unwrap()
}

fn diagnostic(error: RunError) -> Diagnostic {
    match error {
        RunError::Diagnostic(error) => error,
        RunError::Output(error) => panic!("unexpected writer error: {error}"),
    }
}

fn invoke(target: &NamedCallableRef, value: Value) -> Result<Value, RunError> {
    target.invoke_with_io_and_options(
        vec![value],
        &mut Vec::new(),
        &mut Vec::new(),
        ExecutionOptions::default(),
    )
}

fn fixed(kind: scarp::value::ValueType, value: i128) -> Value {
    Value::FixedInteger(FixedInteger::new(kind, value).unwrap())
}

fn decimal(value: &str) -> Value {
    Value::Decimal(value.parse::<Decimal>().unwrap())
}

#[test]
fn the_host_round_trips_each_fixed_type_without_viewing_it_as_integer() {
    use scarp::value::ValueType as T;
    for (ty, min, max) in [
        (T::I8, i8::MIN as i128, i8::MAX as i128),
        (T::U8, 0, u8::MAX as i128),
        (T::I16, i16::MIN as i128, i16::MAX as i128),
        (T::U16, 0, u16::MAX as i128),
        (T::I32, i32::MIN as i128, i32::MAX as i128),
        (T::U32, 0, u32::MAX as i128),
        (T::I64, i64::MIN as i128, i64::MAX as i128),
        (T::U64, 0, u64::MAX as i128),
        (T::Isize, i64::MIN as i128, i64::MAX as i128),
        (T::Usize, 0, u64::MAX as i128),
    ] {
        let source = format!("pure funcra id(x: {ty}) -> {ty} {{ return x; }}");
        let target = callable(&source);
        for scalar in [min, max] {
            let wanted = fixed(ty, scalar);
            assert_eq!(wanted.kind(), ty);
            assert_eq!(invoke(&target, wanted.clone()).unwrap(), wanted);
        }
    }
    for (ty, samples) in [
        (
            "i128",
            [
                WideFixedInteger::from_i128(i128::MIN),
                WideFixedInteger::from_i128(i128::MAX),
            ],
        ),
        (
            "u128",
            [
                WideFixedInteger::from_u128(0),
                WideFixedInteger::from_u128(u128::MAX),
            ],
        ),
    ] {
        let target = callable(&format!("pure funcra id(x: {ty}) -> {ty} {{ return x; }}"));
        for scalar in samples {
            let wanted = Value::WideFixedInteger(scalar);
            assert_eq!(invoke(&target, wanted.clone()).unwrap(), wanted);
        }
    }
}

#[test]
fn exact_decimals_run_defaults_and_contracts_with_full_receipts() {
    let target = callable(
        "funcra add(x: decimal, y: decimal = 0.2d) -> decimal\n\
            needs x >= 0d;\n\
            ensures result == x + y;\n\
            { print(x + y); return x + y; }",
    );
    for (named, expected) in [(vec![], "0.3"), (vec![("y".into(), decimal("0.4"))], "0.5")] {
        let mut usage = ExecutionUsage::default();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let value = target
            .invoke_bound_with_usage_and_options(
                HostArguments::new(vec![decimal("0.100")], named),
                &mut out,
                &mut err,
                ExecutionOptions::default(),
                &mut usage,
            )
            .unwrap();
        assert_eq!(value, decimal(expected));
        assert_eq!(String::from_utf8(out).unwrap(), format!("{expected}\n"));
        assert!(err.is_empty());
        assert_eq!(usage.calls, 1);
        assert!(usage.steps > 0);
        assert_eq!(usage.bigint_bytes, 0);
    }
    assert_eq!(
        diagnostic(invoke(&target, decimal("-0.1")).unwrap_err()).kind,
        Kind::ContractViolation
    );
}

#[test]
fn mismatched_exact_kinds_do_not_coerce_or_run_any_host_body() {
    use scarp::value::{FiniteFloat, ValueType as T};
    let cases = [
        ("i8", fixed(T::U8, 7), "u8"),
        ("u64", fixed(T::Usize, 7), "usize"),
        (
            "i128",
            Value::WideFixedInteger(WideFixedInteger::from_u128(7)),
            "u128",
        ),
        ("u32", Value::Integer(7), "integer"),
        (
            "decimal",
            Value::Float(FiniteFloat::new(7.0).unwrap()),
            "float",
        ),
        ("integer", decimal("7"), "decimal"),
    ];
    for (ty, wrong, found) in cases {
        let source = format!("funcra echo(n: {ty}) -> {ty} {{ print(n); eprint(n); return n; }}");
        let target = callable(&source);
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let mut usage = ExecutionUsage {
            calls: 99,
            ..ExecutionUsage::default()
        };
        let failure = diagnostic(
            target
                .invoke_bound_with_usage_and_options(
                    HostArguments::new(vec![], vec![("n".into(), wrong)]),
                    &mut out,
                    &mut err,
                    ExecutionOptions::default(),
                    &mut usage,
                )
                .unwrap_err(),
        );
        assert_eq!(failure.kind, Kind::TypeMismatch);
        assert!(failure
            .message
            .contains(&format!("expects {ty}, found {found}")));
        assert!(source[failure.span.start..failure.span.end].contains('n'));
        assert!(out.is_empty() && err.is_empty());
        assert_eq!(usage, ExecutionUsage::default());
    }
}

#[test]
fn inline_values_consume_argument_slots_but_no_utf8_in_the_host_ledger() {
    let source = "pure funcra id(x: u128) -> u128 { return x; }";
    let program = scarp::compile(source).unwrap();
    let signature = program.function_type_id(0).unwrap();
    let slot = CallableCatalog::from_program(program)
        .slot_bound(signature, 0)
        .unwrap();
    let mut ledger = HostInvocationLedger::new(HostInvocationCaps {
        arguments: HostArgumentLimits {
            max_total_values: 1,
            max_total_utf8_bytes: 0,
            ..HostArgumentLimits::default()
        },
        ..HostInvocationCaps::default()
    });
    let input = Value::WideFixedInteger(WideFixedInteger::from_u128(u128::MAX));
    let mut invoke = || {
        ledger.invoke_slot(
            &slot,
            HostArguments::positional(vec![input.clone()]),
            (&mut Vec::new(), &mut Vec::new()),
            ExecutionOptions::default(),
        )
    };
    assert_eq!(invoke().unwrap(), input);
    assert!(matches!(
        invoke(),
        Err(HostInvocationError::Quota(error))
            if error.resource == HostQuotaResource::ArgumentValues
    ));
    assert_eq!(
        ledger.argument_usage(),
        HostArgumentUsage {
            supplied_values: 1,
            utf8_bytes: 0
        }
    );
    assert_eq!(ledger.attempts(), 1);
    assert_eq!(ledger.spent().calls, 1);
}

#[test]
fn unbounded_bigint_and_heap_collections_are_still_ineligible() {
    for (ty, wrong) in [
        ("bigint", Value::Integer(1)),
        ("array<i8, 1>", fixed(scarp::value::ValueType::I8, 1)),
        ("list<decimal>", decimal("1")),
        ("result<i128, decimal>", decimal("1")),
    ] {
        let target = callable(&format!("pure funcra id(x: {ty}) -> {ty} {{ return x; }}"));
        let error = diagnostic(invoke(&target, wrong).unwrap_err());
        assert_eq!(error.kind, Kind::FunctionUnsupported, "{ty}");
    }
}

#[test]
fn exported_module_slot_and_standalone_cli_share_exact_arithmetic() {
    let lib = "pub pure funcra adjust(x: decimal, delta: decimal = 0.2d) -> decimal { return x + delta; }";
    let main = "import \"lib.srp\" as lib; print(lib.adjust(0.1d));";
    let mut loader = MemorySourceLoader::new();
    loader.insert("lib.srp", lib).unwrap();
    loader.insert("main.srp", main).unwrap();
    let linked =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let lib_id = linked.imports_in(0).unwrap()[0].target;
    let catalog = ModuleCallableCatalog::from_program(linked);
    let target = catalog.bind_exported(lib_id, "adjust").unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let result = target
        .invoke_with_io_and_options(
            HostArguments::positional(vec![decimal("0.1")]),
            &mut out,
            &mut err,
            ExecutionOptions::default(),
        )
        .unwrap();
    assert_eq!(result, decimal("0.3"));
    assert!(out.is_empty() && err.is_empty());

    let root = std::env::temp_dir().join(format!("scarp-host-exact-inline-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    std::fs::write(root.join("main.srp"), main).unwrap();
    std::fs::write(root.join("lib.srp"), lib).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_scarp"))
        .arg("exec")
        .arg(root.join("main.srp"))
        .output();
    std::fs::remove_dir_all(root).unwrap();
    let output = output.unwrap();
    assert!(output.status.success(), "{:?}", output);
    assert_eq!(output.stdout, b"0.3\n");
    assert!(output.stderr.is_empty());
}
