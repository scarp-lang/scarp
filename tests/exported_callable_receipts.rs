use std::io::{self, Cursor, Write};

use scarp::{
    diagnostics::DiagnosticKind,
    limits::ExecutionUsage,
    modules::{
        self, ExportedNamedCallable, ExportedSlotInvokeError, MemorySourceLoader,
        ModuleCallableCatalog, ModuleLimits, ModuleRunError, SourceId,
    },
    resolver::HostArguments,
    value::Value,
    ExecutionOptions, InputLimits,
};

fn fixture() -> (ModuleCallableCatalog, SourceId) {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "main.srp",
            "import \"ops.srp\" as ops; print(\"entry only\");",
        )
        .unwrap();
    loader
        .insert(
            "ops.srp",
            "// नमस्ते 🌍\r\n\
         pub funcra calc(n: integer, factor: integer = 3) -> integer {\r\n\
             print(n); return n * factor;\r\n\
         }\r\n\
         pub funcra read(n: integer = 1) -> string {\r\n\
             print(n); return read_line();\r\n\
         }\r\n\
         pub funcra fault(n: integer = 0) -> integer {\r\n\
             print(\"pending\"); return 10 / n;\r\n\
         }",
        )
        .unwrap();
    let linked =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let source = linked.imports_in(0).unwrap()[0].target;
    (ModuleCallableCatalog::from_program(linked), source)
}

fn handle(name: &str) -> ExportedNamedCallable {
    let (catalog, source) = fixture();
    catalog.bind_exported(source, name).unwrap()
}

fn stale() -> ExecutionUsage {
    ExecutionUsage {
        steps: 1000,
        calls: 200,
        prints: 50,
        input_bytes: 30,
        ..ExecutionUsage::default()
    }
}

#[test]
fn direct_export_and_export_constrained_slot_publish_identical_receipts() {
    let (catalog, source) = fixture();
    let target = catalog.bind_exported(source, "calc").unwrap();
    let slot = catalog
        .slot_exported(source, "calc", target.signature())
        .unwrap();
    let args = HostArguments::new(vec![], vec![("n".to_owned(), Value::Integer(5))]);
    let (mut direct, mut via_slot) = (stale(), stale());
    let (mut out, mut slot_out, mut err) = (Vec::new(), Vec::new(), Vec::new());

    assert_eq!(
        target
            .invoke_with_usage_and_options(
                args.clone(),
                &mut out,
                &mut err,
                ExecutionOptions::default(),
                &mut direct,
            )
            .unwrap(),
        Value::Integer(15)
    );
    assert_eq!(
        slot.invoke_with_usage_and_options(
            args,
            &mut slot_out,
            &mut err,
            ExecutionOptions::default(),
            &mut via_slot,
        )
        .unwrap(),
        Value::Integer(15)
    );
    assert_eq!(out, b"5\n");
    assert_eq!(out, slot_out);
    assert!(err.is_empty());
    assert_eq!(direct, via_slot);
    assert_eq!((direct.calls, direct.prints, direct.input_reads), (1, 1, 0));
    assert!(direct.steps > 0 && direct.capture_bytes > 0);
}

#[test]
fn reader_reports_consumed_raw_bytes_and_keeps_regression_parity_on_eof() {
    let (catalog, source) = fixture();
    let target = catalog.bind_exported(source, "read").unwrap();
    let slot = catalog
        .slot_exported(source, "read", target.signature())
        .unwrap();

    for bytes in [b"hello\r\n".as_slice(), b"".as_slice()] {
        let (mut input, mut slot_input) = (Cursor::new(bytes), Cursor::new(bytes));
        let (mut direct, mut via_slot) = (stale(), stale());
        let (mut out, mut err, mut slot_out, mut slot_err) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let actual = target.invoke_with_input_and_usage_and_options(
            HostArguments::default(),
            &mut input,
            (&mut out, &mut err),
            ExecutionOptions::default(),
            InputLimits::default(),
            &mut direct,
        );
        let indirect = slot.invoke_with_input_and_usage_and_options(
            HostArguments::default(),
            &mut slot_input,
            (&mut slot_out, &mut slot_err),
            ExecutionOptions::default(),
            InputLimits::default(),
            &mut via_slot,
        );
        assert_eq!(direct, via_slot);
        assert_eq!((direct.input_reads, direct.input_bytes), (1, bytes.len()));
        assert_eq!(input.position(), bytes.len() as u64);
        assert_eq!(input.position(), slot_input.position());
        assert_eq!(out, slot_out);
        assert!(err.is_empty() && slot_err.is_empty());
        if bytes.is_empty() {
            let Err(ModuleRunError::Diagnostic(diag)) = actual else {
                panic!("expected exported input EOF diagnostic");
            };
            let Err(ExportedSlotInvokeError::Runtime(ModuleRunError::Diagnostic(slot_diag))) =
                indirect
            else {
                panic!("expected linked-slot EOF diagnostic");
            };
            assert_eq!(diag.diagnostic.kind, DiagnosticKind::InputEof);
            assert_eq!(diag.diagnostic.span, slot_diag.diagnostic.span);
            assert!(diag.render().contains("ops.srp"));
            assert!(out.is_empty(), "the print was not committed");
        } else {
            assert_eq!(actual.unwrap(), Value::from("hello"));
            assert_eq!(indirect.unwrap(), Value::from("hello"));
            assert_eq!(out, b"1\n");
        }
    }
}

#[test]
fn invalid_host_values_zero_the_receipt_before_touching_input_or_writers() {
    let target = handle("read");
    let mut input = Cursor::new(b"untouched\n");
    let mut usage = stale();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let error = target
        .invoke_with_input_and_usage_and_options(
            HostArguments::positional(vec![Value::from("wrong kind")]),
            &mut input,
            (&mut out, &mut err),
            ExecutionOptions::default(),
            InputLimits::default(),
            &mut usage,
        )
        .unwrap_err();
    let ModuleRunError::Diagnostic(diag) = error else {
        panic!("expected linked preflight error")
    };
    assert_eq!(diag.diagnostic.kind, DiagnosticKind::TypeMismatch);
    assert!(diag.render().contains("ops.srp"));
    assert_eq!(usage, ExecutionUsage::default());
    assert_eq!(input.position(), 0);
    assert!(out.is_empty() && err.is_empty());
}

struct ClosedWriter;
impl Write for ClosedWriter {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::ErrorKind::BrokenPipe.into())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn runtime_and_writer_errors_retain_charges_after_catalog_drop() {
    let target = handle("fault");
    let mut usage = stale();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let error = target
        .invoke_with_usage_and_options(
            HostArguments::default(),
            &mut out,
            &mut err,
            ExecutionOptions::default(),
            &mut usage,
        )
        .unwrap_err();
    let ModuleRunError::Diagnostic(diag) = error else {
        panic!("expected linked runtime error")
    };
    assert_eq!(diag.diagnostic.kind, DiagnosticKind::DivisionByZero);
    assert!(diag.render().contains("ops.srp"));
    assert!(out.is_empty() && err.is_empty());
    assert_eq!((usage.calls, usage.prints), (1, 1));
    assert!(usage.steps > 0 && usage.capture_bytes > 0);

    let error = handle("calc")
        .invoke_with_usage_and_options(
            HostArguments::positional(vec![Value::Integer(5)]),
            &mut ClosedWriter,
            &mut err,
            ExecutionOptions::default(),
            &mut usage,
        )
        .unwrap_err();
    assert!(matches!(error, ModuleRunError::Output(e) if e.kind() == io::ErrorKind::BrokenPipe));
    assert_eq!((usage.calls, usage.prints), (1, 1));
    assert!(usage.steps > 0 && usage.capture_bytes > 0);
}
