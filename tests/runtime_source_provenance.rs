use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind},
    modules::{self, FileSourceLoader, ModuleLimits, SourceLoadKind, SourceLoader},
    resolver::CallableCatalog,
    value::Value,
    ExecutionOptions, RunError,
};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

fn diagnostic(error: RunError) -> Diagnostic {
    match error {
        RunError::Diagnostic(error) => error,
        RunError::Output(error) => panic!("unexpected output failure: {error}"),
    }
}

fn host_failure(source: &str, function: usize, argument: i64) -> Diagnostic {
    let catalog = CallableCatalog::from_program(scarp::compile(source).unwrap());
    let handle = catalog.bind_exact(function).unwrap();
    diagnostic(
        handle
            .invoke_with_io_and_options(
                vec![Value::Integer(argument)],
                &mut Vec::new(),
                &mut Vec::new(),
                ExecutionOptions::default(),
            )
            .unwrap_err(),
    )
}

#[test]
fn host_declaration_is_not_mislabeled_as_a_source_call() {
    let source = "pure funcra divide(n: integer) -> integer { return 1 / n; }\n\
                  pure funcra entry(n: integer) -> integer { return divide(n); }";
    let failure = host_failure(source, 1, 0);
    assert_eq!(failure.kind, DiagnosticKind::DivisionByZero);
    assert_eq!(failure.related.len(), 2);
    assert_eq!(failure.related[0].message, "called funcra divide here");
    assert_eq!(
        failure.related[0].span.start,
        source.rfind("divide(n)").unwrap()
    );
    let host = &failure.related[1];
    assert_eq!(
        host.message,
        "funcra entry entered from the host; declaration shown"
    );
    let declaration_line = source.find('\n').unwrap() + 1;
    assert!((declaration_line..source.find("return divide").unwrap()).contains(&host.span.start));
}

#[test]
fn short_host_self_transfer_retains_its_declaration_without_inventing_a_call() {
    let source = "pure funcra recur(n: integer) -> integer {\n\
                  if n == 0 { return 1 / n; }\n return recur(n - 1);\n}";
    let failure = host_failure(source, 0, 2);
    assert_eq!(failure.kind, DiagnosticKind::DivisionByZero);
    assert_eq!(failure.related.len(), 3);
    let call_start = source.rfind("recur(n - 1)").unwrap();
    assert!(failure.related[..2].iter().all(|related| {
        related.span.start == call_start && related.message == "called funcra recur here"
    }));
    assert_eq!(
        failure.related[2].message,
        "funcra recur entered from the host; declaration shown"
    );
    assert!(failure.related[2].span.start < call_start);
    assert_eq!(host_failure(source, 0, 40).related.len(), 16);
}

#[test]
fn scarp_entry_keeps_ordinary_call_site_and_output_atomicity() {
    let source = "pure funcra divide(n: integer) -> integer { return 1 / n; }\n\
                  print(\"pending\"); print(divide(0));";
    let mut output = Vec::new();
    let failure = diagnostic(scarp::run(source, &mut output).unwrap_err());
    assert_eq!(failure.kind, DiagnosticKind::DivisionByZero);
    assert!(output.is_empty());
    assert_eq!(failure.related.len(), 1);
    assert_eq!(failure.related[0].message, "called funcra divide here");
    assert_eq!(
        failure.related[0].span.start,
        source.rfind("divide(0)").unwrap()
    );
}

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "scarp-runtime-source-provenance-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn invalid_module_reports_raw_byte_offset_but_points_to_real_import() {
    let fixture = Fixture::new();
    let main = "import \"bad.srp\" as bad;\n";
    fs::write(fixture.0.join("main.srp"), main).unwrap();
    let prefix = "// café\r\n".as_bytes();
    let mut bad = prefix.to_vec();
    bad.extend_from_slice(&[0xff, b'\n']);
    fs::write(fixture.0.join("bad.srp"), bad).unwrap();
    let loader = FileSourceLoader::new(&fixture.0)
        .unwrap()
        .with_relative_diagnostics();
    let err =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap_err();
    let offset = format!(
        "invalid sequence at byte offset {} (length 1)",
        prefix.len()
    );
    assert!(err.diagnostic.message.contains(&offset));
    let pos = err.sources.locate_span(err.diagnostic.span).unwrap();
    assert_eq!(err.sources.files()[pos.source].name, "main.srp");
    assert_eq!(pos.start.line, 1);
    assert!(!err
        .sources
        .files()
        .iter()
        .any(|source| source.name == "bad.srp"));
}

#[test]
fn incomplete_module_encoding_is_not_a_complete_invalid_sequence() {
    let fixture = Fixture::new();
    fs::write(fixture.0.join("short.srp"), [b' ', 0xf0, 0x9f]).unwrap();
    let loader = FileSourceLoader::new(&fixture.0).unwrap();
    let id = loader.resolve(None, "short.srp").unwrap();
    let error = loader.load(&id, 16).unwrap_err();
    assert_eq!(error.kind, SourceLoadKind::InvalidUtf8);
    assert!(error
        .message
        .contains("incomplete sequence at byte offset 1"));
    assert!(!error.message.contains("(length"));
}
