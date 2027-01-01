use scarp::{
    ast::{Program, Statement},
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits},
};

fn parameters(count: usize) -> String {
    (0..count)
        .map(|i| format!("p{i}: integer"))
        .collect::<Vec<_>>()
        .join(",")
}

#[test]
fn maximum_parameter_list_and_trailing_comma_remain_valid() {
    let source = format!(
        "pure funcra wide({},) -> integer {{ return p1023; }}",
        parameters(1024)
    );
    let tree = scarp::parse(&source).unwrap();
    let Statement::Function(function) = &tree.statements[0] else {
        panic!("expected a function");
    };
    assert_eq!(function.parameters.len(), 1024);
    assert_eq!(function.parameters.last().unwrap().name, "p1023");
    scarp::resolver::resolve(tree).unwrap();
}

#[test]
fn parser_rejects_the_first_excess_parameter_before_reading_its_default() {
    for suffix in [
        "overflow: integer) -> unit {}",
        "overflow: integer = ) -> unit {}",
        "overflow: integer = 1 + unknown;",
    ] {
        let source = format!("// हिन्दी\nfuncra wide({}, {suffix}", parameters(1024));
        let error = match scarp::parse(&source) {
            Ok(_) => panic!("parser accepted excess parameter"),
            Err(error) => error,
        };
        assert_eq!(error.kind, DiagnosticKind::FunctionDefinition);
        assert_eq!(&source[error.span.start..error.span.end], "overflow");
        assert!(error.message.contains("1024 parameters"));
    }
}

#[test]
fn exported_function_uses_the_same_limit_and_source_location() {
    let lib = format!(
        "pub funcra wide({}, excess: integer) -> unit {{}}",
        parameters(1024)
    );
    let low = lib.find("excess").unwrap();
    let mut files = MemorySourceLoader::new();
    files.insert("wide.srp", lib).unwrap();
    files
        .insert("main.srp", "import \"wide.srp\" as lib;")
        .unwrap();
    let error =
        modules::compile_with_loader("main.srp", &files, ModuleLimits::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, DiagnosticKind::FunctionDefinition);
    let location = error.sources.locate_span(error.diagnostic.span).unwrap();
    assert_eq!(error.sources.files()[location.source].name, "wide.srp");
    assert_eq!(location.span.start, low);
    assert_eq!(location.span.end, low + "excess".len());
}

#[test]
fn externally_constructed_asts_still_enforce_the_resolver_cap() {
    let Program { mut statements } = scarp::parse("funcra actual(p: integer) -> unit {}").unwrap();
    let Statement::Function(function) = &mut statements[0] else {
        panic!("expected a function");
    };
    function.parameters = vec![function.parameters[0].clone(); 1025];
    let error = scarp::resolver::resolve(Program { statements }).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::FunctionDefinition);
    assert!(error.message.contains("1024 parameters"));
}

#[test]
fn missing_name_after_a_comma_keeps_its_syntax_error() {
    let source = format!("funcra wide({}, : integer) -> unit {{}}", parameters(1024));
    let error = scarp::parse(&source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::UnexpectedToken);
    assert_eq!(&source[error.span.start..error.span.end], ":");
}
