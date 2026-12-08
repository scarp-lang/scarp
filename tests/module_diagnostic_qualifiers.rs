use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleLimits, SourceLoadError, SourceLoader},
    ExecutionOptions,
};

struct Qualified<'a> {
    inner: MemorySourceLoader,
    overrides: &'a [(&'a str, &'a str)],
}

impl SourceLoader for Qualified<'_> {
    fn resolve(&self, importer: Option<&str>, specifier: &str) -> Result<String, SourceLoadError> {
        self.inner.resolve(importer, specifier)
    }

    fn load(&self, identity: &str, max_bytes: usize) -> Result<String, SourceLoadError> {
        self.inner.load(identity, max_bytes)
    }

    fn diagnostic_qualifier(&self, identity: &str) -> Option<String> {
        self.overrides
            .iter()
            .find(|(target, _)| *target == identity)
            .map(|(_, qualifier)| (*qualifier).to_owned())
    }
}

fn graph<'a>(entry: &str, right: &str, overrides: &'a [(&'a str, &'a str)]) -> Qualified<'a> {
    let mut inner = MemorySourceLoader::new();
    for (name, source) in [
        ("main.srp", entry),
        (
            "left.srp",
            "pub pure funcra read() -> integer { return 7; }",
        ),
        ("right.srp", right),
    ] {
        inner.insert(name, source).unwrap();
    }
    Qualified { inner, overrides }
}

const ENTRY: &str = "import \"left.srp\" as l;\nimport \"right.srp\" as r;";

#[test]
fn conflicting_explicit_qualifiers_point_at_both_import_paths() {
    for right in [
        "pub pure funcra read() -> integer { return 8; }",
        "pub pure funcra other() -> integer { return 8; }",
    ] {
        let loader = graph(
            ENTRY,
            right,
            &[
                ("left.srp", "/private/loader-label"),
                ("right.srp", "/private/loader-label"),
            ],
        );
        let error =
            modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap_err();
        assert_eq!(error.diagnostic.kind, DiagnosticKind::ModuleLoad);
        assert!(error.diagnostic.message.contains("qualified-name prefix"));
        assert!(!error.render().contains("/private/loader-label"));
        assert_eq!(error.diagnostic.related.len(), 1);
        for (span, expected) in [
            (error.diagnostic.span, "\"right.srp\""),
            (error.diagnostic.related[0].span, "\"left.srp\""),
        ] {
            let location = error.sources.locate_span(span).unwrap();
            assert_eq!(location.source, 0);
            assert_eq!(&ENTRY[location.span.start..location.span.end], expected);
        }
    }
}

#[test]
fn an_explicit_prefix_cannot_collide_with_another_sources_fallback_identity() {
    let loader = graph(
        ENTRY,
        "pub pure funcra other() -> integer { return 8; }",
        &[("left.srp", "right.srp")],
    );
    let error =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, DiagnosticKind::ModuleLoad);
    assert!(error.diagnostic.help.unwrap().contains("distinct"));
}

#[test]
fn qualified_functions_with_same_local_name_and_aliased_reimports_still_execute() {
    let loader = graph(
        &format!(
            "{ENTRY}\nimport \"./left.srp\" as again;\nprint(l.read(), r.read(), again.read());"
        ),
        "pub pure funcra read() -> integer { return 8; }",
        &[("left.srp", "display/left"), ("right.srp", "display/right")],
    );
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    program
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, b"7 8 7\n");
    assert!(err.is_empty());
}
