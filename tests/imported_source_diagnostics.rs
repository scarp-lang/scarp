use scarp::{
    diagnostics::{DiagnosticKind, Span},
    modules::{self, MemorySourceLoader, ModuleDiagnostic, ModuleLimits},
};

fn module_error(leaf: &str, direct: bool) -> ModuleDiagnostic {
    let mut loader = MemorySourceLoader::new();
    let entry = if direct {
        "import \"leaf.srp\" as leaf;"
    } else {
        "// not the immediate importer\nimport \"middle.srp\" as middle;"
    };
    loader.insert("main.srp", entry).unwrap();
    loader
        .insert("middle.srp", "// café\r\nimport \"leaf.srp\" as leaf;")
        .unwrap();
    if !leaf.is_empty() {
        loader.insert("leaf.srp", leaf).unwrap();
    }
    modules::load("main.srp", &loader, ModuleLimits::default()).unwrap_err()
}

fn location(error: &ModuleDiagnostic, span: Span) -> (&str, &str, usize) {
    let mapped = error.sources.locate_span(span).unwrap();
    let file = &error.sources.files()[mapped.source];
    let text = error.sources.source(mapped.source).unwrap();
    (
        &file.name,
        &text[mapped.span.start..mapped.span.end],
        mapped.start.line,
    )
}

#[test]
fn lex_and_parse_failures_retain_the_immediate_importer() {
    for leaf in ["@", "bind thing = ;"] {
        for direct in [true, false] {
            let error = module_error(leaf, direct);
            assert_eq!(location(&error, error.diagnostic.span).0, "leaf.srp");
            assert_eq!(error.diagnostic.related.len(), 1);
            let edge = &error.diagnostic.related[0];
            assert_eq!(edge.message, "this import loads the failing module");
            assert_eq!(
                location(&error, edge.span),
                if direct {
                    ("main.srp", "\"leaf.srp\"", 1)
                } else {
                    ("middle.srp", "\"leaf.srp\"", 2)
                },
            );
        }
    }
}

#[test]
fn local_duplicate_import_keeps_its_original_note_before_the_importer() {
    let error = module_error(
        "import \"first.srp\" as repeated;\nimport \"second.srp\" as repeated;",
        false,
    );
    let notes: Vec<_> = error
        .diagnostic
        .related
        .iter()
        .map(|note| location(&error, note.span))
        .collect();
    assert_eq!(
        notes,
        [
            ("leaf.srp", "repeated", 1),
            ("middle.srp", "\"leaf.srp\"", 2),
        ]
    );
}

#[test]
fn root_source_and_importer_primary_load_diagnostics_do_not_gain_a_note() {
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", "@").unwrap();
    let root = modules::load("main.srp", &loader, ModuleLimits::default()).unwrap_err();
    assert_eq!(location(&root, root.diagnostic.span).0, "main.srp");
    assert!(root.diagnostic.related.is_empty());

    let missing = module_error("", false);
    assert_eq!(missing.diagnostic.kind, DiagnosticKind::ModuleLoad);
    assert_eq!(
        location(&missing, missing.diagnostic.span),
        ("middle.srp", "\"leaf.srp\"", 2)
    );
    assert!(missing.diagnostic.related.is_empty());
}
