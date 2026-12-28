use scarp::{
    diagnostics::{DiagnosticKind, Span},
    modules::{self, MemorySourceLoader, ModuleDiagnostic, ModuleLimits},
};

fn cycle(files: &[(&str, &str)]) -> ModuleDiagnostic {
    let mut loader = MemorySourceLoader::new();
    for &(path, source) in files {
        loader.insert(path, source).unwrap();
    }
    let error = modules::load("main.srp", &loader, ModuleLimits::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, DiagnosticKind::ModuleCycle);
    error
}

fn site(error: &ModuleDiagnostic, span: Span) -> (&str, &str) {
    let located = error.sources.locate_span(span).unwrap();
    let file = &error.sources.files()[located.source].name;
    let source = error.sources.source(located.source).unwrap();
    (file, &source[located.span.start..located.span.end])
}

#[test]
fn cycle_explains_all_real_edges_but_not_the_acyclic_prefix() {
    let files = [
        ("main.srp", "import \"prefix.srp\" as prefix;"),
        ("prefix.srp", "import \"net/a.srp\" as first;"),
        (
            "net/a.srp",
            "// 🙂\r\nimport \"café.srp\" as store;\r\nimport \"other.srp\" as later;",
        ),
        ("net/café.srp", "import \"./a.srp\" as closure;"),
        ("net/other.srp", "import \"a.srp\" as other_closure;"),
    ];
    let error = cycle(&files);
    assert_eq!(
        site(&error, error.diagnostic.span),
        ("net/café.srp", "\"./a.srp\"")
    );
    assert!(error
        .diagnostic
        .message
        .contains("via \"./a.srp\" as \"closure\" (2 import edges)"));
    let notes = &error.diagnostic.related;
    assert_eq!(notes.len(), 1);
    assert_eq!(site(&error, notes[0].span), ("net/a.srp", "\"café.srp\""));
    assert_eq!(
        notes[0].message,
        "import \"café.srp\" as \"store\" continues the cycle"
    );
    let location = error.sources.locate_span(notes[0].span).unwrap();
    assert_eq!((location.start.line, location.start.column), (2, 8));
    let mut reversed = files;
    reversed.reverse();
    assert_eq!(error.render(), cycle(&reversed).render());
}

#[test]
fn a_normalized_self_import_has_its_own_fix_and_no_related_edges() {
    let error = cycle(&[("main.srp", "import \"./main.srp\" as repeated;")]);
    assert_eq!(
        site(&error, error.diagnostic.span),
        ("main.srp", "\"./main.srp\"")
    );
    assert!(error
        .diagnostic
        .message
        .contains("as \"repeated\" (1 import edge)"));
    assert!(error.diagnostic.related.is_empty());
    assert!(error
        .render()
        .contains("declarations in the same module need no import"));
}

#[test]
fn every_nonclosing_edge_is_rendered_in_cycle_order() {
    let error = cycle(&[
        ("main.srp", "import \"a.srp\" as alpha;"),
        ("a.srp", "import \"b.srp\" as beta;"),
        ("b.srp", "import \"main.srp\" as entry;"),
    ]);
    assert_eq!(
        site(&error, error.diagnostic.span),
        ("b.srp", "\"main.srp\"")
    );
    assert!(error.diagnostic.message.contains("(3 import edges)"));
    let notes = &error.diagnostic.related;
    assert_eq!(notes.len(), 2);
    assert_eq!(site(&error, notes[0].span), ("main.srp", "\"a.srp\""));
    assert_eq!(site(&error, notes[1].span), ("a.srp", "\"b.srp\""));
    assert!(notes[0].message.contains("as \"alpha\""));
    assert!(notes[1].message.contains("as \"beta\""));
}
