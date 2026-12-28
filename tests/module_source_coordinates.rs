use scarp::{
    diagnostics::{DiagnosticKind, Span},
    modules::{self, MemorySourceLoader, ModuleLimits, SourceMap},
};

fn memory(files: &[(&str, &str)]) -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    for &(path, source) in files {
        loader.insert(path, source).unwrap();
    }
    loader
}

fn global_then_local(map: &SourceMap, id: usize, local: Span) {
    let global = map.global_span(id, local).expect("valid file-local span");
    let location = map.locate_span(global).expect("valid global span");
    assert_eq!(location.source, id);
    assert_eq!(location.span, local);
}

#[test]
fn every_utf8_boundary_round_trips_in_its_own_file() {
    let loader = memory(&[
        (
            "main.srp",
            "import \"hé.srp\" as helper;\r\nimport \"empty.srp\" as empty;",
        ),
        ("hé.srp", "// é 🙂 दे\r\n// 水\n"),
        ("empty.srp", ""),
    ]);
    let graph = modules::load("main.srp", &loader, ModuleLimits::default()).unwrap();
    let map = graph.sources();
    assert_eq!(map.files().len(), 3);
    for id in 0..map.files().len() {
        let text = map.source(id).unwrap();
        for start in 0..=text.len() {
            for end in start..=text.len() {
                let local = Span::new(start, end);
                if text.is_char_boundary(start) && text.is_char_boundary(end) {
                    global_then_local(map, id, local);
                } else {
                    assert!(map.global_span(id, local).is_none(), "{id}: {local:?}");
                }
            }
        }
        assert!(map.global_span(id, Span::new(2, 1)).is_none());
        assert!(map.global_span(id, Span::new(0, text.len() + 1)).is_none());
        assert!(map
            .global_span(id, Span::new(usize::MAX, usize::MAX))
            .is_none());
    }
    assert!(map.global_span(usize::MAX, Span::new(0, 0)).is_none());
    let end = map
        .global_span(
            1,
            Span::new(map.source(1).unwrap().len(), map.source(1).unwrap().len()),
        )
        .unwrap();
    let empty = map.global_span(2, Span::new(0, 0)).unwrap();
    assert_ne!(end, empty);
    assert!(map.locate_span(Span::new(end.start, empty.end)).is_none());
}

#[test]
fn imported_failure_and_ancestry_rebuild_from_file_local_ranges() {
    let files = [
        ("main.srp", "import \"outer.srp\" as outer;"),
        ("outer.srp", "// é\r\nimport \"inner.srp\" as inner;"),
        ("inner.srp", "// 🙂\r\n@"),
    ];
    let first = modules::load("main.srp", &memory(&files), ModuleLimits::default()).unwrap_err();
    let mut reversed = files;
    reversed.reverse();
    let second =
        modules::load("main.srp", &memory(&reversed), ModuleLimits::default()).unwrap_err();
    assert_eq!(first.render(), second.render());
    assert_eq!(first.diagnostic.kind, DiagnosticKind::InvalidCharacter);
    let primary = first.sources.locate_span(first.diagnostic.span).unwrap();
    assert_eq!(first.sources.files()[primary.source].name, "inner.srp");
    assert_eq!((primary.start.line, primary.start.column), (2, 1));
    assert_eq!(
        first.sources.global_span(primary.source, primary.span),
        Some(first.diagnostic.span)
    );
    assert_eq!(first.diagnostic.related.len(), 2);
    for (related, file) in first
        .diagnostic
        .related
        .iter()
        .zip(["outer.srp", "main.srp"])
    {
        let local = first.sources.locate_span(related.span).unwrap();
        assert_eq!(first.sources.files()[local.source].name, file);
        assert_eq!(
            first.sources.global_span(local.source, local.span),
            Some(related.span)
        );
    }
}
