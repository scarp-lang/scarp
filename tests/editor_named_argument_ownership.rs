//! Cross-check editor navigation across reordered imported call targets.
use scarp::modules::{
    self,
    cache::{CacheStatus, EditorCacheLimits, EditorCompilationCache, EditorCompileLimits},
    symbols::{
        editor::{EditorQueryError, Utf16Position},
        IndexLimits, ReferenceKind, SymbolKind,
    },
    MemorySourceLoader, ModuleLimits,
};

fn workspace() -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    loader
        .set_document(
            "left.srp",
            "pub pure funcra adjust(value: integer)->integer{return value+1;}",
            11,
        )
        .unwrap();
    loader
        .set_document(
            "right.srp",
            "pub pure funcra adjust(value: integer)->integer{return value+2;}",
            29,
        )
        .unwrap();
    loader
}

#[test]
fn named_labels_follow_resolved_parameter_owners_after_import_reordering() {
    let mut workspace = workspace();
    let mut cache = EditorCompilationCache::new(EditorCacheLimits::default());
    let initial = concat!(
        "import \"left.srp\" as x; import \"right.srp\" as y;\r\n",
        "print(\"\u{1f680}\", x.adjust(value: 1), y.adjust(value: 2));\r\n",
    );
    let reordered = concat!(
        "import \"right.srp\" as y; import \"left.srp\" as x;\r\n",
        "print(\"\u{1f680}\", x.adjust(value: 1), y.adjust(value: 2));\r\n",
    );
    let mut prior = None;
    for (text, versions, owner_ids) in [
        (initial, [1, 11, 29], [1, 2]),
        (reordered, [2, 29, 11], [2, 1]),
    ] {
        workspace
            .set_document("main.srp", text, versions[0])
            .unwrap();
        let loaded = modules::load("main.srp", &workspace, ModuleLimits::default()).unwrap();
        let result = cache
            .resolve_with_loaded_revisions(loaded, EditorCompileLimits::default(), None)
            .unwrap();
        assert_eq!(result.status, CacheStatus::Stored);
        let snapshot = &result.snapshot;
        if let Some(old) = prior.as_ref() {
            let old: &scarp::modules::cache::CachedEditorProgram = old;
            assert!(matches!(
                old.snapshot.ensure_current(&versions),
                Err(EditorQueryError::StaleVersion {
                    source: 0,
                    indexed: 1,
                    current: 2
                }),
            ));
            old.snapshot.ensure_current(&[1, 11, 29]).unwrap();
        }
        let mut selected = Vec::new();
        for ((start, _), owner_id) in text.match_indices("value:").zip(owner_ids) {
            let cursor = snapshot.byte_to_utf16(&versions, 0, start).unwrap();
            assert_eq!(cursor.line, 1);
            // The supplementary scalar precedes both calls. Its UTF-16 width
            // must not be confused with either its byte or scalar width.
            let line_start = text.find("\r\n").unwrap() + 2;
            assert_eq!(cursor.character as usize, start - line_start - 2);
            let parameter = snapshot
                .goto_definition(&versions, 0, cursor)
                .unwrap()
                .unwrap();
            assert_eq!(parameter.kind, SymbolKind::Parameter);
            assert_eq!(parameter.name.as_ref(), "value");
            assert_eq!(parameter.location.unwrap().source, owner_id);
            let function = snapshot.symbols().symbol(parameter.owner.unwrap()).unwrap();
            assert_eq!(function.kind, SymbolKind::Function);
            assert_eq!(function.name.as_ref(), "adjust");
            assert_eq!(function.location.unwrap().source, owner_id);
            let labels: Vec<_> = snapshot
                .find_references(&versions, parameter.id)
                .unwrap()
                .filter(|reference| reference.kind == ReferenceKind::ArgumentLabel)
                .collect();
            assert_eq!(labels.len(), 1);
            assert_eq!(labels[0].location.source, 0);
            assert_eq!(
                snapshot
                    .utf16_range(&versions, labels[0].location)
                    .unwrap()
                    .start,
                cursor
            );
            selected.push(parameter.id);
        }
        assert_eq!(selected.len(), 2);
        assert_ne!(selected[0], selected[1]);
        assert_eq!(
            snapshot.goto_definition(&versions, 0, Utf16Position::new(1, 8)),
            Err(EditorQueryError::InvalidCoordinate),
        );

        let fresh = modules::compile_indexed_with_loader(
            "main.srp",
            &workspace,
            ModuleLimits::default(),
            IndexLimits::default(),
        )
        .unwrap();
        let mut warm_json = Vec::new();
        let mut cold_json = Vec::new();
        snapshot
            .symbols()
            .write_references_json(&mut warm_json)
            .unwrap();
        fresh.index().write_references_json(&mut cold_json).unwrap();
        assert_eq!(warm_json, cold_json);
        prior = Some(result);
    }
}
