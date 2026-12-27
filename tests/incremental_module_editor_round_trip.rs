//! Compare a realistic sequence of editor edits against fresh compilation.
use scarp::{
    modules::{
        self,
        cache::{
            purge_reported_edits, CacheLimits, CacheStatus, CachedCompileError,
            CachedCompileOptions, CachedProgram, CompilationCache, EditorAnalysisError,
            EditorCacheLimits, EditorCompilationCache, EditorCompileError, EditorCompileLimits,
            SyntaxCache, SyntaxCacheLimits, TokenCache, TokenCacheLimits,
        },
        invalidation::{InvalidationLimits, InvalidationSnapshot},
        symbols::{editor::EditorQueryError, IndexLimits},
        MemorySourceLoader, ModuleDiagnostic, ModuleLimits, ModuleProgram,
    },
    ExecutionOptions,
};
use std::sync::Arc;

const OLD_ENTRY: &str =
    r#"import "left.srp" as west; import "right.srp" as east; print(west.value,east.value);"#;
const REORDERED_ENTRY: &str = concat!(
    "// δ: a longer editor comment
",
    r#"import "right.srp" as morning; import "left.srp" as west;"#,
    "
",
    "print(west.value,morning.value);",
);
const LEFT: &str = r#"import "common.srp" as seed; pub bind value=seed.base + 1;"#;
const RIGHT: &str = r#"import "common.srp" as seed; pub bind value=seed.base + 2;"#;

fn diamond() -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    for (id, text) in [
        ("main.srp", OLD_ENTRY),
        ("left.srp", LEFT),
        ("right.srp", RIGHT),
        ("common.srp", "pub bind base=10;"),
    ] {
        loader.set_document(id, text, 1).unwrap();
    }
    loader
}

fn output(program: &ModuleProgram) -> Vec<u8> {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert!(err.is_empty());
    out
}

fn inspection(program: &ModuleProgram) -> Vec<u8> {
    let mut json = Vec::new();
    program.write_inspection_json(&mut json).unwrap();
    json
}

fn identities(program: &ModuleProgram) -> Vec<&str> {
    program
        .modules()
        .iter()
        .map(|module| module.identity.as_str())
        .collect()
}

fn assert_cold_parity(loader: &MemorySourceLoader, warm: &ModuleProgram, expected: &[u8]) {
    let fresh = modules::compile_with_loader("main.srp", loader, ModuleLimits::default()).unwrap();
    assert_eq!(identities(warm), identities(&fresh));
    assert_eq!(inspection(warm), inspection(&fresh));
    assert_eq!(output(warm), expected);
    assert_eq!(output(&fresh), expected);
}

fn assert_cold_diagnostic(loader: &MemorySourceLoader, warm: &ModuleDiagnostic) {
    let cold =
        modules::compile_with_loader("main.srp", loader, ModuleLimits::default()).unwrap_err();
    assert_eq!(warm.diagnostic.kind, cold.diagnostic.kind);
    assert_eq!(warm.diagnostic.span, cold.diagnostic.span);
    assert_eq!(warm.render(), cold.render());
}

struct Caches {
    semantic: CompilationCache,
    tokens: TokenCache,
    syntax: SyntaxCache,
}

impl Caches {
    fn new() -> Self {
        Self {
            semantic: CompilationCache::new(CacheLimits::default()),
            tokens: TokenCache::new(TokenCacheLimits::default()),
            syntax: SyntaxCache::new(SyntaxCacheLimits::default()),
        }
    }

    fn compile(
        &mut self,
        loader: &MemorySourceLoader,
        revisions: &[u64],
    ) -> Result<CachedProgram, CachedCompileError> {
        self.semantic.compile_with_frontend_caches(
            "main.srp",
            loader,
            CachedCompileOptions::new(revisions),
            &mut self.tokens,
            &mut self.syntax,
        )
    }
}

#[test]
fn reorder_rename_hide_delete_and_retarget_match_fresh_graphs() {
    let mut loader = diamond();
    let mut caches = Caches::new();
    let old = caches.compile(&loader, &[1, 1, 1, 1]).unwrap();
    assert_eq!(old.status, CacheStatus::Stored);
    assert_eq!(
        identities(&old.program),
        ["main.srp", "left.srp", "common.srp", "right.srp"]
    );
    assert_cold_parity(
        &loader,
        &old.program,
        b"11 12
",
    );
    let before = InvalidationSnapshot::new(&old.program, InvalidationLimits::default()).unwrap();

    loader.set_document("main.srp", REORDERED_ENTRY, 2).unwrap();
    let reversed = caches.compile(&loader, &[2, 1, 1, 1]).unwrap();
    assert_eq!(reversed.status, CacheStatus::Stored);
    assert_eq!(
        identities(&reversed.program),
        ["main.srp", "right.srp", "common.srp", "left.srp"],
    );
    let imports = reversed.program.imports_in(0).unwrap();
    assert_eq!(
        (imports[0].alias.as_str(), imports[0].target),
        ("morning", 1)
    );
    assert_eq!((imports[1].alias.as_str(), imports[1].target), ("west", 3));
    let import_at = reversed
        .program
        .sources()
        .locate_span(imports[0].alias_span)
        .unwrap();
    assert_eq!(import_at.start.line, 2);
    let current_text = reversed.program.sources().source(0).unwrap();
    assert_eq!(
        &current_text[import_at.span.start..import_at.span.end],
        "morning"
    );
    assert_cold_parity(
        &loader,
        &reversed.program,
        b"11 12
",
    );
    let after =
        InvalidationSnapshot::new(&reversed.program, InvalidationLimits::default()).unwrap();
    let rename = before.compare(&after);
    assert_eq!(rename.modified_old, [0]);
    assert_eq!(rename.modified_new, [0]);
    assert!(rename.removed_old.is_empty() && rename.added_new.is_empty());
    let hit = caches.compile(&loader, &[2, 1, 1, 1]).unwrap();
    assert_eq!(hit.status, CacheStatus::Hit);
    assert!(Arc::ptr_eq(&reversed.program, &hit.program));

    loader
        .set_document("common.srp", "bind base=10;", 2)
        .unwrap();
    let visibility_error = caches.compile(&loader, &[2, 1, 2, 1]).unwrap_err();
    let CachedCompileError::Module(visibility_error) = visibility_error else {
        panic!("the imported declaration should fail semantic validation");
    };
    assert_cold_diagnostic(&loader, &visibility_error);
    assert!(visibility_error
        .render()
        .to_ascii_lowercase()
        .contains("private"));
    // A compiler failure cannot mutate, replace, or publish a prior success.
    assert_eq!(
        output(&old.program),
        b"11 12
"
    );
    assert_eq!(
        output(&reversed.program),
        b"11 12
"
    );
    assert!(matches!(
        caches.compile(&loader, &[2, 1, 1, 1]),
        Err(CachedCompileError::RevisionMismatch {
            source: 2,
            loaded: 2,
            supplied: 1,
            ..
        })
    ));

    assert!(loader.remove_document("common.srp").unwrap());
    let missing = caches.compile(&loader, &[2, 1, 2, 1]).unwrap_err();
    let CachedCompileError::Module(missing) = missing else {
        panic!("the removed document must fail fresh graph loading");
    };
    assert_cold_diagnostic(&loader, &missing);
    assert!(missing.render().contains("common.srp"));

    loader
        .set_document(
            "main.srp",
            r#"import "right.srp" as final_leg; print(final_leg.value);"#,
            3,
        )
        .unwrap();
    loader
        .set_document(
            "right.srp",
            r#"import "replacement.srp" as seed; pub bind value=seed.base + 2;"#,
            2,
        )
        .unwrap();
    loader
        .set_document("replacement.srp", "pub bind base=91;", 1)
        .unwrap();
    let purged = purge_reported_edits(
        &after,
        &["main.srp", "right.srp", "common.srp", "replacement.srp"],
        &mut caches.semantic,
        &mut caches.tokens,
        &mut caches.syntax,
    )
    .unwrap();
    assert!(purged.impact.unknown_identity && purged.impact.must_rediscover);
    let final_graph = caches.compile(&loader, &[3, 2, 1]).unwrap();
    assert_eq!(final_graph.status, CacheStatus::Stored);
    assert_cold_parity(
        &loader,
        &final_graph.program,
        b"93
",
    );
    let final_snapshot =
        InvalidationSnapshot::new(&final_graph.program, InvalidationLimits::default()).unwrap();
    let movement = after.compare(&final_snapshot);
    assert_eq!(movement.removed_old, [2, 3]);
    assert_eq!(movement.added_new, [2]);
    assert_eq!(movement.modified_old, [0, 1]);
    assert_eq!(movement.modified_new, [0, 1]);
    assert_eq!(movement.affected_old, [0, 1, 2, 3]);
    assert_eq!(movement.affected_new, [0, 1, 2]);
}

fn editor_load(
    cache: &mut EditorCompilationCache,
    loader: &MemorySourceLoader,
    generation: u64,
) -> modules::cache::EditorAnalysis {
    cache.analyze_loaded(
        generation,
        modules::load("main.srp", loader, ModuleLimits::default()),
        EditorCompileLimits::default(),
        None,
    )
}

#[test]
fn editor_never_publishes_an_old_success_or_failure_after_an_edit() {
    let mut loader = diamond();
    let mut cache = EditorCompilationCache::new(EditorCacheLimits::default());
    let original = editor_load(&mut cache, &loader, 1).into_current(1).unwrap();
    let stale_success = editor_load(&mut cache, &loader, 1);
    loader
        .set_document("common.srp", "bind base=10;", 2)
        .unwrap();
    assert!(matches!(
        stale_success.into_current(2),
        Err(EditorAnalysisError::Stale {
            analyzed: 1,
            current: 2
        })
    ));
    assert!(matches!(
        original.snapshot.ensure_current(&[1, 1, 2, 1]),
        Err(EditorQueryError::StaleVersion {
            source: 2,
            indexed: 1,
            current: 2
        })
    ));

    let stale_failure = editor_load(&mut cache, &loader, 2);
    let current_failure = editor_load(&mut cache, &loader, 2)
        .into_current(2)
        .unwrap_err();
    let EditorAnalysisError::Compile(EditorCompileError::Module(error)) = current_failure else {
        panic!("expected current module visibility error");
    };
    assert_cold_diagnostic(&loader, &error);

    // Exactly restore the source bytes with an advanced document revision.
    loader
        .set_document("common.srp", "pub bind base=10;", 3)
        .unwrap();
    assert!(matches!(
        stale_failure.into_current(3),
        Err(EditorAnalysisError::Stale {
            analyzed: 2,
            current: 3
        })
    ));
    let restored = editor_load(&mut cache, &loader, 3).into_current(3).unwrap();
    assert_eq!(restored.status, CacheStatus::Hit);
    assert!(Arc::ptr_eq(&original.program, &restored.program));
    restored.snapshot.ensure_current(&[1, 1, 3, 1]).unwrap();
    original.snapshot.ensure_current(&[1, 1, 1, 1]).unwrap();
    assert_cold_parity(
        &loader,
        &restored.program,
        b"11 12
",
    );

    let fresh = modules::compile_indexed_with_loader(
        "main.srp",
        &loader,
        ModuleLimits::default(),
        IndexLimits::default(),
    )
    .unwrap();
    let (mut before, mut after) = (Vec::new(), Vec::new());
    fresh.index().write_references_json(&mut before).unwrap();
    restored
        .snapshot
        .symbols()
        .write_references_json(&mut after)
        .unwrap();
    assert_eq!(before, after);
}
