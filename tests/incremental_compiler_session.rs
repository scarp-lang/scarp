use scarp::{
    modules::{
        self,
        cache::{
            incremental::{
                IncrementalCacheLimits, IncrementalCompileError, IncrementalCompileOptions,
                IncrementalCompiler, IncrementalProgram, IncrementalTransition,
                TransitionUnavailable,
            },
            CacheLimits, CacheStatus, CachedCompileError, CachedCompileOptions, CompilationCache,
            ConstantCache, ConstantCacheLimits, SyntaxCache, SyntaxCacheLimits, TokenCache,
            TokenCacheLimits,
        },
        invalidation::{InvalidationError, InvalidationLimits, InvalidationSnapshot},
        LoadedSource, MemorySourceLoader, ModuleLimits, ModuleProgram, SourceLoadError,
        SourceLoader,
    },
    ExecutionOptions,
};
use std::{cell::Cell, sync::Arc};

const MAIN: &str = r#"import "a.srp" as a; import "b.srp" as b; print(a.value, b.value);"#;
const A: &str = r#"import "shared.srp" as s; pub bind value=s.value+1;"#;
const B: &str = r#"import "shared.srp" as s; pub bind value=s.value+2;"#;

fn documents(files: &[(&str, &str, u64)]) -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    for &(name, text, revision) in files {
        loader.set_document(name, text, revision).unwrap();
    }
    loader
}

fn diamond() -> MemorySourceLoader {
    documents(&[
        ("main.srp", MAIN, 1),
        ("a.srp", A, 2),
        ("shared.srp", "pub bind value=10;", 3),
        ("b.srp", B, 4),
    ])
}

fn compile(session: &mut IncrementalCompiler, loader: &dyn SourceLoader) -> IncrementalProgram {
    session
        .compile("main.srp", loader, IncrementalCompileOptions::default())
        .unwrap()
}

fn run(program: &ModuleProgram) -> Vec<u8> {
    let mut out = Vec::new();
    let mut err = Vec::new();
    program
        .execute(&mut out, &mut err, ExecutionOptions::default())
        .unwrap();
    assert!(err.is_empty());
    out
}

fn names(program: &ModuleProgram, ids: &[usize]) -> Vec<String> {
    ids.iter()
        .map(|&id| program.modules()[id].identity.clone())
        .collect()
}

fn compared(result: &IncrementalProgram) -> (&modules::invalidation::RevisionTransition, &[usize]) {
    match &result.transition {
        IncrementalTransition::Compared {
            impact,
            rebuild_order,
        } => (impact, rebuild_order),
        other => panic!("expected comparison, got {other:?}"),
    }
}

fn assert_cold(result: &IncrementalProgram, loader: &dyn SourceLoader) {
    let cold = modules::compile_with_loader("main.srp", loader, ModuleLimits::default()).unwrap();
    assert_eq!(run(&result.program), run(&cold));
    assert_eq!(
        result.program.constant_dependencies(),
        cold.constant_dependencies()
    );
    let mut warm_json = Vec::new();
    let mut cold_json = Vec::new();
    result
        .program
        .write_inspection_json(&mut warm_json)
        .unwrap();
    cold.write_inspection_json(&mut cold_json).unwrap();
    assert_eq!(warm_json, cold_json);
}

fn assert_cold_error(
    session: &mut IncrementalCompiler,
    loader: &dyn SourceLoader,
    options: IncrementalCompileOptions,
) {
    let err = session.compile("main.srp", loader, options).unwrap_err();
    let IncrementalCompileError::Compile(CachedCompileError::Module(warm)) = err else {
        panic!("expected ordinary compiler diagnostic, got {err}");
    };
    let cold = modules::load("main.srp", loader, options.module_limits)
        .and_then(|graph| {
            modules::resolve_with_compiler_limits(
                graph,
                options.constant_limits,
                options.type_limits,
            )
        })
        .unwrap_err();
    assert_eq!(warm.diagnostic, cold.diagnostic);
    assert_eq!(warm.render(), cold.render());
}

#[test]
fn session_reuses_exact_graph_after_fresh_discovery() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    assert_eq!(first.status, CacheStatus::Stored);
    assert_eq!(first.transition, IncrementalTransition::FirstSuccess);
    assert_eq!(first.revisions, vec![Some(1), Some(2), Some(3), Some(4)]);
    let second = compile(&mut session, &loader);
    assert_eq!(second.status, CacheStatus::Hit);
    assert!(Arc::ptr_eq(&first.program, &second.program));
    let (impact, order) = compared(&second);
    assert!(impact.affected_new.is_empty());
    assert!(order.is_empty());
    assert_eq!(session.stats().successful_requests, 2);
    assert!(session.stats().syntax.hits >= 4);
    assert_cold(&second, &loader);
}

#[test]
fn session_reload_count_includes_semantic_hits() {
    struct Counting<'a> {
        inner: &'a MemorySourceLoader,
        loads: Cell<usize>,
        resolves: Cell<usize>,
    }
    impl SourceLoader for Counting<'_> {
        fn resolve(&self, importer: Option<&str>, name: &str) -> Result<String, SourceLoadError> {
            self.resolves.set(self.resolves.get() + 1);
            self.inner.resolve(importer, name)
        }
        fn load(&self, name: &str, max: usize) -> Result<String, SourceLoadError> {
            self.inner.load(name, max)
        }
        fn load_with_revision(
            &self,
            name: &str,
            max: usize,
        ) -> Result<LoadedSource, SourceLoadError> {
            self.loads.set(self.loads.get() + 1);
            self.inner.load_with_revision(name, max)
        }
    }
    let inner = diamond();
    let loader = Counting {
        inner: &inner,
        loads: Cell::new(0),
        resolves: Cell::new(0),
    };
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    let load_count = loader.loads.get();
    let resolve_count = loader.resolves.get();
    let second = compile(&mut session, &loader);
    assert_eq!(second.status, CacheStatus::Hit);
    assert_eq!(loader.loads.get(), 2 * load_count);
    assert_eq!(loader.resolves.get(), 2 * resolve_count);
    assert!(load_count >= 4);
    assert!(resolve_count >= 5);
}

#[test]
fn session_shared_leaf_edit_rebuild_order_and_cold_equivalence() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    loader
        .set_document("shared.srp", "pub bind value=20;", 5)
        .unwrap();
    let second = compile(&mut session, &loader);
    assert_eq!(second.status, CacheStatus::Stored);
    assert_eq!(run(&first.program), b"11 12\n");
    assert_eq!(run(&second.program), b"21 22\n");
    let (impact, order) = compared(&second);
    assert_eq!(
        names(&second.program, &impact.source.modified_new),
        ["shared.srp"]
    );
    assert_eq!(
        names(&second.program, &impact.revision_modified_new),
        ["shared.srp"]
    );
    assert_eq!(
        names(&second.program, order),
        ["shared.srp", "a.srp", "b.srp", "main.srp"]
    );
    assert_cold(&second, &loader);
}

#[test]
fn session_reuses_unaffected_constant_receipts_on_semantic_miss() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    let before = session.stats();
    loader
        .set_document("a.srp", A.replace("+1", "+3"), 9)
        .unwrap();
    let next = compile(&mut session, &loader);
    let after = session.stats();
    assert_eq!(run(&next.program), b"13 12\n");
    assert!(after.constants.hits > before.constants.hits);
    assert!(after.syntax.hits > before.syntax.hits);
    assert!(after.constant_validation.unwrap().hits > before.constant_validation.unwrap().hits);
    assert_cold(&next, &loader);
}

#[test]
fn revision_only_edit_is_reported_without_source_change() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    loader.set_document("a.srp", A, u64::MAX).unwrap();
    let next = compile(&mut session, &loader);
    let (impact, order) = compared(&next);
    assert!(impact.source.modified_new.is_empty());
    assert_eq!(
        names(&next.program, &impact.revision_modified_new),
        ["a.srp"]
    );
    assert_eq!(names(&next.program, order), ["a.srp", "main.srp"]);
    assert_eq!(next.revisions[1], Some(u64::MAX));
    assert_eq!(next.status, CacheStatus::Stored);
    assert_cold(&next, &loader);
}

#[test]
fn same_revision_changed_bytes_do_not_hit_cache() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    loader
        .set_document("shared.srp", "pub bind value=30;", 3)
        .unwrap();
    let next = compile(&mut session, &loader);
    let (impact, _) = compared(&next);
    assert!(impact.revision_modified_new.is_empty());
    assert_eq!(
        names(&next.program, &impact.source.modified_new),
        ["shared.srp"]
    );
    assert_eq!(next.status, CacheStatus::Stored);
    assert_eq!(run(&next.program), b"31 32\n");
    assert_cold(&next, &loader);
}

#[test]
fn unversioned_and_revision_zero_have_distinct_cache_keys_and_reports() {
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", "print(7);").unwrap();
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    assert_eq!(first.revisions, [None]);
    loader.set_document("main.srp", "print(7);", 0).unwrap();
    let second = compile(&mut session, &loader);
    assert_eq!(second.revisions, [Some(0)]);
    assert_eq!(second.status, CacheStatus::Stored);
    let (impact, order) = compared(&second);
    assert_eq!(impact.revision_modified_new, [0]);
    assert_eq!(order, [0]);
    assert!(!Arc::ptr_eq(&first.program, &second.program));
}

#[test]
fn loaded_revision_requirement_rejects_missing_import_revision() {
    let mut loader = MemorySourceLoader::new();
    loader
        .set_document("main.srp", r#"import "lib.srp" as l; print(l.value);"#, 1)
        .unwrap();
    loader.insert("lib.srp", "pub bind value=7;").unwrap();
    let mut session = IncrementalCompiler::default();
    let options = IncrementalCompileOptions {
        require_loaded_revisions: true,
        ..Default::default()
    };
    let result = session.compile("main.srp", &loader, options);
    assert!(matches!(
        result,
        Err(IncrementalCompileError::MissingLoadedRevision { source: 1, identity }) if identity == "lib.srp"
    ));
    assert_eq!(session.stats().failed_requests, 1);
    assert_eq!(session.stats().semantic.entries, 0);
    assert!(session.plan_edits(&["main.srp"]).unwrap().is_none());
    loader
        .set_document("lib.srp", "pub bind value=7;", 0)
        .unwrap();
    let result = session.compile("main.srp", &loader, options).unwrap();
    assert_eq!(result.transition, IncrementalTransition::FirstSuccess);
    assert_eq!(result.revisions, [Some(1), Some(0)]);
}

#[test]
fn import_reorder_preserves_paired_source_ids_and_sorts_new_revision_ids() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    loader
        .set_document(
            "main.srp",
            r#"import "b.srp" as b; import "a.srp" as a; print(a.value,b.value);"#,
            9,
        )
        .unwrap();
    loader
        .set_document("a.srp", A.replace("+1", "+3"), 10)
        .unwrap();
    loader
        .set_document("b.srp", B.replace("+2", "+4"), 11)
        .unwrap();
    let next = compile(&mut session, &loader);
    let (impact, order) = compared(&next);
    assert_eq!(
        names(&first.program, &impact.source.modified_old),
        ["main.srp", "a.srp", "b.srp"]
    );
    assert_eq!(
        names(&next.program, &impact.source.modified_new),
        ["main.srp", "a.srp", "b.srp"]
    );
    assert_eq!(
        names(&next.program, &impact.revision_modified_new),
        ["main.srp", "b.srp", "a.srp"]
    );
    assert_eq!(names(&next.program, order), ["b.srp", "a.srp", "main.srp"]);
    assert_cold(&next, &loader);
}

#[test]
fn added_and_removed_import_identity_report() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    loader
        .set_document("extra.srp", "pub bind value=99;", 9)
        .unwrap();
    loader
        .set_document(
            "main.srp",
            r#"import "a.srp" as a; import "extra.srp" as x; print(a.value,x.value);"#,
            10,
        )
        .unwrap();
    let next = compile(&mut session, &loader);
    let (impact, order) = compared(&next);
    assert_eq!(names(&first.program, &impact.source.removed_old), ["b.srp"]);
    assert_eq!(
        names(&next.program, &impact.source.added_new),
        ["extra.srp"]
    );
    assert_eq!(names(&next.program, order), ["extra.srp", "main.srp"]);
    assert_cold(&next, &loader);
}

#[test]
fn syntax_failure_publishes_no_stale_result_then_recovers_last_success_comparison() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    loader
        .set_document("a.srp", "pub bind value=;", 21)
        .unwrap();
    assert_cold_error(&mut session, &loader, IncrementalCompileOptions::default());
    assert_eq!(session.stats().failed_requests, 1);
    assert_eq!(run(&first.program), b"11 12\n");
    loader
        .set_document("a.srp", A.replace("+1", "+7"), 22)
        .unwrap();
    let next = compile(&mut session, &loader);
    assert_eq!(
        names(&next.program, &compared(&next).0.source.modified_new),
        ["a.srp"]
    );
    assert_cold(&next, &loader);
}

#[test]
fn missing_import_and_reopen_restore_exact_bytes_only() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    assert!(loader.remove_document("shared.srp").unwrap());
    assert_cold_error(&mut session, &loader, IncrementalCompileOptions::default());
    loader
        .set_document("shared.srp", "pub bind value=10;", 3)
        .unwrap();
    let next = compile(&mut session, &loader);
    assert_eq!(next.status, CacheStatus::Hit);
    assert!(Arc::ptr_eq(&first.program, &next.program));
    assert!(compared(&next).0.affected_new.is_empty());
}

#[test]
fn private_import_change_does_not_reuse_old_constant_value() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    loader
        .set_document("shared.srp", "bind value=10;", 21)
        .unwrap();
    assert_cold_error(&mut session, &loader, IncrementalCompileOptions::default());
}

#[test]
fn division_by_zero_constant_failure_matches_cold_diagnostic() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    loader
        .set_document("shared.srp", "pub bind value=1/0;", 21)
        .unwrap();
    assert_cold_error(&mut session, &loader, IncrementalCompileOptions::default());
}

#[test]
fn imported_cycle_after_cached_graph_is_current_compile_failure() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    loader
        .set_document(
            "shared.srp",
            r#"import "a.srp" as a; pub bind value=a.value;"#,
            21,
        )
        .unwrap();
    assert_cold_error(&mut session, &loader, IncrementalCompileOptions::default());
}

#[test]
fn unicode_coordinate_rebase_across_importer_edit_matches_cold_error() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    loader
        .set_document(
            "main.srp",
            format!("// Unicode: \u{03b1}\u{1f680}\r\n{MAIN}"),
            14,
        )
        .unwrap();
    let next = compile(&mut session, &loader);
    assert_cold(&next, &loader);
    loader
        .set_document(
            "a.srp",
            r#"import "shared.srp" as s; pub bind value=s.missing;"#,
            15,
        )
        .unwrap();
    assert_cold_error(&mut session, &loader, IncrementalCompileOptions::default());
}

#[test]
fn module_limit_failure_cannot_hit_previous_graph() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    let options = IncrementalCompileOptions {
        module_limits: ModuleLimits {
            max_files: 1,
            ..ModuleLimits::default()
        },
        ..Default::default()
    };
    assert_cold_error(&mut session, &loader, options);
}

#[test]
fn context_change_invalidates_transition_even_for_same_source() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    let options = IncrementalCompileOptions {
        require_loaded_revisions: true,
        ..Default::default()
    };
    let next = session.compile("main.srp", &loader, options).unwrap();
    assert_eq!(next.transition, IncrementalTransition::ContextChanged);
    assert_cold(&next, &loader);
}

#[test]
fn entry_change_is_new_context_and_distinct_semantic_output() {
    let mut loader = diamond();
    loader.set_document("other.srp", "print(99);", 1).unwrap();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    let next = session
        .compile("other.srp", &loader, Default::default())
        .unwrap();
    assert_eq!(next.transition, IncrementalTransition::ContextChanged);
    assert_eq!(run(&next.program), b"99\n");
}

#[test]
fn baseline_source_budget_is_independent_of_successful_compilation() {
    let loader = diamond();
    let mut limits = IncrementalCacheLimits {
        max_transition_source_bytes: 1,
        ..IncrementalCacheLimits::default()
    };
    let mut session = IncrementalCompiler::new(limits);
    let first = compile(&mut session, &loader);
    assert_eq!(
        first.transition,
        IncrementalTransition::Unavailable(TransitionUnavailable::SourceBudget)
    );
    assert_eq!(session.stats().transition_source_bytes, 0);
    assert_eq!(run(&first.program), b"11 12\n");
    limits.max_transition_source_bytes = 1024;
    session.set_limits(limits);
    let second = compile(&mut session, &loader);
    assert_eq!(
        second.transition,
        IncrementalTransition::Unavailable(TransitionUnavailable::PreviousBaselineUnavailable)
    );
    assert!(session.plan_edits(&["shared.srp"]).unwrap().is_some());
    let third = compile(&mut session, &loader);
    assert!(compared(&third).0.affected_new.is_empty());
}

#[test]
fn metadata_budget_does_not_turn_success_into_error_or_empty_impact() {
    let loader = diamond();
    let mut limits = IncrementalCacheLimits::default();
    limits.invalidation.max_edges = 1;
    let mut session = IncrementalCompiler::new(limits);
    let result = compile(&mut session, &loader);
    assert_eq!(
        result.transition,
        IncrementalTransition::Unavailable(TransitionUnavailable::Metadata(
            InvalidationError::EdgeLimit
        ))
    );
    assert_eq!(run(&result.program), b"11 12\n");
    assert_eq!(session.stats().transition_source_bytes, 0);
}

#[test]
fn no_semantic_retention_still_allows_bounded_transition_comparison() {
    let loader = diamond();
    let mut limits = IncrementalCacheLimits::default();
    limits.semantic.max_entries = 0;
    let mut session = IncrementalCompiler::new(limits);
    assert_eq!(compile(&mut session, &loader).status, CacheStatus::Uncached);
    let second = compile(&mut session, &loader);
    assert_eq!(second.status, CacheStatus::Uncached);
    assert_eq!(session.stats().semantic.entries, 0);
    assert!(session.stats().transition_source_bytes > 0);
    assert!(compared(&second).0.affected_new.is_empty());
}

#[test]
fn limits_shrink_all_independent_tiers_and_baseline() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    let mut limits = session.limits();
    limits.semantic.max_entries = 0;
    limits.tokens.max_entries = 0;
    limits.syntax.max_entries = 0;
    limits.constants.max_entries = 0;
    limits.constant_validation.max_entries = 0;
    limits.max_transition_source_bytes = 0;
    session.set_limits(limits);
    let stats = session.stats();
    assert_eq!(stats.semantic.entries, 0);
    assert_eq!(stats.tokens.entries, 0);
    assert_eq!(stats.syntax.entries, 0);
    assert_eq!(stats.constants.entries, 0);
    assert_eq!(stats.constant_validation.unwrap().entries, 0);
    assert_eq!(stats.transition_source_bytes, 0);
    assert_eq!(compile(&mut session, &loader).status, CacheStatus::Uncached);
}

#[test]
fn explicit_identity_eviction_drops_baseline_but_not_returned_arc() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    let unrelated = session.evict_identity("unknown.srp");
    assert_eq!(unrelated.semantic, 0);
    assert!(!unrelated.discarded_transition_baseline);
    let removed = session.evict_identity("shared.srp");
    assert_eq!(removed.semantic, 1);
    assert!(removed.syntax > 0);
    assert!(removed.constants > 0);
    assert!(removed.discarded_transition_baseline);
    assert_eq!(run(&first.program), b"11 12\n");
    let second = compile(&mut session, &loader);
    assert_eq!(
        second.transition,
        IncrementalTransition::Unavailable(TransitionUnavailable::PreviousBaselineUnavailable)
    );
    assert_cold(&second, &loader);
}

#[test]
fn clear_discards_retention_without_resetting_lifetime_counters() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    compile(&mut session, &loader);
    let stats = session.stats();
    session.clear();
    let after = session.stats();
    assert_eq!(after.semantic.entries, 0);
    assert_eq!(after.successful_requests, stats.successful_requests);
    assert_eq!(after.semantic.hits, stats.semantic.hits);
    assert!(session.plan_edits(&["shared.srp"]).unwrap().is_none());
}

#[test]
fn edit_plan_preflights_duplicates_unknowns_and_order() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    let plan = session.plan_edits(&["b.srp", "b.srp"]).unwrap().unwrap();
    assert_eq!(
        names(&first.program, &plan.rebuild_order),
        ["b.srp", "main.srp"]
    );
    let all = session.plan_edits(&["missing.srp"]).unwrap().unwrap();
    assert!(all.impact.unknown_identity);
    assert_eq!(
        names(&first.program, &all.rebuild_order),
        ["shared.srp", "a.srp", "b.srp", "main.srp"]
    );
    let empty = session.plan_edits(&[]).unwrap().unwrap();
    assert!(empty.rebuild_order.is_empty());
    assert!(!empty.impact.must_rediscover);
}

#[test]
fn over_budget_edit_preflight_leaves_all_tiers_untouched() {
    let loader = diamond();
    let mut limits = IncrementalCacheLimits::default();
    limits.invalidation.max_changed_files = 1;
    let mut session = IncrementalCompiler::new(limits);
    compile(&mut session, &loader);
    let stats = session.stats();
    assert_eq!(
        session.plan_edits(&["new", "shared.srp"]),
        Err(InvalidationError::EditLimit)
    );
    assert_eq!(session.stats(), stats);
}

#[test]
fn all_caches_entry_point_works_with_explicit_revision_vector() {
    let loader = diamond();
    let mut semantic = CompilationCache::new(CacheLimits::default());
    let mut tokens = TokenCache::new(TokenCacheLimits::default());
    let mut syntax = SyntaxCache::new(SyntaxCacheLimits::default());
    let mut constants = ConstantCache::new(ConstantCacheLimits::default());
    let options = CachedCompileOptions::new(&[1, 2, 3, 4]);
    let first = semantic
        .compile_with_all_caches(
            "main.srp",
            &loader,
            options,
            &mut tokens,
            &mut syntax,
            &mut constants,
        )
        .unwrap();
    let second = semantic
        .compile_with_all_caches(
            "main.srp",
            &loader,
            options,
            &mut tokens,
            &mut syntax,
            &mut constants,
        )
        .unwrap();
    assert!(Arc::ptr_eq(&first.program, &second.program));
    assert!(constants.stats().entries > 0);
    assert_eq!(second.status, CacheStatus::Hit);
    let mismatched = CachedCompileOptions::new(&[4, 3, 2, 1]);
    assert!(matches!(
        semantic.compile_with_all_caches(
            "main.srp",
            &loader,
            mismatched,
            &mut tokens,
            &mut syntax,
            &mut constants
        ),
        Err(CachedCompileError::RevisionMismatch { .. })
    ));
}

#[test]
fn dependency_order_rejects_invalid_ids_and_deduplicates_import_aliases() {
    let loader = documents(&[
        (
            "main.srp",
            r#"import "lib.srp" as a; import "lib.srp" as b; print(a.value,b.value);"#,
            1,
        ),
        ("lib.srp", "pub bind value=7;", 2),
    ]);
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    let snapshot =
        InvalidationSnapshot::new(&first.program, InvalidationLimits::default()).unwrap();
    assert_eq!(snapshot.dependency_order(&[0, 1, 0, 1]).unwrap(), [1, 0]);
    assert_eq!(snapshot.dependency_order(&[0]).unwrap(), [0]);
    assert_eq!(
        snapshot.dependency_order(&[99]),
        Err(InvalidationError::InvalidGraph)
    );
    let tiny = InvalidationSnapshot::new(
        &first.program,
        InvalidationLimits {
            max_files: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        tiny.dependency_order(&[0, 0, 0]),
        Err(InvalidationError::FileLimit)
    );
}

#[test]
fn revision_transition_rejects_cross_graph_vector_length_mismatch() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    let result = compile(&mut session, &loader);
    let snapshot =
        InvalidationSnapshot::new(&result.program, InvalidationLimits::default()).unwrap();
    assert_eq!(
        snapshot.compare_with_revisions(&snapshot, &[], &result.revisions),
        Err(InvalidationError::RevisionCount)
    );
    assert_eq!(
        snapshot.compare_with_revisions(&snapshot, &result.revisions, &[]),
        Err(InvalidationError::RevisionCount)
    );
}

#[test]
fn dependency_order_matches_independent_reachability_oracle_on_small_dags() {
    // All 64 forward-edge DAGs on four nodes. The entry imports every node
    // so disconnected subgraphs are still reachable. Use an independent
    // transitive closure oracle on named identities, not compiler edges.
    let edges = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)];
    for mask in 0..64 {
        let mut loader = MemorySourceLoader::new();
        let mut main = String::new();
        for v in 1..=4 {
            main.push_str(&format!("import \"m{v}.srp\" as m{v}; "));
        }
        main.push_str("print(0);");
        loader.set_document("main.srp", main, 0).unwrap();
        for v in 1..=4 {
            let mut text = String::new();
            for (bit, &(a, b)) in edges.iter().enumerate() {
                if a == v && mask & (1 << bit) != 0 {
                    text.push_str(&format!("import \"m{b}.srp\" as m{b}; "));
                }
            }
            text.push_str(&format!("pub bind value={v};"));
            loader.set_document(format!("m{v}.srp"), text, 1).unwrap();
        }
        let compiled =
            modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
        let snapshot = InvalidationSnapshot::new(&compiled, InvalidationLimits::default()).unwrap();
        for root in 1..=4 {
            let mut expected = [false; 5];
            expected[0] = true;
            expected[root] = true;
            loop {
                let before = expected;
                for (bit, &(a, b)) in edges.iter().enumerate() {
                    if mask & (1 << bit) != 0 && expected[b] {
                        expected[a] = true;
                    }
                }
                if before == expected {
                    break;
                }
            }
            let name = format!("m{root}.srp");
            let impact = snapshot.plan_edits(&[&name]).unwrap();
            let order = snapshot.dependency_order(&impact.affected).unwrap();
            let position = names(&compiled, &order);
            let mut expected_names = vec!["main.srp".to_string()];
            for (v, &affected) in expected.iter().enumerate().skip(1) {
                if affected {
                    expected_names.push(format!("m{v}.srp"));
                }
            }
            let mut actual_names = position.clone();
            actual_names.sort();
            expected_names.sort();
            assert_eq!(actual_names, expected_names, "mask={mask} root={root}");
            assert_eq!(position.last().unwrap(), "main.srp");
            for (bit, &(a, b)) in edges.iter().enumerate() {
                if mask & (1 << bit) != 0 && expected[a] && expected[b] {
                    let a = position
                        .iter()
                        .position(|name| name == &format!("m{a}.srp"))
                        .unwrap();
                    let b = position
                        .iter()
                        .position(|name| name == &format!("m{b}.srp"))
                        .unwrap();
                    assert!(b < a, "mask={mask} root={root}");
                }
            }
        }
    }
}

#[test]
fn known_edit_purge_all_tiers_retains_unedited_constant_values_and_baseline() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    let before = session.stats();
    let purge = session.purge_edits(&["a.srp", "a.srp"]).unwrap().unwrap();
    assert_eq!(purge.removed.semantic, 1);
    assert_eq!(purge.removed.syntax, 1);
    assert_eq!(purge.removed.tokens, 1);
    assert!(purge.removed.constants > 0);
    assert!(purge.removed.constant_validation > 0);
    assert!(!purge.removed.discarded_transition_baseline);
    assert_eq!(
        names(&first.program, &purge.plan.rebuild_order),
        ["a.srp", "main.srp"]
    );
    assert!(session.stats().constants.entries > 0);
    assert_eq!(
        session.stats().transition_source_bytes,
        before.transition_source_bytes
    );
    assert_eq!(
        session.stats().successful_requests,
        before.successful_requests
    );
    loader
        .set_document("a.srp", A.replace("+1", "+7"), 21)
        .unwrap();
    let next = compile(&mut session, &loader);
    assert_eq!(
        names(&next.program, &compared(&next).0.source.modified_new),
        ["a.srp"]
    );
    assert_cold(&next, &loader);
}

#[test]
fn unknown_edit_purge_clears_every_cache_tier_and_rebuilds_full_old_graph() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &loader);
    let purge = session.purge_edits(&["new.srp"]).unwrap().unwrap();
    assert!(purge.plan.impact.unknown_identity);
    assert_eq!(
        names(&first.program, &purge.plan.rebuild_order),
        ["shared.srp", "a.srp", "b.srp", "main.srp"]
    );
    let stats = session.stats();
    assert_eq!(stats.semantic.entries, 0);
    assert_eq!(stats.tokens.entries, 0);
    assert_eq!(stats.syntax.entries, 0);
    assert_eq!(stats.constants.entries, 0);
    assert_eq!(stats.constant_validation.unwrap().entries, 0);
    assert!(stats.transition_source_bytes > 0);
    let next = compile(&mut session, &loader);
    assert_eq!(next.status, CacheStatus::Stored);
    assert!(compared(&next).0.affected_new.is_empty());
}

#[test]
fn rejected_edit_purge_is_atomic_across_all_tiers() {
    let loader = diamond();
    let mut limits = IncrementalCacheLimits::default();
    limits.invalidation.max_changed_files = 1;
    let mut session = IncrementalCompiler::new(limits);
    compile(&mut session, &loader);
    let stats = session.stats();
    assert_eq!(
        session.purge_edits(&["new.srp", "a.srp"]),
        Err(InvalidationError::EditLimit)
    );
    assert_eq!(session.stats(), stats);
    assert_eq!(compile(&mut session, &loader).status, CacheStatus::Hit);
}

#[test]
fn empty_edit_purge_is_noop_and_no_baseline_does_not_guess() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    assert_eq!(session.purge_edits(&["main.srp"]).unwrap(), None);
    compile(&mut session, &loader);
    let stats = session.stats();
    let purge = session.purge_edits(&[]).unwrap().unwrap();
    assert_eq!(purge.removed, Default::default());
    assert!(purge.plan.rebuild_order.is_empty());
    assert_eq!(session.stats(), stats);
}

#[test]
fn edit_purge_with_different_graphs_preserves_unrelated_cached_modules() {
    let mut loader = diamond();
    loader
        .set_document("separate.srp", "print(99);", 1)
        .unwrap();
    let mut session = IncrementalCompiler::default();
    let separate = session
        .compile("separate.srp", &loader, Default::default())
        .unwrap();
    compile(&mut session, &loader);
    let purge = session.purge_edits(&["shared.srp"]).unwrap().unwrap();
    assert_eq!(purge.removed.semantic, 1);
    assert_eq!(session.stats().semantic.entries, 1);
    let again = session
        .compile("separate.srp", &loader, Default::default())
        .unwrap();
    assert!(Arc::ptr_eq(&separate.program, &again.program));
    assert_eq!(again.status, CacheStatus::Hit);
}

#[test]
fn generated_edit_history_equivalence_includes_reversions_and_revision_rollbacks() {
    let mut loader = diamond();
    let mut session = IncrementalCompiler::default();
    let mut initial = 0x5123_u64;
    for step in 0..48 {
        // Fixed deterministic sequence: update one leaf, sometimes return to
        // an earlier exact input/revision, sometimes alter importer bytes.
        initial = initial.wrapping_mul(6364136223846793005).wrapping_add(1);
        let value = (initial >> 32) % 31;
        match step % 6 {
            0 => loader
                .set_document("shared.srp", format!("pub bind value={value};"), step)
                .unwrap(),
            1 => loader
                .set_document("a.srp", A.replace("+1", &format!("+{value}")), step)
                .unwrap(),
            2 => loader
                .set_document("b.srp", B.replace("+2", &format!("+{value}")), step)
                .unwrap(),
            3 => loader
                .set_document("main.srp", format!("// step {step}\n{MAIN}"), step)
                .unwrap(),
            4 => loader
                .set_document("shared.srp", "pub bind value=10;", 3)
                .unwrap(),
            _ => loader.set_document("main.srp", MAIN, 1).unwrap(),
        }
        let result = compile(&mut session, &loader);
        assert_cold(&result, &loader);
    }
    assert_eq!(session.stats().successful_requests, 48);
    assert_eq!(session.stats().failed_requests, 0);
}

#[test]
fn cached_constant_node_limit_is_revalidated_on_request_change() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    let options = IncrementalCompileOptions {
        constant_limits: modules::ConstantLimits {
            max_nodes: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_cold_error(&mut session, &loader, options);
}

#[test]
fn cached_constant_step_limit_is_revalidated_on_request_change() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    let options = IncrementalCompileOptions {
        constant_limits: modules::ConstantLimits {
            max_steps: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_cold_error(&mut session, &loader, options);
}

#[test]
fn cached_type_limit_is_revalidated_on_request_change() {
    let loader = diamond();
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &loader);
    let options = IncrementalCompileOptions {
        type_limits: scarp::types::TypeLimits {
            max_types: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_cold_error(&mut session, &loader, options);
}

#[test]
fn fresh_resolution_detects_loader_alias_retarget_without_text_edit() {
    struct Alias<'a> {
        inner: &'a MemorySourceLoader,
        selected: &'a str,
    }
    impl SourceLoader for Alias<'_> {
        fn resolve(
            &self,
            importer: Option<&str>,
            specifier: &str,
        ) -> Result<String, SourceLoadError> {
            if importer == Some("main.srp") && specifier == "selected.srp" {
                self.inner.resolve(importer, self.selected)
            } else {
                self.inner.resolve(importer, specifier)
            }
        }
        fn load(&self, identity: &str, max: usize) -> Result<String, SourceLoadError> {
            self.inner.load(identity, max)
        }
        fn load_with_revision(
            &self,
            identity: &str,
            max: usize,
        ) -> Result<LoadedSource, SourceLoadError> {
            self.inner.load_with_revision(identity, max)
        }
    }
    let inner = documents(&[
        (
            "main.srp",
            r#"import "selected.srp" as a; print(a.value);"#,
            1,
        ),
        ("old.srp", "pub bind value=3;", 2),
        ("new.srp", "pub bind value=4;", 2),
    ]);
    let old = Alias {
        inner: &inner,
        selected: "old.srp",
    };
    let new = Alias {
        inner: &inner,
        selected: "new.srp",
    };
    let mut session = IncrementalCompiler::default();
    let first = compile(&mut session, &old);
    let second = compile(&mut session, &new);
    assert_eq!(run(&first.program), b"3\n");
    assert_eq!(run(&second.program), b"4\n");
    assert_eq!(second.status, CacheStatus::Stored);
    let (impact, rebuild) = compared(&second);
    assert_eq!(
        names(&first.program, &impact.source.removed_old),
        ["old.srp"]
    );
    assert_eq!(
        names(&second.program, &impact.source.added_new),
        ["new.srp"]
    );
    assert_eq!(
        names(&second.program, &impact.source.modified_new),
        ["main.srp"]
    );
    assert_eq!(names(&second.program, rebuild), ["new.srp", "main.srp"]);
    assert_cold(&second, &new);
}

#[test]
fn source_display_label_change_rebuilds_current_diagnostic_coordinate_metadata() {
    struct Labels<'a> {
        inner: &'a MemorySourceLoader,
        caption: &'a str,
    }
    impl SourceLoader for Labels<'_> {
        fn resolve(&self, importer: Option<&str>, name: &str) -> Result<String, SourceLoadError> {
            self.inner.resolve(importer, name)
        }
        fn load(&self, name: &str, max: usize) -> Result<String, SourceLoadError> {
            self.inner.load(name, max)
        }
        fn load_with_revision(
            &self,
            name: &str,
            max: usize,
        ) -> Result<LoadedSource, SourceLoadError> {
            self.inner.load_with_revision(name, max)
        }
        fn display_name(&self, name: &str) -> String {
            if name == "shared.srp" {
                self.caption.to_owned()
            } else {
                name.to_owned()
            }
        }
    }
    let inner = diamond();
    let old = Labels {
        inner: &inner,
        caption: "Old shared source",
    };
    let new = Labels {
        inner: &inner,
        caption: "New shared source",
    };
    let mut session = IncrementalCompiler::default();
    compile(&mut session, &old);
    let next = compile(&mut session, &new);
    let (impact, _) = compared(&next);
    assert_eq!(
        names(&next.program, &impact.source.modified_new),
        ["shared.srp"]
    );
    assert!(impact.revision_modified_new.is_empty());
    assert_eq!(next.status, CacheStatus::Stored);
    assert_cold(&next, &new);
}

#[test]
fn token_tier_remains_usable_when_syntax_and_semantic_retention_disabled() {
    let loader = diamond();
    let mut limits = IncrementalCacheLimits::default();
    limits.semantic.max_entries = 0;
    limits.syntax.max_entries = 0;
    let mut session = IncrementalCompiler::new(limits);
    compile(&mut session, &loader);
    let before = session.stats();
    let next = compile(&mut session, &loader);
    assert_eq!(next.status, CacheStatus::Uncached);
    assert!(session.stats().tokens.hits > before.tokens.hits);
    assert_eq!(session.stats().syntax.entries, 0);
    assert_cold(&next, &loader);
}
