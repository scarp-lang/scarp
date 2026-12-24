use scarp::{
    diagnostics::DiagnosticKind,
    modules::{
        self,
        cache::{ConstantCache, ConstantCacheLimits},
        symbols::{IndexLimits, IndexedProgram},
        ConstantLimits, MemorySourceLoader, ModuleDiagnostic, ModuleLimits, ModuleProgram,
    },
    types::TypeLimits,
};

fn loader(files: &[(&str, &str)]) -> MemorySourceLoader {
    let mut result = MemorySourceLoader::new();
    for &(name, source) in files {
        result.insert(name, source).unwrap();
    }
    result
}

fn cache(entries: usize, bytes: usize) -> ConstantCache {
    let mut cache = ConstantCache::new(ConstantCacheLimits::default());
    cache.set_module_validation_limits(ConstantCacheLimits {
        max_entries: entries,
        max_retained_bytes: bytes,
    });
    cache
}

fn build(
    entry: &str,
    files: &MemorySourceLoader,
    nodes: usize,
    cache: Option<&mut ConstantCache>,
) -> Result<ModuleProgram, ModuleDiagnostic> {
    let graph = modules::load(entry, files, ModuleLimits::default())?;
    let constants = ConstantLimits {
        max_nodes: nodes,
        ..ConstantLimits::default()
    };
    match cache {
        None => modules::resolve_with_constant_limits(graph, constants),
        Some(cache) => {
            modules::resolve_with_constant_cache(graph, constants, TypeLimits::default(), cache)
        }
    }
}

fn run(program: &ModuleProgram) -> Vec<u8> {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, Default::default())
        .unwrap();
    assert!(err.is_empty());
    out
}

fn references(program: &IndexedProgram) -> Vec<u8> {
    let mut result = Vec::new();
    program.index().write_references_json(&mut result).unwrap();
    result
}

fn unchanged_diag(warm: ModuleDiagnostic, cold: ModuleDiagnostic, kind: DiagnosticKind) {
    assert_eq!(cold.diagnostic.kind, kind);
    assert_eq!(warm.diagnostic, cold.diagnostic);
    assert_eq!(warm.render(), cold.render());
    let (mut warm_json, mut cold_json) = (Vec::new(), Vec::new());
    warm.write_json(&mut warm_json).unwrap();
    cold.write_json(&mut cold_json).unwrap();
    assert_eq!(warm_json, cold_json);
}

#[test]
fn warm_diamond_retains_local_receipts_but_rebuilds_current_dependencies() {
    let mut cache = cache(16, 4096);
    let mut files = loader(&[
        (
            "main.srp",
            "import \"a.srp\" as a;\nimport \"b.srp\" as b;\npub bind total = a.value + b.value; print(total);",
        ),
        ("a.srp", "import \"café.srp\" as leaf; pub bind value = leaf.base + 1;"),
        ("b.srp", "import \"café.srp\" as leaf; pub bind value = leaf.base + 2;"),
        ("café.srp", "pub bind base = 3;"),
    ]);
    let old = build("main.srp", &files, 100, Some(&mut cache)).unwrap();
    assert_eq!(run(&old), b"9\n");
    assert_eq!(cache.module_validation_stats().unwrap().entries, 4);

    files
        .set_document("café.srp", "// édition 🌍\r\npub bind base = 8;", 2)
        .unwrap();
    let load = || modules::load("main.srp", &files, ModuleLimits::default()).unwrap();
    let warm = modules::resolve_indexed_with_constant_cache(
        load(),
        ConstantLimits::default(),
        TypeLimits::default(),
        IndexLimits::default(),
        &mut cache,
    )
    .unwrap();
    let cold = modules::resolve_indexed(load(), IndexLimits::default()).unwrap();
    assert_eq!(run(warm.program()), b"19\n");
    assert_eq!(run(&old), b"9\n");
    assert_eq!(references(&warm), references(&cold));
    assert_eq!(
        warm.program().constant_dependencies(),
        cold.program().constant_dependencies()
    );
    let stats = cache.module_validation_stats().unwrap();
    assert_eq!((stats.hits, stats.misses, stats.entries), (3, 5, 5));
}

#[test]
fn receipt_cannot_turn_an_entry_runtime_binding_into_an_imported_constant() {
    let files = loader(&[
        ("lib.srp", "bind value = len(\"x\");"),
        ("main.srp", "import \"lib.srp\" as lib;"),
    ]);
    let mut cache = cache(8, 2048);
    build("lib.srp", &files, 100, Some(&mut cache)).unwrap();
    unchanged_diag(
        build("main.srp", &files, 100, Some(&mut cache)).unwrap_err(),
        build("main.srp", &files, 100, None).unwrap_err(),
        DiagnosticKind::ModuleSyntax,
    );
    let stats = cache.module_validation_stats().unwrap();
    assert_eq!((stats.hits, stats.misses, stats.entries), (0, 2, 1));
}

#[test]
fn same_bytes_at_different_canonical_identities_have_separate_receipts() {
    let source = "pub bind value = 1;";
    let files = loader(&[("one.srp", source), ("two.srp", source)]);
    let mut cache = cache(4, 2048);
    for path in ["one.srp", "two.srp", "one.srp"] {
        build(path, &files, 10, Some(&mut cache)).unwrap();
    }
    let stats = cache.module_validation_stats().unwrap();
    assert_eq!((stats.hits, stats.misses, stats.entries), (1, 2, 2));
}

#[test]
fn identical_bytes_at_new_editor_revision_can_reuse_source_local_validation() {
    let source = "pub bind value = 1;";
    let mut files = loader(&[("main.srp", source)]);
    let mut cache = cache(4, 2048);
    build("main.srp", &files, 10, Some(&mut cache)).unwrap();
    files.set_document("main.srp", source, 2).unwrap();
    let graph = modules::load("main.srp", &files, ModuleLimits::default()).unwrap();
    assert_eq!(graph.source_revision(0), Some(2));
    modules::resolve_with_constant_cache(
        graph,
        ConstantLimits::default(),
        TypeLimits::default(),
        &mut cache,
    )
    .unwrap();
    assert_eq!(cache.module_validation_stats().unwrap().hits, 1);
}

#[test]
fn receipt_budget_replays_exact_cost_across_modules() {
    let files = loader(&[
        (
            "main.srp",
            "import \"lib.srp\" as lib; pub bind result_value = lib.value + 1;",
        ),
        ("lib.srp", "pub bind value = 2 + 3;"),
    ]);
    let mut cache = cache(8, 2048);
    build("main.srp", &files, 6, Some(&mut cache)).unwrap();
    build("main.srp", &files, 6, Some(&mut cache)).unwrap();
    assert_eq!(cache.module_validation_stats().unwrap().hits, 2);

    unchanged_diag(
        build("main.srp", &files, 5, Some(&mut cache)).unwrap_err(),
        build("main.srp", &files, 5, None).unwrap_err(),
        DiagnosticKind::ModuleLimit,
    );
    let stats = cache.module_validation_stats().unwrap();
    assert_eq!((stats.hits, stats.misses, stats.entries), (3, 3, 2));
}

#[test]
fn budget_failure_rewalks_current_unicode_source_map_positions() {
    let mut files = loader(&[
        ("main.srp", "import \"lib.srp\" as lib;"),
        ("lib.srp", "// entrée 🌍\r\npub bind value = 2 + 3;"),
    ]);
    let mut cache = cache(8, 2048);
    build("main.srp", &files, 3, Some(&mut cache)).unwrap();
    files
        .set_document("main.srp", "// moved 🌍\r\nimport \"lib.srp\" as lib;", 2)
        .unwrap();
    let warm = build("main.srp", &files, 2, Some(&mut cache)).unwrap_err();
    let location = warm.sources.locate_span(warm.diagnostic.span).unwrap();
    assert_eq!(warm.sources.files()[location.source].name, "lib.srp");
    assert_eq!(location.start.line, 2);
    unchanged_diag(
        warm,
        build("main.srp", &files, 2, None).unwrap_err(),
        DiagnosticKind::ModuleLimit,
    );
}

#[test]
fn unchanged_importer_receipt_does_not_keep_export_visibility() {
    let mut files = loader(&[
        (
            "main.srp",
            "import \"lib.srp\" as lib; pub bind value = lib.answer;",
        ),
        ("lib.srp", "pub bind answer = 8;"),
    ]);
    let mut cache = cache(8, 2048);
    build("main.srp", &files, 100, Some(&mut cache)).unwrap();
    files
        .set_document("lib.srp", "bind answer = 8;", 2)
        .unwrap();
    unchanged_diag(
        build("main.srp", &files, 100, Some(&mut cache)).unwrap_err(),
        build("main.srp", &files, 100, None).unwrap_err(),
        DiagnosticKind::ModuleVisibility,
    );
    assert_eq!(cache.module_validation_stats().unwrap().hits, 1);
}

#[test]
fn local_dependency_cycle_failures_are_not_retained() {
    let mut files = loader(&[("main.srp", "pub bind x = 1; pub bind y = x;")]);
    let mut cache = cache(4, 2048);
    build("main.srp", &files, 100, Some(&mut cache)).unwrap();
    files
        .set_document("main.srp", "pub bind x = y; pub bind y = x;", 2)
        .unwrap();
    for _ in 0..2 {
        unchanged_diag(
            build("main.srp", &files, 100, Some(&mut cache)).unwrap_err(),
            build("main.srp", &files, 100, None).unwrap_err(),
            DiagnosticKind::ModuleCycle,
        );
    }
    let stats = cache.module_validation_stats().unwrap();
    assert_eq!((stats.hits, stats.misses, stats.entries), (0, 3, 1));
}

#[test]
fn forward_reference_keeps_the_later_declaration_note() {
    let files = loader(&[("main.srp", "pub bind x = y; pub bind y = 3;")]);
    let mut cache = cache(4, 2048);
    let warm = build("main.srp", &files, 100, Some(&mut cache)).unwrap_err();
    assert!(warm
        .render()
        .contains("the later constant is declared here"));
    unchanged_diag(
        warm,
        build("main.srp", &files, 100, None).unwrap_err(),
        DiagnosticKind::ModuleSymbol,
    );
    assert_eq!(cache.module_validation_stats().unwrap().entries, 0);
}

#[test]
fn validation_fifo_hits_do_not_promote_entries() {
    let source = "pub bind value = 1;";
    let files = loader(&[("a.srp", source), ("b.srp", source), ("c.srp", source)]);
    let mut cache = cache(2, 2048);
    for path in ["a.srp", "b.srp", "a.srp", "c.srp", "b.srp", "a.srp"] {
        build(path, &files, 10, Some(&mut cache)).unwrap();
    }
    let stats = cache.module_validation_stats().unwrap();
    assert_eq!(
        (stats.hits, stats.misses, stats.evictions, stats.entries),
        (2, 4, 2, 2)
    );
}

#[test]
fn validation_byte_budget_has_an_exact_boundary_and_no_shared_evictions() {
    let source = "pub bind value = 1;";
    let files = loader(&[("main.srp", source)]);
    let exact = "main.srp".len() + source.len();
    let mut cache = cache(4, exact);
    build("main.srp", &files, 10, Some(&mut cache)).unwrap();
    assert_eq!(
        cache.module_validation_stats().unwrap().retained_bytes,
        exact
    );

    cache.set_module_validation_limits(ConstantCacheLimits {
        max_entries: 4,
        max_retained_bytes: exact - 1,
    });
    build("main.srp", &files, 10, Some(&mut cache)).unwrap();
    let stats = cache.module_validation_stats().unwrap();
    assert_eq!(
        (
            stats.entries,
            stats.retained_bytes,
            stats.evictions,
            stats.bypasses
        ),
        (0, 0, 1, 1)
    );
    assert_eq!(cache.stats().entries, 1);
    assert_eq!(cache.stats().hits, 1);
}

#[test]
fn identity_evict_and_clear_update_both_tiers_without_losing_other_receipts() {
    let source = "pub bind value = 1;";
    let files = loader(&[("a.srp", source), ("b.srp", source)]);
    let mut cache = cache(4, 2048);
    for path in ["a.srp", "b.srp"] {
        build(path, &files, 10, Some(&mut cache)).unwrap();
    }
    assert_eq!(cache.evict_identity("a.srp"), 1);
    build("b.srp", &files, 10, Some(&mut cache)).unwrap();
    let stats = cache.module_validation_stats().unwrap();
    assert_eq!((stats.entries, stats.hits, stats.evictions), (1, 1, 1));
    cache.clear();
    let stats = cache.module_validation_stats().unwrap();
    assert_eq!(
        (stats.entries, stats.retained_bytes, stats.evictions),
        (0, 0, 2)
    );
    assert_eq!(cache.stats().entries, 0);
}

#[test]
fn default_fold_cache_accepts_local_decimal_references_without_validation_opt_in() {
    let files = loader(&[(
        "main.srp",
        "pub bind tax = 0.20d; pub bind gross = tax + 1d; print(gross);",
    )]);
    let mut cache = ConstantCache::new(Default::default());
    for _ in 0..2 {
        assert_eq!(
            run(&build("main.srp", &files, 100, Some(&mut cache)).unwrap()),
            b"1.2\n"
        );
    }
    assert_eq!(cache.stats().hits, 2);
    assert_eq!(cache.module_validation_stats(), None);
}

#[test]
fn imported_decimal_key_checks_canonical_value_and_scale_on_edits() {
    let mut files = loader(&[
        (
            "main.srp",
            "import \"prices.srp\" as prices; pub bind gross = prices.tax + 1d; print(gross);",
        ),
        ("prices.srp", "pub bind tax = 0.20d;"),
    ]);
    let mut cache = cache(8, 2048);
    assert_eq!(
        run(&build("main.srp", &files, 100, Some(&mut cache)).unwrap()),
        b"1.2\n"
    );
    for (revision, source, expected, hits) in [
        (2, "pub bind tax = 0.2d;", &b"1.2\n"[..], 1),
        (3, "pub bind tax = 0.02d;", &b"1.02\n"[..], 1),
        (4, "pub bind tax = -0.02d;", &b"0.98\n"[..], 1),
    ] {
        files.set_document("prices.srp", source, revision).unwrap();
        let warm = build("main.srp", &files, 100, Some(&mut cache)).unwrap();
        let cold = build("main.srp", &files, 100, None).unwrap();
        assert_eq!(run(&warm), expected);
        assert_eq!(run(&warm), run(&cold));
        assert_eq!(cache.stats().hits, hits);
    }
}
