use scarp::modules::{
    self,
    cache::{SyntaxCache, SyntaxCacheLimits},
    MemorySourceLoader, ModuleLimits,
};

fn loader(source: &str) -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", source).unwrap();
    loader
}

fn compile(source: &MemorySourceLoader, cache: &mut SyntaxCache) -> Vec<u8> {
    let graph = modules::load_with_syntax_cache("main.srp", source, ModuleLimits::default(), cache)
        .unwrap();
    let program = modules::resolve(graph).unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    program
        .execute(&mut stdout, &mut stderr, Default::default())
        .unwrap();
    assert!(stderr.is_empty());
    stdout
}

#[test]
fn separately_retained_source_types_obey_exact_admission_and_live_limits() {
    // Syntax nodes and retained logical type nodes, respectively. Under C8,
    // only the first column was counted for these source type sites.
    for (text, syntax_nodes, type_nodes) in [
        ("record Entry { value: list<list<integer>> }", 2, 3),
        ("variant Choice { Pick(list<list<integer>>), Empty }", 3, 3),
        (
            "pure funcra carry(value: list<list<integer>>) -> list<list<integer>> { return value; }",
            3,
            6,
        ),
        ("bind value: list<list<integer>> = [list: [list: 1]];", 4, 3),
        ("bind empty = [array: <list<list<integer>>>];", 2, 3),
        ("bind empty = [list: <list<list<integer>>>];", 2, 3),
        ("bind empty = [map: <integer, list<list<integer>>>];", 2, 4),
        (
            "pure funcra empty<T>() -> option<T> { return new option<T>::None(); }",
            4,
            8,
        ),
    ] {
        let source = loader(text);
        let n = syntax_nodes + type_nodes;
        let mut limits = SyntaxCacheLimits {
            max_ast_nodes: n - 1,
            ..Default::default()
        };
        let mut cache = SyntaxCache::new(limits);
        assert!(compile(&source, &mut cache).is_empty(), "{text}");
        let bypassed = cache.stats();
        assert_eq!((bypassed.entries, bypassed.bypasses, bypassed.retained_ast_nodes), (0, 1, 0), "{text}");
        limits.max_ast_nodes = n;
        cache.set_limits(limits);
        assert!(compile(&source, &mut cache).is_empty());
        assert!(compile(&source, &mut cache).is_empty());
        let hit = cache.stats();
        assert_eq!((hit.entries, hit.hits, hit.retained_ast_nodes), (1, 1, n), "{text}");
        limits.max_ast_nodes = n - 1;
        cache.set_limits(limits);
        let evicted = cache.stats();
        assert_eq!((evicted.entries, evicted.evictions, evicted.retained_ast_nodes), (0, 1, 0), "{text}");
    }
}

#[test]
fn type_heavy_entries_evict_fifo_without_mutating_returned_programs() {
    let mut cache = SyntaxCache::new(SyntaxCacheLimits {
        max_ast_nodes: 8,
        ..Default::default()
    });
    let program_for = |source: &MemorySourceLoader, cache: &mut SyntaxCache| {
        modules::resolve(
            modules::load_with_syntax_cache("main.srp", source, ModuleLimits::default(), cache)
                .unwrap(),
        )
        .unwrap()
    };
    let first = loader("bind empty = [list: <list<integer>>]; print(1);");
    let second = loader("bind empty = [list: <list<string>>]; print(2);");
    // Each version has two statement nodes, two expression nodes and a
    // two-node list element type. Both cannot fit in an eight-node cache.
    let old = program_for(&first, &mut cache);
    assert_eq!(cache.stats().retained_ast_nodes, 6);
    let new = program_for(&second, &mut cache);
    let stats = cache.stats();
    assert_eq!(
        (stats.entries, stats.evictions, stats.retained_ast_nodes),
        (1, 1, 6)
    );
    assert_eq!(compile(&second, &mut cache), b"2\n");
    assert_eq!(cache.stats().hits, 1);
    assert_eq!(compile(&first, &mut cache), b"1\n");
    assert_eq!(cache.stats().evictions, 2);
    for (program, expected) in [(old, b"1\n"), (new, b"2\n")] {
        let mut output = Vec::new();
        program
            .execute(&mut output, &mut Vec::new(), Default::default())
            .unwrap();
        assert_eq!(&output, expected);
    }
}

#[test]
fn rejection_and_later_admission_preserve_rebased_generic_diagnostics() {
    let mut cache = SyntaxCache::new(SyntaxCacheLimits {
        max_ast_nodes: 1,
        ..Default::default()
    });
    let source_for = |prefix: &str| {
        let mut source = MemorySourceLoader::new();
        source
            .insert("main.srp", format!("{prefix}import \"lib.srp\" as lib;"))
            .unwrap();
        source
            .insert(
                "lib.srp",
                "// नमस्ते\r\npure funcra id<T>(item:T)->T {return item;}\r\n\
             funcra bad()->integer {return id::<string>(27);}",
            )
            .unwrap();
        source
    };
    for (which, prefix) in ["", "// new 🌍 prefix\r\n", "// longer नया prefix\r\n"]
        .into_iter()
        .enumerate()
    {
        if which == 1 {
            cache.set_limits(SyntaxCacheLimits::default());
        }
        let source = source_for(prefix);
        let cold =
            modules::compile_with_loader("main.srp", &source, ModuleLimits::default()).unwrap_err();
        let before = cache.stats();
        let graph = modules::load_with_syntax_cache(
            "main.srp",
            &source,
            ModuleLimits::default(),
            &mut cache,
        )
        .unwrap();
        let warm = modules::resolve(graph).unwrap_err();
        assert_eq!(warm.diagnostic, cold.diagnostic);
        assert_eq!(warm.render(), cold.render());
        assert_eq!(warm.render_compact(), cold.render_compact());
        let file = &warm.sources.files()[1];
        assert_eq!(file.name, "lib.srp");
        let location = warm.sources.locate_span(warm.diagnostic.span).unwrap();
        assert_eq!((location.source, location.start.line), (1, 3));
        let after = cache.stats();
        match which {
            0 => assert_eq!((after.entries, after.bypasses), (1, 1)),
            1 => assert_eq!(after.entries, 3),
            _ => assert_eq!(after.hits, before.hits + 1),
        }
    }
}
