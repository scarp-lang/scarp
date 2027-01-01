use scarp::{
    diagnostics::DiagnosticKind as Kind,
    modules::{
        self,
        cache::{
            CacheLimits, CacheStatus, CachedCompileOptions, CompilationCache, TokenCache,
            TokenCacheLimits,
        },
        symbols::IndexLimits,
        MemorySourceLoader, ModuleLimits, SourceLoadError, SourceLoader,
    },
    ExecutionOptions,
};

fn loader(files: &[(&str, &str)]) -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    for &(name, source) in files {
        loader.insert(name, source).unwrap();
    }
    loader
}

fn with_token_cache(
    loader: &dyn SourceLoader,
    tokens: &mut TokenCache,
) -> Result<modules::ModuleProgram, modules::ModuleDiagnostic> {
    modules::resolve(modules::load_with_token_cache(
        "main.srp",
        loader,
        ModuleLimits::default(),
        tokens,
    )?)
}

fn run(program: &modules::ModuleProgram) -> Vec<u8> {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    program
        .execute(&mut stdout, &mut stderr, ExecutionOptions::default())
        .unwrap();
    assert!(stderr.is_empty());
    stdout
}

#[test]
fn repeated_compilation_reuses_module_tokens_not_loader_or_parser_validation() {
    use std::cell::Cell;

    struct Counting<'a> {
        source: &'a MemorySourceLoader,
        loads: Cell<usize>,
        resolves: Cell<usize>,
    }
    impl SourceLoader for Counting<'_> {
        fn resolve(
            &self,
            importer: Option<&str>,
            specifier: &str,
        ) -> Result<String, SourceLoadError> {
            self.resolves.set(self.resolves.get() + 1);
            self.source.resolve(importer, specifier)
        }
        fn load(&self, identity: &str, bytes: usize) -> Result<String, SourceLoadError> {
            self.loads.set(self.loads.get() + 1);
            self.source.load(identity, bytes)
        }
    }

    let source = loader(&[
        ("main.srp", "import \"lib.srp\" as lib; print(lib.f());"),
        ("lib.srp", "pub pure funcra f()->integer { return 42; }"),
    ]);
    let observed = Counting {
        source: &source,
        loads: Cell::new(0),
        resolves: Cell::new(0),
    };
    let mut tokens = TokenCache::new(TokenCacheLimits::default());
    let first = with_token_cache(&observed, &mut tokens).unwrap();
    let next = with_token_cache(&observed, &mut tokens).unwrap();
    assert_eq!(run(&first), b"42\n");
    assert_eq!(run(&next), b"42\n");
    assert_eq!(observed.loads.get(), 4);
    assert_eq!(observed.resolves.get(), 4);
    let stat = tokens.stats();
    assert_eq!((stat.entries, stat.misses, stat.hits), (2, 2, 2));
    assert_eq!(stat.bypasses, 0);
    assert!(stat.retained_tokens > 2);
}

#[test]
fn changing_earlier_utf8_source_length_rebases_unchanged_imported_tokens_exactly() {
    let a = loader(&[
        (
            "main.srp",
            "import \"lib/café.srp\" as lib; print(lib.twice(2));",
        ),
        (
            "lib/café.srp",
            "pub pure funcra twice(n: integer)->integer {return n*2;}",
        ),
    ]);
    let b = loader(&[
        (
            "main.srp",
            "// नमस्ते 🌍 with longer CRLF\r\nimport \"lib/café.srp\" as lib; print(lib.twice(2));",
        ),
        (
            "lib/café.srp",
            "pub pure funcra twice(n: integer)->integer {return n*2;}",
        ),
    ]);

    let mut tokens = TokenCache::new(TokenCacheLimits::default());
    let original = with_token_cache(&a, &mut tokens).unwrap();
    let warm = with_token_cache(&b, &mut tokens).unwrap();
    let cold = modules::compile_with_loader("main.srp", &b, ModuleLimits::default()).unwrap();
    let stat = tokens.stats();
    assert_eq!(stat.hits, 1); // the unchanged imported source
    assert_eq!(stat.misses, 3); // first two files, then new entry content

    assert_eq!(
        warm.sources().files()[1].range(),
        cold.sources().files()[1].range()
    );
    assert_ne!(
        original.sources().files()[1].range(),
        cold.sources().files()[1].range()
    );
    assert_eq!(warm.imports(), cold.imports());
    assert_eq!(warm.constant_dependencies(), cold.constant_dependencies());
    assert_eq!(run(&warm), run(&cold));

    // Navigation uses absolute graph spans built from the newest source bases.
    let cached_index = modules::resolve_indexed(
        modules::load_with_token_cache("main.srp", &b, ModuleLimits::default(), &mut tokens)
            .unwrap(),
        IndexLimits::default(),
    )
    .unwrap();
    let cold_index = modules::compile_indexed_with_loader(
        "main.srp",
        &b,
        ModuleLimits::default(),
        IndexLimits::default(),
    )
    .unwrap();
    let (mut warm_json, mut cold_json) = (Vec::new(), Vec::new());
    cached_index
        .index()
        .write_references_json(&mut warm_json)
        .unwrap();
    cold_index
        .index()
        .write_references_json(&mut cold_json)
        .unwrap();
    assert_eq!(warm_json, cold_json);
}

#[test]
fn source_reorder_changes_discovery_ids_but_not_token_offsets() {
    let before = loader(&[
        (
            "main.srp",
            "import \"a.srp\" as a; import \"b.srp\" as b; print(a.value,b.value);",
        ),
        ("a.srp", "pub bind value=1;"),
        ("b.srp", "pub bind value=2;"),
    ]);
    let after = loader(&[
        (
            "main.srp",
            "import \"b.srp\" as b; import \"a.srp\" as a; print(a.value,b.value);",
        ),
        ("a.srp", "pub bind value=1;"),
        ("b.srp", "pub bind value=2;"),
    ]);
    let mut tokens = TokenCache::new(TokenCacheLimits::default());
    let _ = with_token_cache(&before, &mut tokens).unwrap();
    let warm = with_token_cache(&after, &mut tokens).unwrap();
    let cold = modules::compile_with_loader("main.srp", &after, ModuleLimits::default()).unwrap();
    assert_eq!(tokens.stats().hits, 2);
    assert_eq!(tokens.stats().misses, 4);
    assert_eq!(
        warm.sources()
            .files()
            .iter()
            .map(|file| file.name.as_str())
            .collect::<Vec<_>>(),
        ["main.srp", "b.srp", "a.srp"]
    );
    assert_eq!(warm.imports(), cold.imports());
    assert_eq!(run(&warm), b"1 2\n");
}

#[test]
fn cached_tokens_never_hide_parser_errors_or_lex_failures() {
    let invalid_parser = loader(&[
        ("main.srp", "import \"lib.srp\" as x; print(x.value);"),
        ("lib.srp", "pub bind value = ;"),
    ]);
    let mut tokens = TokenCache::new(TokenCacheLimits::default());
    let cold = modules::compile_with_loader("main.srp", &invalid_parser, ModuleLimits::default())
        .unwrap_err();
    for _ in 0..2 {
        let err = with_token_cache(&invalid_parser, &mut tokens).unwrap_err();
        assert_eq!(err.diagnostic, cold.diagnostic);
        assert_eq!(err.render(), cold.render());
    }
    assert_eq!(tokens.stats().hits, 2); // both files are re-parsed from cached tokens
    assert_eq!(tokens.stats().entries, 2); // parse failures can cache valid lexing

    let invalid_lexer = loader(&[
        ("main.srp", "import \"lib.srp\" as x; print(x.value);"),
        ("lib.srp", "pub bind value = \"unfinished"),
    ]);
    for _ in 0..2 {
        let err = with_token_cache(&invalid_lexer, &mut tokens).unwrap_err();
        assert_eq!(err.diagnostic.kind, Kind::UnterminatedString);
    }
    // Invalid lexical results are never stored or reused.
    assert_eq!(tokens.stats().entries, 2);
}

#[test]
fn changed_import_graph_and_module_limits_still_run_all_checks() {
    let good = loader(&[
        ("main.srp", "import \"lib.srp\" as l; print(l.value);"),
        ("lib.srp", "pub bind value=7;"),
    ]);
    let mut tokens = TokenCache::new(TokenCacheLimits::default());
    let graph =
        modules::load_with_token_cache("main.srp", &good, ModuleLimits::default(), &mut tokens)
            .unwrap();
    assert_eq!(graph.file_count(), 2);
    let result = modules::resolve(graph).unwrap();
    assert_eq!(run(&result), b"7\n");

    let forbidden = loader(&[
        ("main.srp", "import \"lib.srp\" as l; print(l.value);"),
        ("lib.srp", "bind value=7;"),
    ]);
    let error = with_token_cache(&forbidden, &mut tokens).unwrap_err();
    assert_eq!(error.diagnostic.kind, Kind::ModuleVisibility);

    let tight = ModuleLimits {
        max_imports: 0,
        ..ModuleLimits::default()
    };
    let err = modules::load_with_token_cache("main.srp", &good, tight, &mut tokens).unwrap_err();
    assert_eq!(err.diagnostic.kind, Kind::ModuleLimit);
    assert!(tokens.stats().hits >= 1);
}

#[test]
fn token_cache_budgets_fifo_and_clear_are_independent_of_semantic_cache() {
    let first = loader(&[("main.srp", "print(1);")]);
    let second = loader(&[("main.srp", "print(2);")]);
    let mut tokens = TokenCache::new(TokenCacheLimits {
        max_entries: 1,
        max_source_bytes: 1024,
        max_identity_bytes: 1024,
        max_tokens: 256,
    });
    with_token_cache(&first, &mut tokens).unwrap();
    with_token_cache(&first, &mut tokens).unwrap();
    assert_eq!(tokens.stats().hits, 1);
    with_token_cache(&second, &mut tokens).unwrap();
    assert_eq!((tokens.stats().entries, tokens.stats().evictions), (1, 1));
    with_token_cache(&first, &mut tokens).unwrap();
    assert_eq!((tokens.stats().misses, tokens.stats().evictions), (3, 2));
    tokens.clear();
    assert_eq!(tokens.stats().entries, 0);
    assert_eq!(tokens.stats().retained_source_bytes, 0);
    assert_eq!(tokens.stats().retained_identity_bytes, 0);
    assert_eq!(tokens.stats().retained_tokens, 0);
    assert_eq!(tokens.stats().evictions, 3);

    for limits in [
        TokenCacheLimits {
            max_entries: 0,
            ..TokenCacheLimits::default()
        },
        TokenCacheLimits {
            max_source_bytes: 1,
            ..TokenCacheLimits::default()
        },
        TokenCacheLimits {
            max_tokens: 1,
            ..TokenCacheLimits::default()
        },
        TokenCacheLimits {
            max_identity_bytes: 1,
            ..TokenCacheLimits::default()
        },
    ] {
        let mut bounded = TokenCache::new(limits);
        with_token_cache(&first, &mut bounded).unwrap();
        with_token_cache(&first, &mut bounded).unwrap();
        assert_eq!(bounded.stats().entries, 0);
        assert_eq!(bounded.stats().hits, 0);
        assert_eq!(bounded.stats().bypasses, 2);
    }
}

#[test]
fn token_cache_works_with_opt_in_whole_graph_semantic_reuse() {
    let source = loader(&[
        ("main.srp", "import \"lib.srp\" as lib; print(lib.f());"),
        ("lib.srp", "pub pure funcra f()->integer {return 9;}"),
    ]);
    let mut tokens = TokenCache::new(TokenCacheLimits::default());
    let mut semantics = CompilationCache::new(CacheLimits::default());
    let first = semantics
        .compile_with_token_cache(
            "main.srp",
            &source,
            CachedCompileOptions::new(&[1, 1]),
            &mut tokens,
        )
        .unwrap();
    let next = semantics
        .compile_with_token_cache(
            "main.srp",
            &source,
            CachedCompileOptions::new(&[1, 1]),
            &mut tokens,
        )
        .unwrap();
    assert_eq!(first.status, CacheStatus::Stored);
    assert_eq!(next.status, CacheStatus::Hit);
    assert_eq!(tokens.stats().hits, 2);
    assert_eq!(semantics.stats().hits, 1);
    assert_eq!(run(&next.program), b"9\n");
}

#[test]
fn reconfiguring_each_quota_trims_oldest_entries_and_preserves_ledgers() {
    let old = loader(&[("main.srp", "print(10);")]);
    let recent = loader(&[("main.srp", "print(20);")]);
    for field in 0..4 {
        let mut cache = TokenCache::new(Default::default());
        let saved = with_token_cache(&old, &mut cache).unwrap();
        with_token_cache(&recent, &mut cache).unwrap();
        with_token_cache(&old, &mut cache).unwrap(); // A hit must not promote the oldest entry.
        let stats = cache.stats();
        let mut limits = cache.limits();
        match field {
            0 => limits.max_entries = 1,
            1 => limits.max_source_bytes = stats.retained_source_bytes - 1,
            2 => limits.max_identity_bytes = stats.retained_identity_bytes - 1,
            _ => limits.max_tokens = stats.retained_tokens - 1,
        }
        cache.set_limits(limits);
        assert_eq!(cache.limits(), limits);
        let after = cache.stats();
        assert_eq!((after.entries, after.evictions), (1, stats.evictions + 1));
        assert_eq!(
            (after.hits, after.misses, after.bypasses),
            (stats.hits, stats.misses, stats.bypasses)
        );
        assert_eq!(
            run(&with_token_cache(&recent, &mut cache).unwrap()),
            b"20\n"
        );
        assert_eq!(cache.stats().hits, after.hits + 1);
        cache.set_limits(TokenCacheLimits {
            max_entries: 0,
            ..limits
        });
        assert_eq!(cache.stats().retained_tokens, 0);
        with_token_cache(&old, &mut cache).unwrap();
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(cache.stats().bypasses, after.bypasses + 1);
        cache.set_limits(Default::default());
        with_token_cache(&old, &mut cache).unwrap();
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(run(&saved), b"10\n");
    }
}

#[test]
fn shrinking_then_expanding_preserves_cold_results_for_renamed_and_deleted_modules() {
    let entry = "import \"café.srp\" as lib; print(lib.f());";
    let renamed = "import \"новый.srp\" as lib; print(lib.f());";
    let lib = "pub pure funcra f()->integer {return 42;}";
    let invalid = "// λ 🌍\r\npub pure funcra f()->integer {return missing;}";
    let mut cache = TokenCache::new(Default::default());
    for files in [
        vec![("main.srp", entry), ("café.srp", lib)],
        vec![("main.srp", entry)],
        vec![("main.srp", renamed), ("новый.srp", invalid)],
        vec![("main.srp", renamed), ("новый.srp", lib)],
    ] {
        let source = loader(&files);
        for limit in [1, 8] {
            cache.set_limits(TokenCacheLimits {
                max_entries: limit,
                ..Default::default()
            });
            let warm = with_token_cache(&source, &mut cache);
            let cold = modules::compile_with_loader("main.srp", &source, Default::default());
            match (warm, cold) {
                (Ok(warm), Ok(cold)) => assert_eq!(run(&warm), run(&cold)),
                (Err(warm), Err(cold)) => assert_eq!(warm.render(), cold.render()),
                _ => panic!("cold and warm validation disagreed"),
            }
        }
    }
}

#[test]
fn borrowed_tokens_keep_precise_child_diagnostics_for_two_absolute_bases() {
    for (invalid, lexically_valid) in [
        (
            "pub pure funcra broken(n: integer)->integer { return n + ; }",
            true,
        ),
        ("pub pure funcra broken()->string { return \"😀", false),
        ("import \"x.srp\" as a; import \"y.srp\" as a;", true),
    ] {
        let mut tokens = TokenCache::new(TokenCacheLimits::default());
        let mut previous_span = None;
        for prefix in ["", "// λ😀 with CRLF\r\n// much longer entry prefix\n"] {
            let root = format!("{prefix}import \"bad.srp\" as bad; print(1);");
            let source = loader(&[("main.srp", &root), ("bad.srp", invalid)]);
            let expected = modules::load("main.srp", &source, ModuleLimits::default()).unwrap_err();
            let cached = modules::load_with_token_cache(
                "main.srp",
                &source,
                ModuleLimits::default(),
                &mut tokens,
            )
            .unwrap_err();
            assert_eq!(cached.diagnostic, expected.diagnostic);
            assert_eq!(cached.render(), expected.render());
            let location = cached.sources.locate_span(cached.diagnostic.span).unwrap();
            assert_eq!(location.source, 1);
            if let Some(previous) = previous_span {
                assert_ne!(previous, cached.diagnostic.span);
            }
            previous_span = Some(cached.diagnostic.span);
        }
        let stats = tokens.stats();
        assert_eq!(stats.hits, u64::from(lexically_valid));
        assert_eq!(stats.entries, 2 + usize::from(lexically_valid));
    }
}

#[test]
fn borrowed_token_relocation_preserves_nested_symbol_spans_and_syntax_hits() {
    use scarp::modules::cache::{SyntaxCache, SyntaxCacheLimits};
    let child = "pub pure funcra identity<T>(value: T) -> T { return value; }\n\
                 pub pure funcra twice(label: integer) -> integer {\n\
                     bind (left,right) = (identity::<integer>(value: label),identity::<integer>(value: label));\n\
                     return left + right;\n\
                 }";
    let mut tokens = TokenCache::new(TokenCacheLimits::default());
    let mut syntax = SyntaxCache::new(SyntaxCacheLimits::default());
    for (step, prefix) in [
        "",
        "// français😀\r\n",
        "// a larger edit across lines\r\n\r\n",
    ]
    .into_iter()
    .enumerate()
    {
        let root = format!("{prefix}import \"lib.srp\" as lib; print(lib.twice(label: 10));");
        let source = loader(&[("main.srp", &root), ("lib.srp", child)]);
        let limits = ModuleLimits::default();
        let index_limits = IndexLimits::default();
        let cold = modules::compile_indexed_with_loader("main.srp", &source, limits, index_limits)
            .unwrap();
        let token = modules::resolve_indexed(
            modules::load_with_token_cache("main.srp", &source, limits, &mut tokens).unwrap(),
            index_limits,
        )
        .unwrap();
        let both = modules::resolve_indexed(
            modules::load_with_frontend_caches(
                "main.srp",
                &source,
                limits,
                &mut tokens,
                &mut syntax,
            )
            .unwrap(),
            index_limits,
        )
        .unwrap();
        let json = |result: &modules::symbols::IndexedProgram| {
            let mut out = Vec::new();
            result.index().write_references_json(&mut out).unwrap();
            out
        };
        assert_eq!(json(&cold), json(&token), "token result at edit {step}");
        assert_eq!(json(&cold), json(&both), "AST result at edit {step}");
        assert_eq!(cold.program().imports(), token.program().imports());
        assert_eq!(run(both.program()), b"20\n");
    }
    assert_eq!(syntax.stats().hits, 2);
    assert!(tokens.stats().hits >= 3);
}
