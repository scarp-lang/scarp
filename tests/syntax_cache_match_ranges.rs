use scarp::{
    diagnostics::DiagnosticKind,
    modules::{
        self,
        cache::{SyntaxCache, SyntaxCacheLimits},
        MemorySourceLoader, ModuleDiagnostic, ModuleLimits,
    },
};

const IMPORT: &str = "import \"side.srp\" as side; import \"lib.srp\" as lib;";

fn loader(main: &str, side: &str, library: &str) -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", main).unwrap();
    loader.insert("side.srp", side).unwrap();
    loader.insert("lib.srp", library).unwrap();
    loader
}

fn cached_error(source: &MemorySourceLoader, cache: &mut SyntaxCache) -> ModuleDiagnostic {
    modules::resolve(
        modules::load_with_syntax_cache("main.srp", source, ModuleLimits::default(), cache)
            .unwrap(),
    )
    .unwrap_err()
}

#[test]
fn cached_range_endpoints_remap_both_primary_and_related_diagnostics() {
    for (subject, range, primary, related, kind) in [
        (
            "to_u8(0)",
            "-1 through 1",
            "-1",
            None,
            DiagnosticKind::InvalidInteger,
        ),
        (
            "to_i8(0)",
            "-1 through 128",
            "128",
            None,
            DiagnosticKind::InvalidInteger,
        ),
        (
            "0",
            "4 through -2",
            "-2",
            Some("4"),
            DiagnosticKind::MatchCoverage,
        ),
        (
            "0.0d",
            "1.0d through -2.0d",
            "-2.0d",
            Some("1.0d"),
            DiagnosticKind::MatchCoverage,
        ),
    ] {
        let library = format!(
            "// नमस्ते\r\nfuncra classify() -> integer {{\r\n  match on {subject} {{\r\n    case {range} {{ return 1; }}\r\n    case _ {{ return 0; }}\r\n  }}\r\n}}",
        );
        let mut cache = SyntaxCache::new(SyntaxCacheLimits::default());
        let versions = [
            (IMPORT.to_string(), "// original side\n".to_string()),
            (
                format!("// 👋 नमस्ते\r\n{IMPORT}"),
                "// 🌍 revised side\r\n".repeat(18),
            ),
            (
                "import \"lib.srp\" as lib; import \"side.srp\" as side;".to_string(),
                "// 🌍 revised side\r\n".repeat(18),
            ),
        ];
        let mut old_base = None;
        for (version, (main, side)) in versions.iter().enumerate() {
            let source = loader(main, side, &library);
            let cold = modules::compile_with_loader("main.srp", &source, ModuleLimits::default())
                .unwrap_err();
            let previous_hits = cache.stats().hits;
            let warm = cached_error(&source, &mut cache);
            if version > 0 {
                assert!(
                    cache.stats().hits > previous_hits,
                    "must hit the retained library AST"
                );
            }
            let source_id = cold
                .sources
                .files()
                .iter()
                .position(|f| f.name == "lib.srp")
                .unwrap();
            let current_base = cold.sources.files()[source_id].range().start;
            assert_ne!(
                old_base,
                Some(current_base),
                "test must actually move the library"
            );
            old_base = Some(current_base);
            assert_eq!(cold.diagnostic.kind, kind, "{range}");
            assert_eq!(warm.diagnostic, cold.diagnostic, "{version}: {range}");
            assert_eq!(warm.render(), cold.render(), "{version}: {range}");
            assert_eq!(
                warm.render_compact(),
                cold.render_compact(),
                "{version}: {range}"
            );
            let check = |span, text: &str| {
                let location = warm
                    .sources
                    .locate_span(span)
                    .expect("valid UTF-8 source position");
                assert_eq!(location.source, source_id);
                assert_eq!(location.start.line, 4);
                assert_eq!(&library[location.span.start..location.span.end], text);
            };
            check(warm.diagnostic.span, primary);
            match related {
                Some(text) => {
                    assert_eq!(warm.diagnostic.related.len(), 1);
                    check(warm.diagnostic.related[0].span, text);
                }
                None => assert!(warm.diagnostic.related.is_empty()),
            }
        }
    }
}
