use scarp::{
    diagnostics::DiagnosticKind as Kind,
    modules::{self, cache::SyntaxCache, MemorySourceLoader, ModuleDiagnostic},
};

fn loader(entry: &str, library: &str) -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", entry).unwrap();
    loader.insert("lib.srp", library).unwrap();
    loader
}

fn failure(entry: &str, library: &str) -> ModuleDiagnostic {
    modules::compile_with_loader("main.srp", &loader(entry, library), Default::default())
        .unwrap_err()
}

#[test]
fn nominal_and_value_alias_repairs_share_the_same_bounded_policy() {
    let library = "pub record Item { count: integer } pub bind value = 12;";
    let nominal = failure(
        r#"import "lib.srp" as math; bind x: record mat.Item = new math.Item {count: 4};"#,
        library,
    );
    let value = failure(r#"import "lib.srp" as math; print(mat.value);"#, library);
    assert_eq!(nominal.diagnostic.kind, Kind::ModuleSymbol);
    assert_eq!(value.diagnostic.kind, Kind::ModuleSymbol);
    assert_eq!(nominal.diagnostic.message, value.diagnostic.message);
    assert_eq!(nominal.diagnostic.help, value.diagnostic.help);
    assert!(nominal
        .diagnostic
        .help
        .as_deref()
        .unwrap()
        .contains(r#"module alias "math""#));
    assert!(nominal.diagnostic.related.is_empty());
}

#[test]
fn qualified_nominal_spelling_repair_uses_only_visible_same_kind_names() {
    let entry = r#"import "lib.srp" as math;
        bind x: record math.Cist = new math.Cast {count: 4};"#;
    for lib in [
        r#"pub record Cost { count: integer }
           pub record Cast { count: integer }
           record Cit { count: integer }
           pub variant Cis { Empty }"#,
        r#"pub variant Cis { Empty }
           record Cit { count: integer }
           pub record Cast { count: integer }
           pub record Cost { count: integer }"#,
    ] {
        let error = failure(entry, lib);
        assert_eq!(error.diagnostic.kind, Kind::RecordDefinition);
        assert!(error
            .diagnostic
            .help
            .unwrap()
            .contains("did you mean math.Cast"));
        assert!(error.diagnostic.related.is_empty());
    }
    let error = failure(
        r#"import "lib.srp" as math; bind x = new math.Chose::Empty();"#,
        r#"pub variant Choice { Empty }
           pub record Chose { count: integer }
           variant Chosse { Empty }"#,
    );
    assert_eq!(error.diagnostic.kind, Kind::VariantDefinition);
    // An exact visible declaration of another kind wins over a guess.
    assert_eq!(error.diagnostic.related.len(), 1);
    assert!(error.diagnostic.related[0]
        .message
        .contains("record, not a variant"));
}

#[test]
fn visible_wrong_kind_points_to_the_real_utf8_declaration_in_cached_graphs() {
    let library = "// नमस्ते
pub variant Choice { Empty }
pub record Item { count: integer }
";
    let entry = r#"import "lib.srp" as math;
        bind x: record math.Choice = new math.Item {count: 4};"#;
    let loader = loader(entry, library);
    let mut syntax = SyntaxCache::new(Default::default());
    let cold = failure(entry, library);
    for _ in 0..2 {
        let graph =
            modules::load_with_syntax_cache("main.srp", &loader, Default::default(), &mut syntax)
                .unwrap();
        let error = modules::resolve(graph).unwrap_err();
        assert_eq!(error.diagnostic, cold.diagnostic);
        let note = &error.diagnostic.related[0];
        assert!(note.message.contains("variant, not a record"));
        let loc = error.sources.locate_span(note.span).unwrap();
        assert_eq!(error.sources.files()[loc.source].name, "lib.srp");
        assert_eq!(loc.start.line, 2);
        assert_eq!(&library[loc.span.start..loc.span.end], "Choice");
    }
    assert_eq!(syntax.stats().hits, 2);
}

#[test]
fn private_nominal_names_are_not_advertised_from_inaccessible_contexts() {
    let library = "record Hidden { count: integer } variant Secret { Empty }";
    for name in ["Hiddenx", "Secret", "Secrex"] {
        let entry = format!(
            r#"import "lib.srp" as math; bind x: record math.{name} = new math.Hiddenx {{count: 4}};"#
        );
        let error = failure(&entry, library);
        assert_eq!(error.diagnostic.kind, Kind::RecordDefinition);
        assert!(error.diagnostic.related.is_empty());
        let help = error.diagnostic.help.unwrap();
        assert!(help.contains("public record declarations"));
        assert!(!help.contains("did you mean"));
    }

    let entry = r#"import "lib.srp" as math;"#;
    for (visibility, expects_hint) in [("pub ", false), ("", true)] {
        let library = format!(
            r#"record Hidden {{ count: integer }}
               {visibility}pure funcra take(x: record Hiddeb) -> integer {{ return 0; }}"#
        );
        let error = failure(entry, &library);
        let help = error.diagnostic.help.unwrap();
        assert_eq!(help.contains("did you mean Hidden"), expects_hint);
    }
}

#[test]
fn variant_constructor_repairs_exclude_the_wrong_nominal_family() {
    let error = failure(
        r#"import "lib.srp" as math; bind v = new math.Chocie::Empty();"#,
        r#"pub variant Choice { Empty }
           pub record ChocieX { count: integer }
           variant ChocieY { Empty }"#,
    );
    assert_eq!(error.diagnostic.kind, Kind::VariantDefinition);
    assert!(error
        .diagnostic
        .help
        .unwrap()
        .contains("did you mean math.Choice"));
    assert!(error.diagnostic.related.is_empty());
}
