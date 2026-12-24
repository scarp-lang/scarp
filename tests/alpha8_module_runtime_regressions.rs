use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as Kind, Span},
    modules::{self, cache, MemorySourceLoader, ModuleDiagnostic, ModuleLimits, SourceLoader},
    value::Value,
    ExecutionOptions, RunError,
};
use std::{
    cell::Cell,
    fs,
    mem::size_of,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

fn memory(files: &[(&str, &str)]) -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    for &(path, source) in files {
        loader.insert(path, source).unwrap();
    }
    loader
}

fn limits(depth: usize) -> ModuleLimits {
    ModuleLimits {
        max_depth: depth,
        ..ModuleLimits::default()
    }
}

fn diagnostic_site<'a>(error: &'a ModuleDiagnostic, span: Span) -> (&'a str, &'a str) {
    let site = error.sources.locate_span(span).expect("valid source span");
    let file = &error.sources.files()[site.source].name;
    let source = error.sources.source(site.source).unwrap();
    (file, &source[site.span.start..site.span.end])
}

fn import_sites(error: &ModuleDiagnostic) -> Vec<(&str, &str)> {
    error
        .diagnostic
        .related
        .iter()
        .filter(|note| note.message == "imported from here")
        .map(|note| diagnostic_site(error, note.span))
        .collect()
}

fn diamond(entry: &str) -> MemorySourceLoader {
    memory(&[
        ("main.srp", entry),
        ("shared.srp", "import \"leaf.srp\" as leaf;"),
        ("leaf.srp", ""),
        ("deep.srp", "import \"branch.srp\" as branch;"),
        ("branch.srp", "import \"shared.srp\" as shared;"),
    ])
}

const DIAMOND: &str = "import \"shared.srp\" as short; import \"deep.srp\" as long;";

#[test]
fn a_cached_diamond_reports_the_actual_over_depth_route() {
    let loader = diamond(DIAMOND);
    let error = modules::load("main.srp", &loader, limits(3)).unwrap_err();
    assert_eq!(error.diagnostic.kind, Kind::ModuleLimit);
    assert_eq!(
        diagnostic_site(&error, error.diagnostic.span),
        ("shared.srp", "\"leaf.srp\"")
    );
    assert_eq!(
        import_sites(&error),
        [
            ("branch.srp", "\"shared.srp\""),
            ("deep.srp", "\"branch.srp\""),
            ("main.srp", "\"deep.srp\""),
        ],
    );
}

#[test]
fn a_cold_deep_route_reports_every_importer() {
    let loader = diamond("import \"deep.srp\" as long; import \"shared.srp\" as short;");
    let error = modules::load("main.srp", &loader, limits(3)).unwrap_err();
    assert_eq!(
        diagnostic_site(&error, error.diagnostic.span),
        ("shared.srp", "\"leaf.srp\"")
    );
    assert_eq!(import_sites(&error).len(), 3);
    assert!(error.render().contains("main.srp:1:"));
}

#[test]
fn equivalent_over_depth_paths_use_declaration_order() {
    let loader = memory(&[
        (
            "main.srp",
            "import \"shared.srp\" as short;\nimport \"z.srp\" as first;\nimport \"a.srp\" as second;",
        ),
        ("shared.srp", "import \"leaf.srp\" as leaf;"),
        ("leaf.srp", ""),
        ("z.srp", "import \"shared.srp\" as shared;"),
        ("a.srp", "import \"shared.srp\" as shared;"),
    ]);
    let error = modules::load("main.srp", &loader, limits(2)).unwrap_err();
    assert_eq!(
        import_sites(&error),
        [("z.srp", "\"shared.srp\""), ("main.srp", "\"z.srp\"")]
    );
}

#[test]
fn a_zero_depth_limit_blames_the_first_import_without_ancestry() {
    let loader = memory(&[("main.srp", "import \"lib.srp\" as lib;"), ("lib.srp", "")]);
    let error = modules::load("main.srp", &loader, limits(0)).unwrap_err();
    assert_eq!(
        diagnostic_site(&error, error.diagnostic.span),
        ("main.srp", "\"lib.srp\"")
    );
    assert!(error.diagnostic.related.is_empty());
}

#[test]
fn longest_path_exact_boundary_accepts_a_cached_diamond() {
    let loader = diamond(DIAMOND);
    let graph = modules::load("main.srp", &loader, limits(4)).unwrap();
    assert_eq!(graph.file_count(), 5);
}

#[test]
fn hot_ast_cache_rebases_the_ancestry_after_entry_text_changes() {
    let mut loader = diamond(DIAMOND);
    let mut syntax = cache::SyntaxCache::new(Default::default());
    modules::load_with_syntax_cache("main.srp", &loader, limits(4), &mut syntax).unwrap();
    let shifted = format!("// café 🌍\r\n\n{DIAMOND}");
    loader.set_document("main.srp", shifted, 2).unwrap();
    let error =
        modules::load_with_syntax_cache("main.srp", &loader, limits(3), &mut syntax).unwrap_err();
    assert!(syntax.stats().hits >= 4);
    let last = error.diagnostic.related.last().unwrap();
    assert_eq!(
        diagnostic_site(&error, last.span),
        ("main.srp", "\"deep.srp\"")
    );
    assert_eq!(error.sources.locate_span(last.span).unwrap().start.line, 3);
}

#[test]
fn cycle_diagnostics_still_exclude_the_noncycle_prefix() {
    let loader = memory(&[
        ("main.srp", "import \"a.srp\" as a;"),
        ("a.srp", "import \"b.srp\" as b;"),
        ("b.srp", "import \"a.srp\" as a;"),
    ]);
    let error = modules::load("main.srp", &loader, ModuleLimits::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, Kind::ModuleCycle);
    assert_eq!(error.diagnostic.related.len(), 1);
    assert_eq!(
        diagnostic_site(&error, error.diagnostic.related[0].span).0,
        "a.srp"
    );
    assert!(!error.render().contains("imported from here"));
}

fn mapped_error(span: impl FnOnce(Span, Span) -> Span) -> ModuleDiagnostic {
    let loader = memory(&[
        ("main.srp", "import \"lib.srp\" as lib;"),
        ("lib.srp", "// café 🌍\r\npub bind answer = 7;"),
    ]);
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let sources = program.sources().clone();
    let first = sources.files()[0].range();
    let second = sources.files()[1].range();
    let span = span(
        Span::new(first.start, first.end),
        Span::new(second.start, second.end),
    );
    ModuleDiagnostic {
        diagnostic: Diagnostic::new(Kind::ModuleLimit, span, "location check"),
        sources,
    }
}

fn json(error: &ModuleDiagnostic) -> String {
    let mut bytes = Vec::new();
    error.write_json(&mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

fn assert_unlocated(error: ModuleDiagnostic) {
    assert!(error.sources.locate_span(error.diagnostic.span).is_none());
    assert!(json(&error).contains("\"primary\":null"));
    assert!(!error.render().contains("lib.srp:"));
    assert!(!error.render().contains("pub bind answer"));
}

#[test]
fn text_and_json_reject_a_cross_file_span() {
    assert_unlocated(mapped_error(|first, second| {
        Span::new(first.end, second.start + 1)
    }));
}

#[test]
fn text_and_json_reject_reversed_spans() {
    assert_unlocated(mapped_error(|_, second| {
        Span::new(second.start + 1, second.start)
    }));
}

#[test]
fn text_and_json_reject_mid_utf8_codepoint_spans() {
    // Slash, slash, space, c, a, f, then the two UTF-8 bytes of é.
    assert_unlocated(mapped_error(|_, second| {
        Span::new(second.start + 7, second.start + 8)
    }));
}

#[test]
fn text_and_json_reject_out_of_range_spans() {
    assert_unlocated(mapped_error(|_, second| {
        Span::new(second.end + 1, second.end + 1)
    }));
}

#[test]
fn text_and_json_keep_a_legitimate_file_local_eof_location() {
    let error = mapped_error(|_, second| Span::new(second.end, second.end));
    let site = error.sources.locate_span(error.diagnostic.span).unwrap();
    assert_eq!(site.start, site.end);
    assert_eq!(site.start.line, 2);
    assert!(error
        .render()
        .contains(&format!("lib.srp:2:{}", site.start.column)));
    let body = json(&error);
    assert!(body.contains("\"primary\":{\"path\":\"lib.srp\""));
    assert!(body.contains(&format!("\"span\":[{},{}]", site.span.start, site.span.end)));
}

fn collision(source: &str) -> ModuleDiagnostic {
    let loader = memory(&[("main.srp", source)]);
    let error = modules::load("main.srp", &loader, ModuleLimits::default()).unwrap_err();
    // The missing file must not be reported before the collision is known.
    assert_eq!(error.diagnostic.kind, Kind::DuplicateBinding);
    assert_eq!(
        diagnostic_site(&error, error.diagnostic.span),
        ("main.srp", "lib")
    );
    let [note] = error.diagnostic.related.as_slice() else {
        panic!("expected one precise conflicting binding");
    };
    assert_eq!(diagnostic_site(&error, note.span), ("main.srp", "lib"));
    error
}

#[test]
fn file_level_tuple_binding_cannot_collide_with_an_alias() {
    let error = collision("import \"missing.srp\" as lib;\nbind (value, lib) = (1, 2);");
    assert_eq!(
        error
            .sources
            .locate_span(error.diagnostic.related[0].span)
            .unwrap()
            .start
            .line,
        2
    );
}

#[test]
fn file_level_array_binding_before_the_import_still_collides() {
    let error = collision("bind [lib] = [array: 1];\nimport \"missing.srp\" as lib;");
    assert!(error.diagnostic.related[0].span.start < error.diagnostic.span.start);
}

#[test]
fn file_level_renamed_record_leaf_is_the_conflicting_symbol() {
    let error = collision(
        "import \"missing.srp\" as lib;\nrecord Item { field: integer }\n\
         bind {field: lib} = new Item { field: 1 };",
    );
    assert_eq!(
        error
            .sources
            .locate_span(error.diagnostic.related[0].span)
            .unwrap()
            .start
            .line,
        3
    );
}

#[test]
fn nested_pattern_leaf_in_a_file_level_declaration_collides() {
    collision("import \"missing.srp\" as lib;\nbind ((_, lib), _) = ((1, 2), 3);");
}

#[test]
fn field_labels_and_discards_do_not_create_bindings() {
    let loader = memory(&[
        (
            "main.srp",
            "import \"lib.srp\" as lib; record Item { lib: integer } \
             bind {lib: _} = new Item { lib: 1 }; print(lib.answer);",
        ),
        ("lib.srp", "pub bind answer = 42;"),
    ]);
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, Default::default())
        .unwrap();
    assert_eq!(out, b"42\n");
    assert!(err.is_empty());
}

#[test]
fn nested_scope_destructuring_preserves_qualified_module_access() {
    let loader = memory(&[
        (
            "main.srp",
            "import \"lib.srp\" as lib; if true { bind [lib] = [array: 1]; \
             print(lib, lib.answer); }",
        ),
        ("lib.srp", "pub bind answer = 42;"),
    ]);
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, Default::default())
        .unwrap();
    assert_eq!(out, b"1 42\n");
}

#[test]
fn warm_cache_still_checks_import_alias_collisions_before_following_imports() {
    struct CountingLoader {
        inner: MemorySourceLoader,
        imports: Cell<usize>,
    }
    impl SourceLoader for CountingLoader {
        fn resolve(
            &self,
            from: Option<&str>,
            specifier: &str,
        ) -> Result<String, modules::SourceLoadError> {
            if from.is_some() {
                self.imports.set(self.imports.get() + 1);
            }
            self.inner.resolve(from, specifier)
        }
        fn load(&self, id: &str, max_bytes: usize) -> Result<String, modules::SourceLoadError> {
            self.inner.load(id, max_bytes)
        }
    }

    let loader = CountingLoader {
        inner: memory(&[(
            "main.srp",
            "import \"lib.srp\" as lib; bind (lib, _) = (1, 2);",
        )]),
        imports: Cell::new(0),
    };
    let mut syntax = cache::SyntaxCache::new(Default::default());
    for _ in 0..2 {
        let err = modules::load_with_syntax_cache(
            "main.srp",
            &loader,
            ModuleLimits::default(),
            &mut syntax,
        )
        .unwrap_err();
        assert_eq!(err.diagnostic.kind, Kind::DuplicateBinding);
    }
    assert_eq!(syntax.stats().hits, 1);
    assert_eq!(loader.imports.get(), 0);
}

fn capture(source: &str, exact: usize, expected_out: &[u8], expected_err: &[u8]) {
    let options = |max_capture_bytes| ExecutionOptions {
        max_capture_bytes,
        ..ExecutionOptions::default()
    };
    scarp::check_with_options(source, options(exact)).unwrap();
    let rejected = scarp::check_with_options(source, options(exact - 1)).unwrap_err();
    assert_eq!(rejected.kind, Kind::CaptureLimit, "{source}: {rejected}");
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_io_and_options(source, &mut out, &mut err, options(exact)).unwrap();
    assert_eq!(out, expected_out);
    assert_eq!(err, expected_err);
    out.clear();
    err.clear();
    let rejected =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options(exact - 1)).unwrap_err();
    assert!(matches!(rejected, RunError::Diagnostic(diag) if diag.kind == Kind::CaptureLimit));
    assert!(out.is_empty() && err.is_empty());
}

const VALUE: usize = size_of::<Value>();
const EVENT_ARGUMENT: usize = 64;

#[test]
fn direct_list_snapshot_charges_slots_and_elements() {
    capture(
        "print([list: 1, 2]);",
        EVENT_ARGUMENT + 10 + 2 * (8 + VALUE),
        b"[list: 1, 2]\n",
        b"",
    );
}

#[test]
fn empty_typed_list_charges_retained_type_display() {
    capture(
        "write([list: <integer>]);",
        EVENT_ARGUMENT + 17,
        b"[list: <integer>]",
        b"",
    );
}

#[test]
fn direct_map_snapshot_charges_both_keys_and_values() {
    let capture_bytes = "map<integer, integer>".len() + 8 + 16 + size_of::<(Value, Value)>();
    capture(
        "print([map: 5: 9]);",
        EVENT_ARGUMENT + capture_bytes,
        b"[map: 5: 9]\n",
        b"",
    );
}

#[test]
fn map_with_decimal_payload_charges_nested_decimal_on_stderr() {
    let capture_bytes = "map<integer, decimal>".len() + 8 + 8 + 48 + size_of::<(Value, Value)>();
    capture(
        "eprint([map: 5: 42d]);",
        EVENT_ARGUMENT + capture_bytes,
        b"",
        b"[map: 5: 42]\n",
    );
}

#[test]
fn tuple_with_decimal_charges_nested_decimal_payload() {
    capture(
        "print((42d, 2));",
        EVENT_ARGUMENT + 16 + 48 + 8 + 2 * VALUE,
        b"(42, 2)\n",
        b"",
    );
}

#[test]
fn nested_string_escaping_keeps_its_conservative_charge() {
    capture(
        r#"print(("x", 2));"#,
        EVENT_ARGUMENT + 16 + (6 + 2) + 8 + 2 * VALUE,
        b"(\"x\", 2)\n",
        b"",
    );
}

#[test]
fn direct_decimal_capture_boundary_is_unchanged() {
    capture("write(42d);", EVENT_ARGUMENT + 48, b"42", b"");
}

#[test]
fn direct_string_capture_boundary_is_unchanged() {
    capture(
        "write(\"café\");",
        EVENT_ARGUMENT + "café".len(),
        "café".as_bytes(),
        b"",
    );
}

#[test]
fn flush_keeps_its_existing_single_event_capture_boundary() {
    capture("flush_stderr();", EVENT_ARGUMENT, b"", b"");
}

static TEST_ID: AtomicUsize = AtomicUsize::new(0);

struct Project(PathBuf);

impl Project {
    fn new(legacy: bool) -> Self {
        let root = std::env::temp_dir().join(format!(
            "scarp-alpha8-café-{}-{}",
            std::process::id(),
            TEST_ID.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir_all(&root).unwrap();
        let project = Self(root);
        if legacy {
            project.file(
                "Scarp.project",
                "scarp-project: 1\nname: fixture\nentry: src/nested/main.srp\n",
            );
        } else {
            project.file(
                "scarp.project",
                "project \"fixture\" { version: \"0.1.0\" entry: \"src/nested/main.srp\" type: \"application\" dependencies {} }\n",
            );
        }
        project.file(
            "src/nested/main.srp",
            "import \"../../shared/module.srp\" as lib; print(lib.twice(21));",
        );
        project.file(
            "shared/module.srp",
            "import \"../math/unit.srp\" as unit; pub pure funcra twice(n: integer) -> integer { return unit.double(n); }",
        );
        project.file(
            "math/unit.srp",
            "pub pure funcra double(n: integer) -> integer { return n * 2; }",
        );
        project
    }

    fn file(&self, path: &str, source: &str) {
        let file = self.0.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, source).unwrap();
    }

    fn cli(&self, args: &[&str], target: Option<&Path>) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_scarp"));
        command.current_dir(&self.0).args(args);
        if let Some(path) = target {
            command.arg(path);
        }
        command.output().unwrap()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assert_project_output(output: Output) {
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"42\n");
    assert!(output.stderr.is_empty());
}

#[test]
fn modern_project_run_uses_manifest_root_for_multihop_sibling_imports() {
    let project = Project::new(false);
    assert_project_output(project.cli(&["run"], Some(&project.0)));
}

#[test]
fn legacy_project_launch_uses_the_same_module_root() {
    let project = Project::new(true);
    assert_project_output(project.cli(&["launch"], Some(&project.0)));
}

#[test]
fn targetless_exec_uses_the_current_manifest_root() {
    let project = Project::new(false);
    assert_project_output(project.cli(&["exec"], None));
}

#[test]
fn project_verify_resolves_sibling_modules_without_executing() {
    let project = Project::new(false);
    project.file(
        "src/nested/main.srp",
        "import \"../../shared/module.srp\" as lib; print(lib.twice(21) / 0);",
    );
    let output = project.cli(&["verify"], Some(&project.0));
    assert!(output.status.success(), "{output:?}");
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
}

#[test]
fn project_inspection_json_lists_the_complete_sibling_graph() {
    let project = Project::new(false);
    let output = project.cli(&["inspect", "modules", "--json"], Some(&project.0));
    assert!(output.status.success(), "{output:?}");
    let output = String::from_utf8(output.stdout).unwrap();
    assert!(output.contains("\"schema_version\":1"));
    for name in ["main.srp", "module.srp", "unit.srp"] {
        assert!(output.contains(name), "{output}");
    }
}

#[test]
fn standalone_entry_still_uses_its_own_parent() {
    let project = Project::new(false);
    let entry = project.0.join("src/nested/main.srp");
    let output = project.cli(&["exec", "--diagnostic-format=json"], Some(&entry));
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty());
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains("escapes the trusted source root"), "{error}");
}

#[test]
fn project_import_diagnostic_preserves_entry_and_sibling_provenance() {
    let project = Project::new(false);
    project.file("math/unit.srp", "// café\npub bind broken = ;");
    let output = project.cli(&["verify", "--diagnostic-format=json"], Some(&project.0));
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty());
    let text = String::from_utf8(output.stderr).unwrap();
    let (primary, related) = text.split_once("\"related\":").unwrap();
    assert!(primary.contains("unit.srp"), "{primary}");
    assert!(
        related.contains("main.srp") && related.contains("module.srp"),
        "{related}"
    );
}
