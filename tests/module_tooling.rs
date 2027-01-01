use scarp::{
    diagnostics::{DiagnosticKind as Kind, Span},
    modules::{self, MemorySourceLoader, ModuleLimits, SourceLoadError, SourceLoader},
};
use std::cell::RefCell;

fn loader(files: &[(&str, &str)]) -> MemorySourceLoader {
    let mut loader = MemorySourceLoader::new();
    for (path, source) in files {
        loader.insert(path, *source).unwrap();
    }
    loader
}

fn compile(files: &[(&str, &str)]) -> modules::ModuleProgram {
    modules::compile_with_loader("main.srp", &loader(files), ModuleLimits::default()).unwrap()
}

#[test]
fn import_metadata_has_exact_owning_file_and_utf8_crlf_locations() {
    let source = "// नमस्ते 🌍\r\n import \"lib/café.srp\" as math;\r\nprint(math.value);";
    let program = compile(&[("main.srp", source), ("lib/café.srp", "pub bind value=3;")]);
    let import = &program.imports()[0];
    assert_eq!((import.source, import.target), (0, 1));
    assert_eq!((&*import.alias, &*import.path), ("math", "lib/café.srp"));
    for (span, expected) in [
        (import.span, "import \"lib/café.srp\" as math;"),
        (import.path_span, "\"lib/café.srp\""),
        (import.alias_span, "math"),
    ] {
        let at = program.sources().locate_span(span).unwrap();
        assert_eq!(at.source, 0);
        assert_eq!(&source[at.span.start..at.span.end], expected);
    }
    let at = program.sources().locate_span(import.path_span).unwrap();
    assert_eq!((at.start.line, at.start.column), (2, 9));
}

#[test]
fn source_location_queries_validate_membership_boundaries_and_eof() {
    let program = compile(&[
        ("main.srp", "// café\nimport \"empty.srp\" as empty;"),
        ("empty.srp", ""),
    ]);
    let sources = program.sources();
    for (id, file) in sources.files().iter().enumerate() {
        let eof = file.range().end;
        let at = sources.locate_span(Span::new(eof, eof)).unwrap();
        assert_eq!(at.source, id);
        assert_eq!(at.span.start, sources.source(id).unwrap().len());
    }
    let first = sources.files()[0].range();
    for span in [
        Span::new(7, 8),
        Span::new(2, 1),
        Span::new(first.end, first.end + 1),
        Span::new(0, sources.files()[1].range().end),
        Span::new(usize::MAX, usize::MAX),
    ] {
        assert!(sources.locate_span(span).is_none(), "{span:?}");
    }
    assert!(sources.source(usize::MAX).is_none());
}

#[test]
fn borrowed_function_details_keep_original_names_parameters_defaults_and_contracts() {
    let program = compile(&[("main.srp", "import \"lib.srp\" as lib; funcra local()->unit {}"),
        ("lib.srp", "pub bind value=7; pub pure funcra adjust(value: integer, step: integer=value)->integer needs step>=0; ensures result>=value; {return helper(value)+step;} pure funcra helper(n: integer)->integer {return n;}")]);
    let functions: Vec<_> = program.functions_in(1).unwrap().collect();
    assert_eq!(functions.len(), 2);
    let (symbol, info) = functions[0];
    assert_eq!(symbol.name, "adjust");
    assert!(symbol.public && info.pure);
    assert_eq!(
        info.parameters
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        ["value", "step"]
    );
    assert!(info.parameters[0].default.is_none());
    assert_eq!(
        program
            .sources()
            .locate_span(info.parameters[1].default.unwrap())
            .unwrap()
            .source,
        1
    );
    assert_eq!(info.contracts.len(), 2);
    assert_eq!(functions[1].0.name, "helper");
    assert!(!functions[1].0.public);
    assert_eq!(
        program.functions_in(0).unwrap().next().unwrap().0.name,
        "local"
    );
    assert!(program.functions_in(2).is_none());
}

#[test]
fn diamond_dependency_queries_deduplicate_edges_and_preserve_defined_order() {
    let program = compile(&[("main.srp", "import \"a.srp\" as a; import \"b.srp\" as b; import \"common.srp\" as c; import \"./a.srp\" as again;"),
        ("a.srp", "import \"common.srp\" as c;"), ("b.srp", "import \"common.srp\" as c;"), ("common.srp", "pub bind value=1;")]);
    assert_eq!(program.imports().len(), 6);
    assert_eq!(program.imports_in(0).unwrap().len(), 4);
    assert_eq!(program.dependencies(0).unwrap(), &[1, 3, 2]);
    assert_eq!(program.dependents(2).unwrap(), &[0, 1, 3]);
    assert_eq!(program.transitive_dependencies(0).unwrap(), &[1, 2, 3]);
    assert_eq!(program.transitive_dependencies(1).unwrap(), &[2]);
    assert_eq!(program.transitive_dependents(2).unwrap(), &[0, 1, 3]);
    assert!(program.dependencies(2).unwrap().is_empty());
    assert!(program.functions_in(2).unwrap().next().is_none());
    assert!(program.dependencies(usize::MAX).is_none());
    assert!(program.dependents(usize::MAX).is_none());
    assert!(program.transitive_dependencies(usize::MAX).is_none());
    assert!(program.transitive_dependents(usize::MAX).is_none());
    assert!(program.imports_in(usize::MAX).is_none());
}

#[test]
fn maximum_depth_queries_and_inspection_are_reusable_across_threads() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert("main.srp", "import \"m1.srp\" as next;")
        .unwrap();
    for i in 1..=32 {
        loader
            .insert(
                format!("m{i}.srp"),
                if i == 32 {
                    String::new()
                } else {
                    format!("import \"m{}.srp\" as next;", i + 1)
                },
            )
            .unwrap();
    }
    let program = std::sync::Arc::new(
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap(),
    );
    let mut expected = Vec::new();
    program.write_inspection(&mut expected).unwrap();
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let program = program.clone();
            let expected = expected.clone();
            std::thread::spawn(move || {
                assert_eq!(
                    program.transitive_dependencies(0).unwrap(),
                    (1..=32).collect::<Vec<_>>()
                );
                assert_eq!(
                    program.transitive_dependents(32).unwrap(),
                    (0..32).collect::<Vec<_>>()
                );
                let mut actual = Vec::new();
                program.write_inspection(&mut actual).unwrap();
                assert_eq!(actual, expected);
            })
        })
        .collect();
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn inspection_never_executes_defaults_contracts_or_statements_or_prints_literals() {
    let program = compile(&[("main.srp", "import \"lib.srp\" as lib; print(\"PROGRAM OUTPUT\"); print(lib.f()); while true {continue;}"),
        ("lib.srp", "pub bind secret=\"hidden literal\"; pub pure funcra f(n: integer=1/0)->integer needs false; {return n;}")]);
    let mut report = Vec::new();
    program.write_inspection(&mut report).unwrap();
    let report = String::from_utf8(report).unwrap();
    assert!(report.contains("pub pure funcra f(n: integer = <default>) -> integer"));
    assert!(report.contains("pub bind secret: string"));
    assert!(
        !report.contains("PROGRAM OUTPUT")
            && !report.contains("hidden literal")
            && !report.contains("1/0")
    );
}

#[test]
fn inspection_writer_failures_keep_the_original_io_error() {
    use std::io::{self, Write};
    struct Closed;
    impl Write for Closed {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    assert_eq!(
        compile(&[("main.srp", "")])
            .write_inspection(&mut Closed)
            .unwrap_err()
            .kind(),
        io::ErrorKind::BrokenPipe
    );
}

#[test]
fn import_limit_diagnostics_point_to_the_first_exceeding_path() {
    let source = "import \"a.srp\" as a;\nimport \"b.srp\" as b;";
    let loader = loader(&[("main.srp", source)]);
    let error = modules::load(
        "main.srp",
        &loader,
        ModuleLimits {
            max_imports: 1,
            ..ModuleLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.diagnostic.kind, Kind::ModuleLimit);
    let at = error.sources.locate_span(error.diagnostic.span).unwrap();
    assert_eq!((at.start.line, at.start.column), (2, 8));
    assert_eq!(&source[at.span.start..at.span.end], "\"b.srp\"");
}

#[test]
fn spelling_repairs_are_deterministic_and_never_suggest_private_members() {
    for library in [
        "pub bind cast=1; pub bind cost=2; bind secret=3;",
        "pub bind cost=2; pub bind cast=1; bind secret=3;",
    ] {
        for (name, expected) in [
            ("math.cist", Some("math.cast")),
            ("mat.cast", Some("alias \"math\"")),
            ("math.secrex", None),
        ] {
            let source = format!("import \"lib.srp\" as math; print({name});");
            let error = modules::compile_with_loader(
                "main.srp",
                &loader(&[("main.srp", &source), ("lib.srp", library)]),
                ModuleLimits::default(),
            )
            .unwrap_err();
            assert_eq!(error.diagnostic.kind, Kind::ModuleSymbol);
            let help = error.diagnostic.help.unwrap();
            assert!(!help.contains("secret"));
            if let Some(expected) = expected {
                assert!(help.contains(expected), "{help}");
            } else {
                assert!(!help.contains("did you mean"));
            }
        }
    }
    let long = "x".repeat(65);
    let source = format!("import \"lib.srp\" as lib; print(lib.{long});");
    let error = modules::compile_with_loader(
        "main.srp",
        &loader(&[("main.srp", &source), ("lib.srp", "pub bind x=1;")]),
        ModuleLimits::default(),
    )
    .unwrap_err();
    assert!(!error.diagnostic.help.unwrap().contains("did you mean"));
}

#[test]
fn adjacent_swaps_prefer_one_edit_alias_and_public_member_repairs() {
    for (name, suggestion) in [
        ("shfit_count.shift_count", "alias \"shift_count\""),
        ("shift_count.shfit_count", "shift_count.shift_count"),
    ] {
        let source = format!(
            "import \"lib.srp\" as shawt_count; import \"lib.srp\" as shift_count; print({name});"
        );
        let error = modules::compile_with_loader(
            "main.srp",
            &loader(&[
                ("main.srp", &source),
                (
                    "lib.srp",
                    "pub bind shawt_count=1; bind shfiz_count=3; pub bind shift_count=2;",
                ),
            ]),
            ModuleLimits::default(),
        )
        .unwrap_err();
        assert_eq!(error.diagnostic.kind, Kind::ModuleSymbol);
        let help = error.diagnostic.help.unwrap();
        assert!(help.contains(suggestion), "{help}");
        assert!(!help.contains("shfiz_count"));
    }
}

#[test]
fn qualified_symbol_repair_handles_maximum_eligible_name_length() {
    let exact = format!("a{}z", "bc".repeat(31));
    let misspelled = format!("a{}z", "bc".repeat(30));
    let hidden = format!("a{}z", "bc".repeat(30));
    let library = format!("pub bind {exact}=4; bind {hidden}=2;");
    let source = format!("import \"lib.srp\" as lib; print(lib.{misspelled}x);");
    let error = modules::compile_with_loader(
        "main.srp",
        &loader(&[("main.srp", &source), ("lib.srp", &library)]),
        ModuleLimits::default(),
    )
    .unwrap_err();
    assert_eq!(error.diagnostic.kind, Kind::ModuleSymbol);
    let help = error.diagnostic.help.unwrap();
    // This misspelling is three edits from the public declaration but
    // only one from the private declaration; neither may be suggested.
    assert!(!help.contains("did you mean"), "{help}");
    let source = format!("import \"lib.srp\" as lib; print(lib.{misspelled});");
    let library = format!("pub bind {exact}=4;");
    let error = modules::compile_with_loader(
        "main.srp",
        &loader(&[("main.srp", &source), ("lib.srp", &library)]),
        ModuleLimits::default(),
    )
    .unwrap_err();
    assert!(error
        .diagnostic
        .help
        .unwrap()
        .contains(&format!("lib.{exact}")));
}

#[test]
fn self_import_cycles_have_only_the_closing_edge() {
    let error = modules::load(
        "main.srp",
        &loader(&[("main.srp", "\nimport \"main.srp\" as me;")]),
        ModuleLimits::default(),
    )
    .unwrap_err();
    assert_eq!(error.diagnostic.kind, Kind::ModuleCycle);
    assert!(error.diagnostic.related.is_empty());
    assert!(error.render().contains("main.srp:2:8"));
}

#[test]
fn shipped_inspection_example_has_reviewed_static_inventory_and_normal_output() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert(
            "module_inspection.srp",
            include_str!("../examples/module_inspection.srp"),
        )
        .unwrap();
    loader
        .insert(
            "modules/inspection.srp",
            include_str!("../examples/modules/inspection.srp"),
        )
        .unwrap();
    let program =
        modules::compile_with_loader("module_inspection.srp", &loader, ModuleLimits::default())
            .unwrap();
    let mut inventory = Vec::new();
    program.write_inspection(&mut inventory).unwrap();
    assert_eq!(
        inventory,
        include_bytes!("../examples/module_inspection.modules")
    );
    let (mut out, mut err) = (Vec::new(), Vec::new());
    program
        .execute(&mut out, &mut err, scarp::ExecutionOptions::default())
        .unwrap();
    assert_eq!(out, include_bytes!("../examples/module_inspection.stdout"));
    assert!(err.is_empty());
}

#[test]
fn inspection_escapes_custom_loader_labels_instead_of_injecting_terminal_controls() {
    struct Labels(MemorySourceLoader);
    impl SourceLoader for Labels {
        fn resolve(&self, importer: Option<&str>, path: &str) -> Result<String, SourceLoadError> {
            self.0.resolve(importer, path)
        }
        fn load(&self, id: &str, cap: usize) -> Result<String, SourceLoadError> {
            self.0.load(id, cap)
        }
        fn display_name(&self, _: &str) -> String {
            "bad\n\u{1b}label.srp".into()
        }
    }
    let loader = Labels(loader(&[
        ("main.srp", "import \"lib.srp\" as lib;"),
        ("lib.srp", ""),
    ]));
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let mut text = Vec::new();
    program.write_inspection(&mut text).unwrap();
    let text = String::from_utf8(text).unwrap();
    assert!(
        !text.contains('\u{1b}') && text.contains("bad\\n\\u{1b}label.srp"),
        "{text}"
    );
}

#[test]
fn invalid_import_lists_are_rejected_before_any_dependency_callback() {
    struct Counted {
        inner: MemorySourceLoader,
        calls: RefCell<Vec<String>>,
    }
    impl SourceLoader for Counted {
        fn resolve(&self, importer: Option<&str>, path: &str) -> Result<String, SourceLoadError> {
            self.calls.borrow_mut().push(format!("resolve:{path}"));
            self.inner.resolve(importer, path)
        }
        fn load(&self, id: &str, bytes: usize) -> Result<String, SourceLoadError> {
            self.calls.borrow_mut().push(format!("read:{id}"));
            self.inner.load(id, bytes)
        }
    }
    for (source, kind) in [
        (
            "import \"lib.srp\" as lib; import \"missing.srp\" as lib;",
            Kind::DuplicateBinding,
        ),
        (
            "import \"lib.srp\" as lib; import \"missing.srp\" as print;",
            Kind::ReservedName,
        ),
        (
            "import \"lib.srp\" as lib; import \"/outside.srp\" as outside;",
            Kind::ModulePath,
        ),
        (
            "import \"missing.srp\" as item; bind item=1;",
            Kind::DuplicateBinding,
        ),
    ] {
        let counted = Counted {
            inner: loader(&[("main.srp", source), ("lib.srp", "pub bind value=1;")]),
            calls: RefCell::new(Vec::new()),
        };
        let error = modules::load("main.srp", &counted, ModuleLimits::default()).unwrap_err();
        assert_eq!(error.diagnostic.kind, kind, "{source}");
        assert_eq!(
            &*counted.calls.borrow(),
            &["resolve:main.srp", "read:main.srp"],
            "{source}"
        );
    }
}

#[test]
fn cycle_notes_exclude_acyclic_prefixes_and_point_at_actual_imports() {
    let loader = loader(&[
        ("main.srp", "import \"prefix.srp\" as prefix;"),
        ("prefix.srp", "import \"a.srp\" as a;"),
        ("a.srp", "// first library\n\nimport \"b.srp\" as b;"),
        ("b.srp", "// second library\nimport \"a.srp\" as a;"),
    ]);
    let error = modules::load("main.srp", &loader, ModuleLimits::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, Kind::ModuleCycle);
    let rendered = error.render();
    assert!(rendered.contains("b.srp:2:8"), "{rendered}");
    assert!(rendered.contains("a.srp:3:8"), "{rendered}");
    assert!(!rendered.contains("prefix.srp:"), "{rendered}");
    assert_eq!(error.diagnostic.related.len(), 1);
}

#[test]
fn random_access_spans_match_direct_locations_in_long_utf8_modules() {
    use scarp::diagnostics::location;

    let mut loader = MemorySourceLoader::new();
    let comment = format!("//{}🪷\r\n", "x".repeat(4092));
    let library = format!("{}pub bind value=11;\r\n", comment.repeat(12));
    let entry = "import \"library.srp\" as lib; print(lib.value);";
    loader.insert("main.srp", entry).unwrap();
    loader.insert("library.srp", &library).unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let sources = program.sources();
    for file in sources.files().iter().rev() {
        let file_id = usize::from(file.name == "library.srp");
        let source = sources.source(file_id).unwrap();
        let base = file.range().start;
        for center in (0..=source.len() / 4096).rev().map(|i| i * 4096) {
            for offset in center.saturating_sub(9)..=(center + 9).min(source.len()) {
                let span = Span::new(base + offset, base + offset);
                match sources.locate_span(span) {
                    Some(located) => {
                        assert!(source.is_char_boundary(offset));
                        assert_eq!(located.source, file_id);
                        assert_eq!(located.start, location(source, offset));
                        assert_eq!(located.end, located.start);
                    }
                    None => assert!(!source.is_char_boundary(offset)),
                }
            }
        }
        let eof = sources
            .locate_span(Span::new(file.range().end, file.range().end))
            .unwrap();
        assert_eq!(eof.start, location(source, source.len()));
    }
}

#[test]
fn dense_dependency_queries_keep_discovery_order_and_ignore_repeated_targets() {
    const COUNT: usize = 32;
    let mut loader = MemorySourceLoader::new();
    for index in 0..COUNT {
        let mut source = String::new();
        // Install the deepest node first to produce a discovery order that
        // differs from lexical import traversal at every later node.
        for target in (index + 1..COUNT).rev() {
            source.push_str(&format!("import \"m{target}.srp\" as m{target};\n"));
        }
        if index + 1 < COUNT {
            source.push_str(&format!("import \"./m{}.srp\" as repeated;\n", index + 1));
        }
        loader.insert(format!("m{index}.srp"), source).unwrap();
    }
    let program = modules::compile_with_loader("m0.srp", &loader, ModuleLimits::default()).unwrap();
    let ids: Vec<_> = (0..COUNT).collect();
    assert_eq!(program.transitive_dependencies(0), Some(ids[1..].to_vec()));
    assert_eq!(
        program.transitive_dependents(1),
        Some(ids.into_iter().filter(|&id| id != 1).collect())
    );
    assert_eq!(program.transitive_dependencies(1), Some(vec![]));
    assert_eq!(program.transitive_dependents(0), Some(vec![]));
    assert_eq!(program.imports().len(), COUNT * (COUNT - 1) / 2 + COUNT - 1);
}

#[test]
fn cycle_notes_skip_completed_siblings_and_keep_active_edges_in_order() {
    let files = [
        (
            "main.srp",
            "import \"side.srp\" as side;\nimport \"a.srp\" as a;",
        ),
        (
            "a.srp",
            "import \"side.srp\" as side;\nimport \"b.srp\" as b;",
        ),
        (
            "b.srp",
            "import \"side.srp\" as side;\n\nimport \"c.srp\" as c;",
        ),
        ("c.srp", "import \"a.srp\" as back;"),
        ("side.srp", ""),
    ];
    let error = modules::load("main.srp", &loader(&files), ModuleLimits::default()).unwrap_err();
    assert_eq!(error.diagnostic.kind, Kind::ModuleCycle);
    let coordinates = |span| {
        let location = error.sources.locate_span(span).unwrap();
        let path = &error.sources.files()[location.source].name;
        let text = error.sources.source(location.source).unwrap();
        (
            path.as_str(),
            location.start.line,
            &text[location.span.start..location.span.end],
        )
    };
    assert_eq!(
        coordinates(error.diagnostic.span),
        ("c.srp", 1, "\"a.srp\"")
    );
    assert_eq!(
        error
            .diagnostic
            .related
            .iter()
            .map(|note| coordinates(note.span))
            .collect::<Vec<_>>(),
        [("a.srp", 2, "\"b.srp\""), ("b.srp", 3, "\"c.srp\"")]
    );
}

#[test]
fn indexed_module_excerpts_match_single_source_rendering_at_unicode_and_eof_offsets() {
    use scarp::diagnostics::Diagnostic;

    let mut source = "// é🌍\tन\r\n".repeat(1500);
    let start = source.len();
    source.push_str("// 👋 trailing context");
    let program = compile(&[
        (
            "main.srp",
            "import \"empty.srp\" as empty; import \"long.srp\" as long;",
        ),
        ("empty.srp", ""),
        ("long.srp", &source),
    ]);
    let map = program.sources();
    let file = &map.files()[2];
    let base = file.range().start;
    for local in [
        Span::new(start + 3, start + 7),
        Span::new(source.len(), source.len()),
    ] {
        let global = Span::new(base + local.start, base + local.end);
        let plain = Diagnostic::new(Kind::TypeMismatch, local, "excerpt");
        let mapped = Diagnostic::new(Kind::TypeMismatch, global, "excerpt");
        assert_eq!(map.render(&mapped), plain.render("long.srp", &source));
    }
    for invalid in [
        Span::new(base + start + 4, base + start + 7),
        Span::new(base + start + 7, base + start + 3),
        Span::new(base + source.len() + 60, base + source.len() + 500),
    ] {
        assert!(map.locate_span(invalid).is_none());
    }
    let empty = &map.files()[1];
    let plain = Diagnostic::new(Kind::TypeMismatch, Span::default(), "empty");
    let mapped = Diagnostic::new(
        Kind::TypeMismatch,
        Span::new(empty.range().start, empty.range().start),
        "empty",
    );
    assert_eq!(map.render(&mapped), plain.render("empty.srp", ""));
}

#[test]
fn map_owns_loader_buffers_but_keeps_original_file_boundaries_and_virtual_separators() {
    use scarp::diagnostics::Span;
    use scarp::modules::{self, MemorySourceLoader, ModuleLimits, SourceLoadError, SourceLoader};
    use std::cell::RefCell;

    struct Recording {
        inner: MemorySourceLoader,
        reads: RefCell<Vec<(String, usize, usize)>>,
    }
    impl SourceLoader for Recording {
        fn resolve(
            &self,
            importer: Option<&str>,
            specifier: &str,
        ) -> Result<String, SourceLoadError> {
            self.inner.resolve(importer, specifier)
        }
        fn load(&self, identity: &str, max_bytes: usize) -> Result<String, SourceLoadError> {
            let text = self.inner.load(identity, max_bytes)?;
            let text = if identity == "overspare.srp" {
                let mut excess = String::with_capacity(text.len() + 64 * 1024);
                excess.push_str(&text);
                excess
            } else {
                text
            };
            self.reads
                .borrow_mut()
                .push((identity.to_owned(), text.as_ptr() as usize, text.len()));
            Ok(text)
        }
    }
    let root="import \"empty.srp\" as e; import \"normal.srp\" as n; import \"overspare.srp\" as o; print(n.value,o.value);";
    let source = [
        ("main.srp", root),
        ("empty.srp", ""),
        ("normal.srp", "\u{feff}// λ😀\r\npub bind value=4;"),
        ("overspare.srp", "pub bind value=7;"),
    ];
    let mut loader = Recording {
        inner: MemorySourceLoader::new(),
        reads: RefCell::new(Vec::new()),
    };
    for (name, text) in source {
        loader.inner.insert(name, text).unwrap();
    }
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let map = program.sources();
    let mut coordinate = 0;
    assert_eq!(loader.reads.borrow().len(), source.len());
    for (id, (name, text)) in source.into_iter().enumerate() {
        let range = map.files()[id].range();
        assert_eq!(range, coordinate..coordinate + text.len());
        let retained = map.source(id).unwrap();
        assert_eq!(retained, text);
        let reads = loader.reads.borrow();
        let (identity, loaded, length) = &reads[id];
        assert_eq!(identity, name);
        assert_eq!(*length, text.len());
        if name == "overspare.srp" {
            assert_ne!(
                retained.as_ptr() as usize,
                *loaded,
                "excess loader capacity must not be retained"
            );
        } else {
            assert_eq!(
                retained.as_ptr() as usize,
                *loaded,
                "valid buffer should be moved, not copied"
            );
        }
        let eof = map.locate_span(Span::new(range.end, range.end)).unwrap();
        assert_eq!(eof.source, id);
        assert_eq!(eof.span, Span::new(text.len(), text.len()));
        assert!(map
            .locate_span(Span::new(range.end, range.end + 1))
            .is_none());
        coordinate = range.end + 1;
    }
    assert!(map.source(source.len()).is_none());
    use scarp::modules::cache::{CacheLimits, CacheStatus, CompilationCache};
    let mut cache = CompilationCache::new(CacheLimits {
        max_entries: 1,
        max_retained_source_bytes: coordinate - 1,
    });
    assert_eq!(
        cache
            .compile_with_loader(
                "main.srp",
                &loader,
                Default::default(),
                Default::default(),
                Default::default(),
                &[0; 4]
            )
            .unwrap()
            .status,
        CacheStatus::Uncached
    );
    cache.set_limits(CacheLimits {
        max_entries: 1,
        max_retained_source_bytes: coordinate,
    });
    assert_eq!(
        cache
            .compile_with_loader(
                "main.srp",
                &loader,
                Default::default(),
                Default::default(),
                Default::default(),
                &[0; 4]
            )
            .unwrap()
            .status,
        CacheStatus::Stored
    );
    assert_eq!(cache.stats().retained_source_bytes, coordinate);
    let mut out = Vec::new();
    program
        .execute(&mut out, &mut Vec::new(), Default::default())
        .unwrap();
    assert_eq!(out, b"4 7\n");
}

#[test]
fn import_routes_choose_shortest_hops_then_first_declarations() {
    let main = "import \"left.srp\" as left; import \"right.srp\" as right; import \"target.srp\" as direct; import \"target.srp\" as duplicate; print(1/0);";
    let p = compile(&[
        ("main.srp", main),
        ("left.srp", "import \"deep.srp\" as deep; import \"shared.srp\" as first; import \"shared.srp\" as duplicate;"),
        ("deep.srp","import \"target.srp\" as target;"),
        ("right.srp","import \"shared.srp\" as second;"),
        ("shared.srp",""),
        ("target.srp",""),
    ]);
    let id = |path| {
        p.modules()
            .iter()
            .find(|m| m.identity == path)
            .unwrap()
            .source
    };
    let target = id("target.srp");
    let left = id("left.srp");
    let shared = id("shared.srp");
    let direct = p.import_path(0, target).unwrap();
    assert_eq!((direct.source(), direct.target()), (0, target));
    assert_eq!(direct.imports().len(), 1);
    assert_eq!(direct.imports()[0].alias, "direct");
    assert!(std::ptr::eq(
        direct.imports()[0],
        &p.imports_in(0).unwrap()[2]
    ));
    assert_eq!(
        p.import_path(left, target)
            .unwrap()
            .imports()
            .iter()
            .map(|edge| edge.alias.as_str())
            .collect::<Vec<_>>(),
        ["deep", "target"]
    );
    assert_eq!(
        p.import_path(0, shared)
            .unwrap()
            .imports()
            .iter()
            .map(|edge| edge.alias.as_str())
            .collect::<Vec<_>>(),
        ["left", "first"]
    );
    assert!(p.import_path(left, left).unwrap().imports().is_empty());
    assert!(p.import_path(target, 0).is_none());
    assert!(p.import_path(0, usize::MAX).is_none());
    assert!(p.import_path(usize::MAX, 0).is_none());
}

#[test]
fn route_json_preserves_file_local_crlf_unicode_spans_for_every_hop() {
    let main = "// 😀\r\nimport \"a.srp\" as a;";
    let child = "// नमस्ते\r\nimport \"値.srp\" as nested;";
    let p = compile(&[("main.srp", main), ("a.srp", child), ("値.srp", "")]);
    let route = p.import_path(0, 2).unwrap();
    let mut text = Vec::new();
    route.write_text(&mut text).unwrap();
    let text = String::from_utf8(text).unwrap();
    assert!(text.starts_with("import route [0] \"main.srp\" -> [2] \"値.srp\": 2 hops\n"));
    assert_eq!(text.matches("@ 2:8").count(), 2);
    let mut json = Vec::new();
    route.write_json(&mut json).unwrap();
    let json = String::from_utf8(json).unwrap();
    let mut expected = String::from("{\"schema_version\":1,\"kind\":\"scarp.import-route\",\"source\":0,\"target\":2,\"imports\":[");
    for (i, (source, path, alias)) in [(main, "a.srp", "a"), (child, "値.srp", "nested")]
        .into_iter()
        .enumerate()
    {
        if i > 0 {
            expected.push(',');
        }
        let start = source.find("import").unwrap();
        let end = source.len();
        let quote = source.find('"').unwrap();
        let alias_start = source.rfind(alias).unwrap();
        expected.push_str(&format!("{{\"source\":{i},\"target\":{},\"path\":{path:?},\"alias\":{alias:?},\"span\":[{start},{end}],\"path_span\":[{quote},{}],\"alias_span\":[{alias_start},{}]}}",
                                  i+1,quote+path.len()+2,alias_start+alias.len()));
    }
    expected.push_str("]}\n");
    assert_eq!(json, expected);
    let mut root = Vec::new();
    p.import_path(0, 0).unwrap().write_json(&mut root).unwrap();
    assert_eq!(root,b"{\"schema_version\":1,\"kind\":\"scarp.import-route\",\"source\":0,\"target\":0,\"imports\":[]}\n");
}

#[test]
fn import_routes_use_fewest_hops_then_first_declared_edge() {
    let program = compile(&[
        (
            "main.srp",
            "import \"left.srp\" as left;\nimport \"right.srp\" as right;\nimport \"direct.srp\" as direct;",
        ),
        (
            "left.srp",
            "import \"common.srp\" as first;\nimport \"common.srp\" as second;\nimport \"direct.srp\" as indirect;",
        ),
        ("right.srp", "import \"common.srp\" as via_right;"),
        ("common.srp", ""),
        ("direct.srp", ""),
    ]);
    let direct = program.imports_in(0).unwrap()[2].target;
    let left = program.imports_in(0).unwrap()[0].target;
    let common = program.imports_in(left).unwrap()[0].target;
    let route = program.import_path(0, common).unwrap();
    let aliases: Vec<_> = route
        .imports()
        .iter()
        .map(|hop| hop.alias.as_str())
        .collect();
    assert_eq!(aliases, ["left", "first"]);
    assert_eq!(
        program.import_path(0, direct).unwrap().imports()[0].alias,
        "direct"
    );
    assert_eq!(program.import_path(0, direct).unwrap().imports().len(), 1);
    assert!(program
        .import_path(common, common)
        .unwrap()
        .imports()
        .is_empty());
    assert!(program.import_path(common, 0).is_none());
    assert!(program.import_path(0, usize::MAX).is_none());
    assert!(program.import_path(usize::MAX, 0).is_none());
}
