use scarp::modules::{
    self,
    symbols::{
        editor::{
            byte_to_utf16, utf16_to_byte, EditorBuildError, EditorLimits, EditorQueryError,
            EditorSnapshot, Utf16Position as P, Utf16Range,
        },
        IndexLimits, IndexedProgram,
    },
    MemorySourceLoader, ModuleLimits,
};

fn compile(files: &[(&str, &str)]) -> IndexedProgram {
    let mut loader = MemorySourceLoader::new();
    for &(name, source) in files {
        loader.insert(name, source).unwrap();
    }
    modules::compile_indexed_with_loader(
        files[0].0,
        &loader,
        ModuleLimits::default(),
        IndexLimits::default(),
    )
    .unwrap()
}

#[test]
fn every_byte_and_utf16_boundary_matches_the_original_strict_converter() {
    let source = "\u{feff}bind alpha = 1;\r\nprint(\"😀\", alpha);\rprint(\"λ\", alpha);\n";
    let compiled = compile(&[("main.srp", source)]);
    let editor = EditorSnapshot::new(compiled.index(), &[7], EditorLimits::default()).unwrap();
    assert_eq!(editor.line_count(0), Some(4));
    assert_eq!(editor.total_lines(), 4);
    assert_eq!(editor.line_count(1), None);

    for byte in 0..=source.len() + 1 {
        let expected = byte_to_utf16(source, byte);
        let actual = editor.byte_to_utf16(&[7], 0, byte);
        match expected {
            Some(position) => {
                assert_eq!(actual, Ok(position), "byte {byte}");
                assert_eq!(
                    editor.utf16_to_byte(&[7], 0, position),
                    Ok(byte),
                    "round trip at {byte}"
                );
            }
            None => assert_eq!(
                actual,
                Err(EditorQueryError::InvalidCoordinate),
                "invalid byte {byte}"
            ),
        }
    }

    for line in 0..=5 {
        for character in 0..=36 {
            let position = P::new(line, character);
            let expected = utf16_to_byte(source, position);
            let actual = editor.utf16_to_byte(&[7], 0, position);
            match expected {
                Some(byte) => assert_eq!(actual, Ok(byte), "{position:?}"),
                None => assert_eq!(
                    actual,
                    Err(EditorQueryError::InvalidCoordinate),
                    "{position:?}"
                ),
            }
        }
    }

    assert_eq!(
        editor.utf16_to_byte(&[7], 0, P::new(u32::MAX, u32::MAX)),
        Err(EditorQueryError::InvalidCoordinate)
    );
    let crlf_middle = source.find("\r\n").unwrap() + 1;
    assert_eq!(
        editor.byte_to_utf16(&[7], 0, crlf_middle),
        Err(EditorQueryError::InvalidCoordinate)
    );
}

#[test]
fn stale_import_revision_invalidates_entry_source_and_cross_file_ranges() {
    let main = "import \"lib.srp\" as l;\nprint(l.twice(n: 2));\n";
    let library = "pub pure funcra twice(n: integer)->integer{return n*2;}";
    let compiled = compile(&[("main.srp", main), ("lib.srp", library)]);
    let original = [12, 45];
    let editor = EditorSnapshot::new(compiled.index(), &original, EditorLimits::default()).unwrap();
    let reference = compiled
        .index()
        .references()
        .iter()
        .find(|r| {
            r.location.source == 0 && &main[r.location.span.start..r.location.span.end] == "twice"
        })
        .unwrap();
    let position = editor
        .byte_to_utf16(&original, 0, reference.location.span.start)
        .unwrap();
    let definition = editor
        .goto_definition(&original, 0, position)
        .unwrap()
        .unwrap();
    assert_eq!(definition.name.as_ref(), "twice");
    assert_eq!(definition.location.unwrap().source, 1);

    let ranges: Vec<_> = editor
        .find_references(&original, definition.id)
        .unwrap()
        .map(|reference| editor.utf16_range(&original, reference.location).unwrap())
        .collect();
    assert_eq!(ranges.len(), 1);
    assert_eq!(
        ranges[0],
        Utf16Range {
            start: position,
            end: P::new(position.line, position.character + 5),
        }
    );

    let stale = [12, 46];
    let err = EditorQueryError::StaleVersion {
        source: 1,
        indexed: 45,
        current: 46,
    };
    assert_eq!(editor.ensure_current(&stale), Err(err));
    assert_eq!(editor.goto_definition(&stale, 0, position), Err(err));
    assert_eq!(
        editor.utf16_range(&stale, definition.location.unwrap()),
        Err(err)
    );
    assert_eq!(editor.byte_to_utf16(&stale, 0, 0), Err(err));
    assert_eq!(
        editor.find_references(&stale, definition.id).err(),
        Some(err)
    );
    assert_eq!(
        editor.goto_definition(&[12], 0, position),
        Err(EditorQueryError::VersionCount {
            expected: 2,
            actual: 1,
        })
    );

    // A new compilation and a matching revision list is required after edits.
    let changed = compile(&[
        ("main.srp", main),
        (
            "lib.srp",
            "pub pure funcra twice(n: integer)->integer{return n+n;}",
        ),
    ]);
    let rebuilt = EditorSnapshot::new(changed.index(), &stale, EditorLimits::default()).unwrap();
    assert_eq!(
        rebuilt
            .goto_definition(&stale, 0, position)
            .unwrap()
            .unwrap()
            .name
            .as_ref(),
        "twice"
    );
}

#[test]
fn unknown_sources_and_invalid_offsets_do_not_silently_clamp() {
    let source = "bind x = 1;\r\nprint(x);";
    let compiled = compile(&[("main.srp", source)]);
    let version = [0];
    let editor = EditorSnapshot::new(compiled.index(), &version, EditorLimits::default()).unwrap();

    assert_eq!(editor.goto_definition(&version, 0, P::new(0, 0)), Ok(None));
    assert_eq!(
        editor.goto_definition(&version, 50, P::new(0, 0)),
        Err(EditorQueryError::UnknownSource)
    );
    assert_eq!(
        editor.utf16_to_byte(&version, 0, P::new(1, 999)),
        Err(EditorQueryError::InvalidCoordinate)
    );
    assert_eq!(
        editor.byte_to_utf16(&version, 0, source.len() + 1),
        Err(EditorQueryError::InvalidCoordinate)
    );
    assert_eq!(
        editor.byte_to_utf16(&version, 7, 0),
        Err(EditorQueryError::UnknownSource)
    );
    let mut invalid = compiled.index().symbols()[0].location.unwrap();
    invalid.source = 3;
    assert_eq!(
        editor.utf16_range(&version, invalid),
        Err(EditorQueryError::UnknownSource)
    );
    let mut invalid = compiled.index().symbols()[0].location.unwrap();
    invalid.span.start = 100;
    invalid.span.end = 1;
    assert_eq!(
        editor.utf16_range(&version, invalid),
        Err(EditorQueryError::InvalidCoordinate)
    );
}

#[test]
fn total_line_budget_and_revision_count_are_checked_before_retaining_a_snapshot() {
    let compiled = compile(&[
        ("main.srp", "import \"lib.srp\" as l;\nprint(l.f());\n"),
        ("lib.srp", "pub pure funcra f()->integer{return 3;}"),
    ]);
    let versions = [4, 5];
    assert!(matches!(
        EditorSnapshot::new(compiled.index(), &versions[..1], EditorLimits::default()),
        Err(EditorBuildError::VersionCount {
            expected: 2,
            actual: 1,
        })
    ));
    for max_lines in [0, 1, 2, 3] {
        assert!(matches!(
            EditorSnapshot::new(compiled.index(), &versions, EditorLimits { max_lines }),
            Err(EditorBuildError::LineLimit)
        ));
    }
    let editor =
        EditorSnapshot::new(compiled.index(), &versions, EditorLimits { max_lines: 4 }).unwrap();
    assert_eq!(editor.total_lines(), 4);
    assert_eq!(editor.line_count(0), Some(3));
    assert_eq!(editor.line_count(1), Some(1));
}

#[test]
fn clone_is_read_only_and_safe_for_separate_host_threads() {
    let compiled = compile(&[("main.srp", "bind answer = 42;\nprint(answer);\n")]);
    let source = compiled.index().sources().source(0).unwrap();
    let version = [92];
    let editor = EditorSnapshot::new(compiled.index(), &version, EditorLimits::default()).unwrap();
    let position = utf16_to_byte(source, P::new(1, 6)).unwrap();
    assert_eq!(
        editor.byte_to_utf16(&version, 0, position),
        Ok(P::new(1, 6))
    );

    let shared = editor.clone();
    let handle = std::thread::spawn(move || {
        let name = shared
            .goto_definition(&version, 0, P::new(1, 6))
            .unwrap()
            .unwrap()
            .name
            .clone();
        assert_eq!(name.as_ref(), "answer");
        assert_eq!(shared.line_count(0), Some(3));
    });
    handle.join().unwrap();
    assert!(editor.ensure_current(&version).is_ok());
}

#[test]
fn sparse_utf16_checkpoints_match_strict_conversion_at_every_mixed_boundary() {
    // Vary prefix lengths so checkpoints can land before or after a
    // wide scalar and do not accidentally align with the repeated motif.
    let two_lines = format!(
        "// {}{}\r\n// {}{}\r// short\n",
        "a".repeat(251),
        "λ😀e\u{301}界z".repeat(103),
        "😀".repeat(81),
        "क😀π\u{200d}abc".repeat(93),
    );
    let main = format!("import \"lib.srp\" as lib;\n{two_lines}print(lib.value);\n");
    let library = format!("{two_lines}pub bind value=12;\r\n");
    let compiled = compile(&[("main.srp", &main), ("lib.srp", &library)]);
    let versions = [39, 63];
    let index = EditorSnapshot::new(compiled.index(), &versions, EditorLimits::default()).unwrap();
    for (file, text) in [main.as_str(), library.as_str()].into_iter().enumerate() {
        for byte in 0..=text.len() + 1 {
            let expected = byte_to_utf16(text, byte).ok_or(EditorQueryError::InvalidCoordinate);
            assert_eq!(
                index.byte_to_utf16(&versions, file, byte),
                expected,
                "file {file}, byte {byte}"
            );
        }
        for line in 0..index.line_count(file).unwrap() {
            for unit in 0..1200 {
                let p = P::new(line as u32, unit);
                let expected = utf16_to_byte(text, p).ok_or(EditorQueryError::InvalidCoordinate);
                assert_eq!(
                    index.utf16_to_byte(&versions, file, p),
                    expected,
                    "file {file}, {p:?}"
                );
            }
        }
        assert_eq!(
            index.utf16_to_byte(&versions, file, P::new(1, u32::MAX)),
            Err(EditorQueryError::InvalidCoordinate)
        );
    }
    let start = main.find("😀").unwrap();
    let end = main.find("界").unwrap();
    let range = scarp::modules::SourceLocation {
        source: 0,
        span: scarp::diagnostics::Span { start, end },
        start: scarp::diagnostics::location(&main, start),
        end: scarp::diagnostics::location(&main, end),
    };
    assert_eq!(
        index.utf16_range(&versions, range).unwrap(),
        Utf16Range {
            start: byte_to_utf16(&main, start).unwrap(),
            end: byte_to_utf16(&main, end).unwrap()
        }
    );
    assert_eq!(
        index.utf16_range(&[39, 64], range),
        Err(EditorQueryError::StaleVersion {
            source: 1,
            indexed: 63,
            current: 64
        })
    );
}

#[test]
fn editor_line_quota_is_unchanged_for_long_and_short_lines() {
    let source = format!(
        "// {}\r\n// short\r// {}\nprint(1);",
        "λ😀".repeat(170),
        "é😀".repeat(90)
    );
    let compiled = compile(&[("main.srp", &source)]);
    let versions = [1];
    let snapshots = [EditorLimits { max_lines: 3 }, EditorLimits { max_lines: 4 }]
        .map(|limits| EditorSnapshot::new(compiled.index(), &versions, limits));
    let [before, exact] = snapshots;
    assert!(matches!(before, Err(EditorBuildError::LineLimit)));
    let index = exact.unwrap();
    assert_eq!(index.total_lines(), 4);
    assert_eq!(index.line_count(0), Some(4));
    assert_eq!(
        index.byte_to_utf16(&versions, 0, source.len()),
        byte_to_utf16(&source, source.len()).ok_or(EditorQueryError::InvalidCoordinate)
    );
}

#[test]
fn checked_navigation_and_lazy_ranges_match_single_queries_across_source_ids() {
    let main = "import \"a.srp\" as a; import \"shared.srp\" as s;\r\nprint(\"😀\", a.read(input: s.value));\n";
    let intermediate = "import \"shared.srp\" as b;\r\n// தமிழ்\r\npub pure funcra read(input: integer)->integer { return input+b.value; }";
    let compiled = compile(&[
        ("main.srp", main),
        ("a.srp", intermediate),
        ("shared.srp", "pub bind value=7;"),
    ]);
    let index = compiled.index();
    let current = [19, 31, 44];
    let snapshot = EditorSnapshot::new(index, &current, EditorLimits::default()).unwrap();
    let view = snapshot.checked_navigation(&current).unwrap();
    let target = index
        .symbols()
        .iter()
        .find(|symbol| symbol.name.as_ref() == "value")
        .unwrap();
    let expected = snapshot
        .find_references(&current, target.id)
        .unwrap()
        .map(|reference| {
            (
                reference,
                snapshot.utf16_range(&current, reference.location).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(expected.len(), 2);
    assert_eq!(
        expected
            .iter()
            .map(|(reference, _)| reference.location.source)
            .collect::<Vec<_>>(),
        [0, 1]
    );
    for (reference, before) in expected {
        let byte = view
            .utf16_to_byte(reference.location.source, before.start)
            .unwrap();
        assert_eq!(byte, reference.location.span.start);
        assert_eq!(
            view.byte_to_utf16(reference.location.source, byte).unwrap(),
            before.start
        );
        assert_eq!(view.utf16_range(reference.location).unwrap(), before);
        assert_eq!(
            view.goto_definition(reference.location.source, before.start)
                .unwrap()
                .unwrap()
                .id,
            target.id
        );
    }
    let direct = snapshot
        .find_reference_ranges(&current, target.id)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let from_view = view
        .find_reference_ranges(target.id)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(direct, from_view);
    for (plain, converted) in view.find_references(target.id).unwrap().zip(direct) {
        assert!(std::ptr::eq(plain, converted.reference));
        assert_eq!(
            snapshot.utf16_range(&current, plain.location).unwrap(),
            converted.range
        );
    }
    let before_emoji = snapshot
        .byte_to_utf16(&current, 0, main.find("😀").unwrap())
        .unwrap();
    let bisected = P::new(before_emoji.line, before_emoji.character + 1);
    assert_eq!(
        view.utf16_to_byte(0, bisected),
        Err(EditorQueryError::InvalidCoordinate)
    );
    assert_eq!(
        view.goto_definition(99, P::new(0, 0)),
        Err(EditorQueryError::UnknownSource)
    );
}

#[test]
fn revision_proof_rejects_stale_or_wrong_sized_hosts_before_navigation() {
    let compiled = compile(&[
        ("main.srp", "import \"child.srp\" as c; print(c.answer);"),
        ("child.srp", "pub bind answer=1;"),
    ]);
    let index = compiled.index();
    let reference = index.references().last().unwrap();
    let snapshot = EditorSnapshot::new(index, &[8, 13], EditorLimits::default()).unwrap();
    let stale = EditorQueryError::StaleVersion {
        source: 1,
        indexed: 13,
        current: 14,
    };
    assert_eq!(snapshot.checked_navigation(&[8, 14]).unwrap_err(), stale);
    assert_eq!(
        snapshot
            .find_reference_ranges(&[8, 14], reference.target)
            .err(),
        Some(stale)
    );
    assert_eq!(
        snapshot.checked_navigation(&[8]).unwrap_err(),
        EditorQueryError::VersionCount {
            expected: 2,
            actual: 1
        }
    );
    let current = [8, 13];
    let view = snapshot.checked_navigation(&current).unwrap();
    let lone = compile(&[("main.srp", "print(1);")]);
    let other_snapshot = EditorSnapshot::new(lone.index(), &[1], EditorLimits::default()).unwrap();
    let foreign_id = index.symbols().last().unwrap().id;
    assert_eq!(
        other_snapshot.find_reference_ranges(&[1], foreign_id).err(),
        Some(EditorQueryError::UnknownSymbol)
    );
    let own_id = index
        .symbols()
        .iter()
        .find(|sym| sym.name.as_ref() == "answer")
        .unwrap()
        .id;
    assert_eq!(view.find_reference_ranges(own_id).unwrap().count(), 1);
}

#[test]
fn position_based_references_use_the_current_symbol_after_ids_shift() {
    let before = "bind wanted=1; print(wanted);";
    let after = "bind decoy=2;\r\nbind wanted=1;\r\nprint(decoy,wanted);";
    let old = compile(&[("main.srp", before)]);
    let current = compile(&[("main.srp", after)]);
    let old_id = old
        .index()
        .symbols()
        .iter()
        .find(|s| s.name.as_ref() == "wanted")
        .unwrap()
        .id;
    let editor = EditorSnapshot::new(current.index(), &[8], EditorLimits::default()).unwrap();
    assert_eq!(
        editor.symbols().symbol(old_id).unwrap().name.as_ref(),
        "decoy"
    );

    // The host looks up the edited file's symbol by cursor, without reusing
    // the numeric ID assigned by the old index.
    let position = P::new(1, 5);
    let references: Vec<_> = editor
        .find_references_at(&[8], 0, position)
        .unwrap()
        .unwrap()
        .collect();
    assert_eq!(references.len(), 1);
    let loc = references[0].location;
    assert_eq!(&after[loc.span.start..loc.span.end], "wanted");
    assert_eq!(editor.utf16_range(&[8], loc).unwrap().start, P::new(2, 12));
    assert!(editor
        .find_references_at(&[8], 0, P::new(1, 4))
        .unwrap()
        .is_none());
    assert_eq!(
        editor.find_references_at(&[7], 0, position).err(),
        Some(EditorQueryError::StaleVersion {
            source: 0,
            indexed: 8,
            current: 7
        }),
    );
}

#[test]
fn position_based_reference_requests_distinguish_empty_results_and_malformed_queries() {
    let main = "import \"lib.srp\" as l;\r\nprint(\"\u{1f680}\", l.answer);\n";
    let lib = "pub bind answer=42;\r\nbind unused=1;";
    let compiled = compile(&[("main.srp", main), ("lib.srp", lib)]);
    let versions = [3, 19];
    let editor = EditorSnapshot::new(compiled.index(), &versions, EditorLimits::default()).unwrap();
    let use_site = editor
        .byte_to_utf16(&versions, 0, main.find("answer").unwrap())
        .unwrap();
    let selected = editor
        .find_references_at(&versions, 0, use_site)
        .unwrap()
        .unwrap()
        .next()
        .unwrap();
    let definition = editor
        .goto_definition(&versions, 0, use_site)
        .unwrap()
        .unwrap();
    assert_eq!(definition.location.unwrap().source, 1);
    assert_eq!(selected.target, definition.id);
    assert_eq!(selected.location.source, 0);
    assert_eq!(
        editor
            .find_references_at(&versions, 1, P::new(1, 5))
            .unwrap()
            .unwrap()
            .count(),
        0,
    );
    assert_eq!(
        editor.find_references_at(&versions, 0, P::new(1, 8)).err(),
        Some(EditorQueryError::InvalidCoordinate), // midpoint of the rocket's surrogate pair
    );
    assert_eq!(
        editor.find_references_at(&versions, 2, P::new(0, 0)).err(),
        Some(EditorQueryError::UnknownSource),
    );
    assert_eq!(
        editor.find_references_at(&[3, 20], 0, use_site).err(),
        Some(EditorQueryError::StaleVersion {
            source: 1,
            indexed: 19,
            current: 20
        }),
    );
}
