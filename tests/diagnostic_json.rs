use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind as K, Span},
    modules::{self, MemorySourceLoader, ModuleDiagnostic, ModuleLimits},
};
fn json(error: &Diagnostic, source: &str) -> String {
    let mut out = Vec::new();
    error.write_json("test.srp", source, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}
#[test]
fn schema_one_golden_has_local_bytes_scalar_positions_notes_and_help() {
    let error = Diagnostic::new(K::TypeMismatch, Span::new(4, 8), "bad\0\"type")
        .with_related(Span::new(8, 9), "related\nmessage")
        .with_help("repair\tthis");
    assert_eq!(json(&error,"é\r\n🌍x"),concat!(
      "{\"schema_version\":1,\"severity\":\"error\",\"code\":\"E0015\",\"message\":\"bad\\u0000\\\"type\",",
      "\"span_encoding\":\"utf-8-bytes\",\"column_encoding\":\"unicode-scalar\",\"position_base\":1,",
      "\"primary\":{\"path\":\"test.srp\",\"span\":[4,8],\"start\":{\"line\":2,\"column\":1},\"end\":{\"line\":2,\"column\":2}},",
      "\"related\":[{\"message\":\"related\\nmessage\",\"location\":{\"path\":\"test.srp\",\"span\":[8,9],\"start\":{\"line\":2,\"column\":2},\"end\":{\"line\":2,\"column\":3}}}],\"help\":\"repair\\tthis\"}\n"));
}
#[test]
fn invalid_spans_are_null_instead_of_being_clamped_or_panicking() {
    for span in [
        Span::new(1, 2),
        Span::new(0, 1),
        Span::new(3, 2),
        Span::new(0, 99),
        Span::new(usize::MAX, usize::MAX),
    ] {
        let value = json(
            &Diagnostic::new(K::TypeMismatch, span, "m").with_related(span, "n"),
            "é",
        );
        assert!(value.contains("\"primary\":null"));
        assert!(value.contains("\"location\":null"));
    }
    let value = json(&Diagnostic::new(K::TypeMismatch, Span::new(2, 2), "m"), "é");
    assert!(value.contains("\"span\":[2,2],\"start\":{\"line\":1,\"column\":2}"));
    assert!(
        json(&Diagnostic::new(K::TypeMismatch, Span::default(), "m"), "")
            .contains("\"span\":[0,0]")
    );
}
#[test]
fn json_escapes_paths_and_controls_without_including_source_excerpts() {
    let error = Diagnostic::new(K::TypeMismatch, Span::default(), "message");
    let path = format!(
        "café🌍\"\\{}",
        (0u8..=31).map(char::from).collect::<String>()
    );
    let mut out = Vec::new();
    error.write_json(&path, "source-secret", &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("café🌍\\\"\\\\\\u0000"));
    assert!(text.contains("\\u001b"));
    assert!(!text.contains("source-secret"));
    assert!(text
        .trim_end_matches('\n')
        .chars()
        .all(|ch| !ch.is_control()));
}
#[test]
fn module_primary_and_related_locations_keep_distinct_source_owners() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert("main.srp", "import \"lib.srp\" as lib;")
        .unwrap();
    loader
        .insert("lib.srp", "// é🌍\r\npub bind answer=42;")
        .unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let file = &program.sources().files()[1];
    let base = file.range().start;
    let error = ModuleDiagnostic {
        diagnostic: Diagnostic::new(K::TypeMismatch, Span::new(base + 11, base + 14), "primary")
            .with_related(Span::new(0, 6), "related"),
        sources: program.sources().clone(),
    };
    let mut out = Vec::new();
    error.write_json(&mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(
        text.contains("\"path\":\"lib.srp\",\"span\":[11,14]"),
        "{text}"
    );
    assert!(text.contains("\"path\":\"main.srp\",\"span\":[0,6]"));
    let invalid = ModuleDiagnostic {
        diagnostic: Diagnostic::new(K::TypeMismatch, Span::new(0, base + 1), "bad range"),
        sources: program.sources().clone(),
    };
    let mut out = Vec::new();
    invalid.write_json(&mut out).unwrap();
    assert!(String::from_utf8(out).unwrap().contains("\"primary\":null"));
}
#[test]
fn missing_modules_have_no_invented_source_location() {
    let error = modules::compile_with_loader(
        "missing.srp",
        &MemorySourceLoader::new(),
        ModuleLimits::default(),
    )
    .unwrap_err();
    let mut out = Vec::new();
    error.write_json(&mut out).unwrap();
    assert!(String::from_utf8(out).unwrap().contains("\"primary\":null"));
}
#[test]
fn non_source_errors_use_null_codes_and_the_same_versioned_envelope() {
    let mut out = Vec::new();
    scarp::diagnostics::write_json_message("usage\nerror", Some("help"), &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.starts_with("{\"schema_version\":1,\"severity\":\"error\",\"code\":null,"));
    assert!(text.ends_with("\"primary\":null,\"related\":[],\"help\":\"help\"}\n"));
}
#[test]
fn writer_failures_preserve_io_error_kind_after_partial_writes() {
    struct Limited(usize);
    impl std::io::Write for Limited {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if self.0 == 0 {
                return Err(std::io::ErrorKind::PermissionDenied.into());
            }
            let n = self.0.min(bytes.len());
            self.0 -= n;
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let error = Diagnostic::new(K::TypeMismatch, Span::default(), "message");
    assert_eq!(
        error
            .write_json("file", "", &mut Limited(10))
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::PermissionDenied
    );
    assert_eq!(
        scarp::diagnostics::write_json_message("message", None, &mut Limited(0))
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::PermissionDenied
    );
}
#[test]
fn diagnostic_json_is_deterministic_across_concurrent_readers() {
    let error = std::sync::Arc::new(Diagnostic::new(K::TypeMismatch, Span::new(0, 2), "message"));
    let expected = json(&error, "é");
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let error = error.clone();
            std::thread::spawn(move || json(&error, "é"))
        })
        .collect();
    for thread in threads {
        assert_eq!(thread.join().unwrap(), expected);
    }
}

#[test]
fn intentional_type_error_example_has_a_verified_json_snapshot() {
    let source = include_str!("../examples/diagnostics/type_error.srp");
    let error = scarp::compile(source).unwrap_err();
    let mut out = Vec::new();
    error
        .write_json("type_error.srp", source, &mut out)
        .unwrap();
    assert_eq!(
        out,
        include_bytes!("../examples/diagnostics/type_error.diagnostic.json")
    );
}

#[test]
fn long_single_file_json_preserves_nonmonotonic_scalar_positions_and_invalid_spans() {
    use scarp::diagnostics::location;

    let pattern = format!("{}🌍\r\nन", "x".repeat(4094));
    let source = pattern.repeat(12);
    let first_emoji = 4094;
    let eof = source.len();
    let spans = [
        Span::new(eof, eof),
        Span::new(first_emoji, first_emoji + 4),
        Span::new(first_emoji + 1, first_emoji + 4),
        Span::new(eof - 3, eof),
        Span::new(0, 1),
        Span::new(0, usize::MAX),
    ];
    let mut report = Diagnostic::new(K::TypeMismatch, spans[0], "primary");
    for (index, &span) in spans.iter().enumerate().skip(1) {
        report = report.with_related(span, format!("note {index}"));
    }
    let value = json(&report, &source);
    for (index, span) in spans.into_iter().enumerate() {
        let at = if index == 0 {
            "\"primary\":".to_string()
        } else {
            format!("\"message\":\"note {index}\",\"location\":")
        };
        if !source.is_char_boundary(span.start) || !source.is_char_boundary(span.end) {
            assert!(value.contains(&format!("{at}null")));
            continue;
        }
        let start = location(&source, span.start);
        let end = location(&source, span.end);
        let expected = format!(
            "{at}{{\"path\":\"test.srp\",\"span\":[{},{}],\"start\":{{\"line\":{},\"column\":{}}},\"end\":{{\"line\":{},\"column\":{}}}}}",
            span.start, span.end, start.line, start.column, end.line, end.column
        );
        assert!(value.contains(&expected), "missing {expected} in {value}");
    }
}

#[test]
fn half_open_multiline_primary_and_unicode_related_agree_across_formats() {
    let main = "// é🌍\r\nimport \"lib.srp\" as lib;";
    let lib = "// a\r\n// b\r\npub bind answer=42;";
    let mut loader = MemorySourceLoader::new();
    loader.insert("main.srp", main).unwrap();
    loader.insert("lib.srp", lib).unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let lib_start = program.sources().files()[1].range().start;
    let primary_end = lib.find("pub").unwrap();
    let globe = main.find('🌍').unwrap();
    let error = ModuleDiagnostic {
        diagnostic: Diagnostic::new(
            K::TypeMismatch,
            Span::new(lib_start + 3, lib_start + primary_end),
            "primary",
        )
        .with_related(Span::new(globe, globe + '🌍'.len_utf8()), "parent marker"),
        sources: program.sources().clone(),
    };

    let human = error.render();
    assert!(
        human.contains(" --> lib.srp:1:4\n  |\n1 | // a\n  |    ^\n2 | // b\n  | ^^^^"),
        "{human}"
    );
    assert!(!human.contains("pub bind"), "{human}");
    assert!(
        human.contains(" = note: parent marker\n --> main.srp:1:5\n  |\n1 | // é🌍\n  |     ^^"),
        "{human}"
    );

    let mut out = Vec::new();
    error.write_json(&mut out).unwrap();
    let json = String::from_utf8(out).unwrap();
    assert!(json.starts_with("{\"schema_version\":1,\"severity\":\"error\",\"code\":\"E0015\","));
    assert!(
        json.contains(concat!(
            "\"primary\":{\"path\":\"lib.srp\",\"span\":[3,12],",
            "\"start\":{\"line\":1,\"column\":4},\"end\":{\"line\":3,\"column\":1}}"
        )),
        "{json}"
    );
    assert!(
        json.contains(concat!(
            "\"message\":\"parent marker\",\"location\":{\"path\":\"main.srp\",\"span\":[5,9],",
            "\"start\":{\"line\":1,\"column\":5},\"end\":{\"line\":1,\"column\":6}}"
        )),
        "{json}"
    );
    assert!(!json.contains("// é🌍"), "{json}");
}

#[test]
fn imported_json_locations_preserve_crlf_and_utf8_at_a_position_checkpoint() {
    let mut loader = MemorySourceLoader::new();
    loader
        .insert("main.srp", "import \"lib.srp\" as lib;")
        .unwrap();
    // The 4096-byte checkpoint lands inside the four-byte lotus and is
    // advanced to byte 4098, immediately before the CRLF.
    let child = format!("//{}🪷\r\n// é\r\npub bind answer=42;", "a".repeat(4092));
    loader.insert("lib.srp", &child).unwrap();
    let program =
        modules::compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let base = program.sources().files()[1].range().start;
    let local = |start, end| Span::new(base + start, base + end);
    let diagnostic = ModuleDiagnostic {
        diagnostic: Diagnostic::new(K::TypeMismatch, local(4094, 4105), "crosses checkpoint")
            .with_related(local(4100, 4100), "after CRLF")
            .with_related(local(4099, 4099), "inside CRLF")
            .with_related(local(4096, 4098), "inside scalar"),
        sources: program.sources().clone(),
    };
    let mut out = Vec::new();
    diagnostic.write_json(&mut out).unwrap();
    let record = String::from_utf8(out).unwrap();
    for expected in [
        "\"primary\":{\"path\":\"lib.srp\",\"span\":[4094,4105],\"start\":{\"line\":1,\"column\":4095},\"end\":{\"line\":2,\"column\":5}}",
        "{\"message\":\"after CRLF\",\"location\":{\"path\":\"lib.srp\",\"span\":[4100,4100],\"start\":{\"line\":2,\"column\":1},\"end\":{\"line\":2,\"column\":1}}}",
        "{\"message\":\"inside CRLF\",\"location\":{\"path\":\"lib.srp\",\"span\":[4099,4099],\"start\":{\"line\":1,\"column\":4097},\"end\":{\"line\":1,\"column\":4097}}}",
        "{\"message\":\"inside scalar\",\"location\":null}",
    ] {
        assert!(record.contains(expected), "missing {expected}: {record}");
    }
}
