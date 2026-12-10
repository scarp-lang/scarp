use scarp::diagnostics::{location, Diagnostic, DiagnosticKind, Location, LocationTracker, Span};

/// The reference splits physical lines independently of either compiler scanner.
fn expected(source: &str, offset: usize) -> Location {
    let mut offset = offset.min(source.len());
    while !source.is_char_boundary(offset) {
        offset -= 1;
    }
    let mut start = 0;
    let mut line = 1;
    let mut remaining = source;
    while let Some(delimiter) = remaining.find(['\r', '\n']) {
        let delimiter_bytes = if remaining[delimiter..].starts_with("\r\n") {
            2
        } else {
            1
        };
        let after = start + delimiter + delimiter_bytes;
        if after > offset {
            break;
        }
        start = after;
        line += 1;
        remaining = &source[start..];
    }
    Location {
        line,
        column: source[start..offset].chars().count() + 1,
    }
}

#[test]
fn random_and_sequential_coordinates_agree_on_mixed_unicode_lines() {
    let prefixes = ["", "\u{feff}", "a\t", "🌦"];
    let endings = ["\n", "\r", "\r\n", "\r\r\n", "\n\r"];
    for prefix in prefixes {
        for left in endings {
            for right in endings {
                let source = format!("{prefix}क{left}{right}é{right}葉{left}🌦");
                let mut tracker = LocationTracker::new(&source);
                for offset in (0..=source.len() + 2).chain((0..=source.len()).rev()) {
                    let want = expected(&source, offset);
                    assert_eq!(location(&source, offset), want, "{source:?}:{offset}");
                    assert_eq!(tracker.at(offset), want, "{source:?}:{offset}");
                }
            }
        }
    }
}

#[test]
fn rendering_uses_only_the_affected_line_and_keeps_original_byte_spans() {
    let source = "// προηγούμενο\r\n// पूर्व\r\t🌍@\r// बाद\n";
    let start = source.find('@').unwrap();
    let diagnostic = Diagnostic::new(
        DiagnosticKind::InvalidCharacter,
        Span::new(start, start + 1),
        "example",
    )
    .with_related(Span::new(0, 2), "other line");
    let plain = diagnostic.render("mixed.srp", source);
    assert!(plain.contains(" --> mixed.srp:3:3\n"), "{plain}");
    assert!(plain.contains("3 |     🌍@\n  |      ^"), "{plain}");
    assert!(!plain.contains("पूर्व") && !plain.contains("बाद"), "{plain}");

    let mut json = Vec::new();
    diagnostic
        .write_json("mixed.srp", source, &mut json)
        .unwrap();
    let value = String::from_utf8(json).unwrap();
    let primary = format!(
        "\"primary\":{{\"path\":\"mixed.srp\",\"span\":[{start},{}],\"start\":{{\"line\":3,\"column\":3}},\"end\":{{\"line\":3,\"column\":4}}}}",
        start + 1
    );
    assert!(value.contains(&primary), "{value}");
    assert!(value.contains("\"span\":[0,2],\"start\":{\"line\":1,\"column\":1}"));
}

#[test]
fn endpoints_inside_crlf_and_after_trailing_cr_have_defined_excerpts() {
    let source = "é\r\nsecond\r";
    let at_lf = "é\r".len();
    let location_in_crlf = location(source, at_lf);
    assert_eq!(location_in_crlf, Location { line: 1, column: 3 });
    let note = |offset| {
        Diagnostic::new(
            DiagnosticKind::InvalidCharacter,
            Span::new(offset, offset),
            "example",
        )
        .render("line.srp", source)
    };
    let at_lf_report = note(at_lf);
    assert!(at_lf_report.contains("1 | é\n  |  ^"), "{at_lf_report}");
    let at_eof = note(source.len());
    assert!(at_eof.contains(" --> line.srp:3:1\n"), "{at_eof}");
    assert!(at_eof.ends_with("3 | \n  | ^"), "{at_eof}");
}
