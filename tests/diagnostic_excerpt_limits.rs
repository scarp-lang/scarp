use scarp::diagnostics::{Diagnostic, DiagnosticKind, Span};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn diagnostic(start: usize, end: usize) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::UnexpectedToken,
        Span::new(start, end),
        "example",
    )
}

#[test]
fn exact_window_edges_keep_complete_unicode_scalars_and_use_only_needed_markers() {
    for left in [0, 119, 120, 121, 1000] {
        for right in [0, 118, 119, 120, 1000] {
            let source = format!(
                "previous\r\n{}@{}\rnext",
                "🌄".repeat(left),
                "क".repeat(right)
            );
            let start = source.find('@').unwrap();
            let text = diagnostic(start, start + 1).render_compact("clip.srp", &source);
            let earlier = if left > 120 { "..." } else { "" };
            let later = if right > 119 { "..." } else { "" };
            let snippet = format!(
                "2 | {earlier}{}@{}{later}",
                "🌄".repeat(left.min(120)),
                "क".repeat(right.min(119))
            );
            let underline = format!("  | {}^", " ".repeat(earlier.len() + left.min(120)));
            let lines: Vec<_> = text.lines().collect();
            assert_eq!(lines[1], format!(" --> clip.srp:2:{}", left + 1));
            assert_eq!(lines[3], snippet);
            assert_eq!(lines[4], underline);
            assert_eq!(lines.len(), 5);
        }
    }
}

#[test]
fn clipping_handles_escaped_controls_tabs_and_carets_for_wide_spans() {
    let source = format!(
        "discard-left{}\t{}\u{7f}é{}\r\nnext",
        "l".repeat(200),
        "प".repeat(40),
        "r".repeat(100_000),
    );
    let start = source.find('\u{7f}').unwrap();
    let text = diagnostic(start, usize::MAX).render_compact("width.srp", &source);
    let displayed = format!(
        "1 | ...{}    {}\\u{{7f}}é{}...",
        "l".repeat(79),
        "प".repeat(40),
        "r".repeat(118)
    );
    let underline = format!(
        "  | {}{}",
        " ".repeat(3 + 79 + 4 + 40),
        "^".repeat(6 + 1 + 118)
    );
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines[3], displayed);
    assert_eq!(lines[4], underline);
    assert!(text.len() < 1024);
    assert!(!text.contains("discard-left"));
    assert!(!text.contains("next"));
    assert!(!text.contains('\u{7f}'));
    assert!(!text.contains('\t'));
    let full = diagnostic(start, usize::MAX).render("width.srp", &source);
    assert!(
        full.contains("discard-left"),
        "full Rust API preserves the entire excerpt"
    );
    assert!(full.ends_with(&"^".repeat(100_007)));
}

#[test]
fn clamping_preserves_carets_inside_crlf_multibyte_scalars_and_at_eof() {
    let prefix = "é".repeat(121);
    let source = format!("{prefix}\r\n🌇");
    let lf = prefix.len() + 1;
    let at_lf = diagnostic(lf, source.len()).render_compact("edge.srp", &source);
    assert!(at_lf.contains(" --> edge.srp:1:123\n"), "{at_lf}");
    assert!(
        at_lf.ends_with(&format!(
            "1 | ...{}\n  | {}^",
            "é".repeat(120),
            " ".repeat(123)
        )),
        "{at_lf}"
    );
    let at_multi = diagnostic(lf + 2, lf + 3).render_compact("edge.srp", &source);
    assert!(at_multi.contains(" --> edge.srp:2:1\n"), "{at_multi}");
    assert!(at_multi.ends_with("2 | 🌇\n  | ^"), "{at_multi}");
    let at_eof = diagnostic(usize::MAX, 0).render_compact("edge.srp", &source);
    assert!(at_eof.contains(" --> edge.srp:2:2\n"), "{at_eof}");
    assert!(at_eof.ends_with("2 | 🌇\n  |  ^"), "{at_eof}");
}

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("scarp-diagnostic-excerpt-{}", std::process::id()));
        fs::create_dir(&path).expect("create isolated fixture");
        Self(path)
    }
    fn write(&self, name: &str, source: &str) {
        fs::write(self.0.join(name), source).expect("write fixture");
    }
    fn run(&self, subcommand: &str, path: &str, json: bool) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_scarp"));
        command.current_dir(&self.0).arg(subcommand);
        if json {
            command.arg("--diagnostic-format=json");
        }
        command
            .arg(Path::new(path))
            .output()
            .expect("run Scarp CLI")
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn cli_clips_at_primary_and_importer_but_keeps_exact_json_bytes_and_coordinates() {
    let fixture = Fixture::new();
    let root_prefix = format!("/*{}*/ ", "x".repeat(5000));
    let root = format!("{root_prefix}import \"leaf.srp\" as leaf;");
    let prefix = format!(
        "{}/*discard{}*/ ",
        "// previous\r\n".repeat(300),
        "葉".repeat(12_000)
    );
    let suffix = format!(" /*{}discard*/\r\n", "🪶".repeat(8000));
    let leaf = format!("{prefix}@{suffix}");
    fixture.write("main.srp", &root);
    fixture.write("leaf.srp", &leaf);
    for command in ["verify", "tokens"] {
        let name = if command == "verify" {
            "main.srp"
        } else {
            "leaf.srp"
        };
        let result = fixture.run(command, name, false);
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        let text = String::from_utf8(result.stderr).unwrap();
        assert!(text.contains("leaf.srp:301:12013\n"), "{text}");
        assert!(!text.contains("discard"), "{text}");
        assert!(text.contains("@ /*"), "{text}");
        assert!(text.len() < 1800, "{} bytes: {text}", text.len());
        assert_eq!(
            text.contains("this import loads the failing module"),
            command == "verify",
            "{text}"
        );
        if command == "verify" {
            assert!(text.contains("main.srp:1:5013\n"), "{text}");
            assert!(text.contains("import \"leaf.srp\" as leaf;"), "{text}");
        }

        let result = fixture.run(command, name, true);
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        let json = String::from_utf8(result.stderr).unwrap();
        let span = format!("\"span\":[{},{}]", prefix.len(), prefix.len() + 1);
        assert!(json.contains(&span), "{json}");
        assert!(
            json.contains("\"start\":{\"line\":301,\"column\":12013}"),
            "{json}"
        );
        assert!(!json.contains("discard"), "{json}");
    }
}
