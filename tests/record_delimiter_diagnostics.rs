//! Exercise record syntax through the real inspector in both diagnostic formats.
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "scarp-record-delimiter-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn run(&self, source: &str, json: bool) -> Output {
        let path = self.0.join("fixture.srp");
        fs::write(&path, source).unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_scarp"));
        child.args(["inspect", "ast"]);
        if json {
            child.arg("--diagnostic-format=json");
        }
        child.arg(path).output().unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stderr(output: Output) -> String {
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn mismatched_record_braces_keep_primary_and_unicode_crlf_opening_coordinates() {
    let fixture = Fixture::new();
    let header = "// caf\u{e9}\r\n";
    for (context, case) in [
        ("declaration", "record Point { x: integer ]"),
        ("declaration", "record Point { x: integer, ]"),
        ("literal", "bind a = new Point { x: 1 ]"),
        ("literal", "bind a = new Point { x: 1, ]"),
    ] {
        let source = format!("{header}{case}");
        let open_column = case.find('{').unwrap();
        let open = header.len() + open_column;
        let bad = source.rfind(']').unwrap();
        let note = format!("this opens the record {context}");
        let json = stderr(fixture.run(&source, true));
        assert!(json.contains("\"code\":\"E0004\""), "{json}");
        assert!(
            json.contains(&format!(",\"span\":[{bad},{}],", bad + 1)),
            "{json}"
        );
        let related = json.split("\"related\":[").nth(1).unwrap();
        assert!(
            related.starts_with(&format!("{{\"message\":\"{note}\"")),
            "{json}"
        );
        assert!(
            related.contains(&format!(
                ",\"span\":[{open},{}],\"start\":{{\"line\":2,\"column\":{}}}",
                open + 1,
                open_column + 1,
            )),
            "{json}"
        );
        let text = stderr(fixture.run(&source, false));
        assert!(
            text.contains("expected '}', found ]") && text.contains(&note),
            "{text}"
        );
    }
}

#[test]
fn record_eof_after_empty_fields_or_trailing_comma_keeps_the_opener() {
    let fixture = Fixture::new();
    for (context, source) in [
        ("declaration", "record Point {"),
        ("declaration", "record Point { x: integer,"),
        ("literal", "bind a = new Point {"),
        ("literal", "bind a = new Point { x: 1,"),
    ] {
        let json = stderr(fixture.run(source, true));
        let end = source.len();
        assert!(
            json.contains(&format!(",\"span\":[{end},{end}],")),
            "{json}"
        );
        assert!(
            json.contains(&format!("this opens the record {context}")),
            "{json}"
        );
    }
}

#[test]
fn field_interior_diagnostics_and_valid_forms_are_unchanged() {
    let fixture = Fixture::new();
    let interior = stderr(fixture.run("record Point { x ]", true));
    assert!(interior.contains("after the field name"), "{interior}");
    assert!(
        !interior.contains("this opens the record declaration"),
        "{interior}"
    );

    let valid = fixture.run(
        "record Point { x: integer, } bind p = new Point { x: 1, };",
        true,
    );
    assert!(valid.status.success(), "{valid:?}");
    assert!(valid.stderr.is_empty() && !valid.stdout.is_empty());
}

#[test]
fn nested_record_diagnostic_uses_innermost_opener_and_scalar_column() {
    let fixture = Fixture::new();
    // Distinguish bytes from scalar columns on the very line with both openers.
    let line = "bind a = new Outer { name: \"\u{732b}\", inner: new Inner { x: 1 ]";
    let source = format!("// nested record\r\n{line}");
    let open = source.rfind('{').unwrap();
    let bad = source.rfind(']').unwrap();
    let column = line[..line.rfind('{').unwrap()].chars().count() + 1;
    let json = stderr(fixture.run(&source, true));
    assert!(
        json.contains(&format!(",\"span\":[{bad},{}],", bad + 1)),
        "{json}"
    );
    let related = json.split_once("\"related\":[").unwrap().1;
    assert!(
        related.starts_with("{\"message\":\"this opens the record literal\""),
        "{json}"
    );
    assert!(
        related.contains(&format!(
            ",\"span\":[{open},{}],\"start\":{{\"line\":2,\"column\":{column}}}",
            open + 1
        )),
        "{json}"
    );
    let text = stderr(fixture.run(&source, false));
    assert!(text.contains("expected '}', found ]"), "{text}");
    assert_eq!(text.matches("this opens the record literal").count(), 1);
}

#[test]
fn valid_nested_records_do_not_attach_spurious_closer_diagnostics() {
    let fixture = Fixture::new();
    for source in [
        "bind a = new Outer { inner: new Inner {} };",
        "bind a = new Outer { inner: new Inner { x: 1, }, };",
        "bind a = new Outer { inner: new Inner { x: 1 }, name: \"\u{732b}\" };",
    ] {
        for json in [false, true] {
            let output = fixture.run(source, json);
            assert!(output.status.success(), "{source}: {output:?}");
            assert!(output.stderr.is_empty(), "{source}: {output:?}");
            assert!(!output.stdout.is_empty(), "{source}: {output:?}");
        }
    }
}
