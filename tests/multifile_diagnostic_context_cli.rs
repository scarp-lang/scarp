//! CLI-only coverage for module discovery diagnostics and source identity.
//! No external dependencies; run with the compiler's real binary.
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "scarp diagnostic café {} {}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }

    fn file(&self, path: &str, source: &str) -> PathBuf {
        let file = self.0.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, source).unwrap();
        file
    }

    fn invoke(&self, command: &str, entry: &Path, json: bool) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_scarp"));
        child.current_dir(&self.0).arg(command);
        if json {
            child.arg("--diagnostic-format=json");
        }
        child.arg(entry).output().unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).unwrap()
}

#[test]
fn missing_transitive_import_shows_the_importing_chain_without_output() {
    let work = Fixture::new();
    let entry = work.file(
        "main.srp",
        "import \"modules/middle.srp\" as middle; print(\"UNREACHABLE\");",
    );
    work.file(
        "modules/middle.srp",
        "import \"../missing.srp\" as absent; pub bind answer = 1;",
    );

    for command in ["check", "exec"] {
        let output = work.invoke(command, &entry, false);
        let diagnostic = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{command}: {diagnostic}");
        assert!(output.stdout.is_empty(), "{command} unexpectedly ran code");
        assert!(diagnostic.starts_with("error[E0038]"), "{diagnostic}");
        assert!(diagnostic.contains("middle.srp:1:"), "{diagnostic}");
        assert!(
            diagnostic.contains(" = note: imported from here"),
            "{diagnostic}"
        );
        assert!(diagnostic.contains("main.srp:1:"), "{diagnostic}");

        let output = work.invoke(command, &entry, true);
        let json = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{command}: {json}");
        assert!(output.stdout.is_empty());
        assert!(json.contains("\"schema_version\":1"), "{json}");
        assert!(json.contains("\"code\":\"E0038\""), "{json}");
        assert!(
            json.contains("\"message\":\"imported from here\""),
            "{json}"
        );
        assert!(
            json.contains("middle.srp") && json.contains("main.srp"),
            "{json}"
        );
    }
}

#[test]
fn imported_syntax_error_keeps_primary_file_and_import_site() {
    let work = Fixture::new();
    let entry = work.file(
        "main.srp",
        "import \"libs/कक्षा one.srp\" as library; print(\"UNREACHABLE\");",
    );
    work.file("libs/कक्षा one.srp", "// नमस्ते\npub bind answer = ;\n");

    for command in ["check", "exec"] {
        let output = work.invoke(command, &entry, false);
        let diagnostic = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{command}: {diagnostic}");
        assert!(output.stdout.is_empty());
        assert!(diagnostic.contains("कक्षा one.srp:2:"), "{diagnostic}");
        assert!(
            diagnostic.contains(" = note: imported from here"),
            "{diagnostic}"
        );
        assert!(diagnostic.contains("main.srp:1:"), "{diagnostic}");
    }
}

#[test]
fn imported_type_error_reports_imported_location_without_running() {
    let work = Fixture::new();
    let entry = work.file(
        "main.srp",
        "import \"libs/मूल्य with space.srp\" as lib; print(\"UNREACHABLE\");",
    );
    work.file(
        "libs/मूल्य with space.srp",
        "// café\npub bind answer: integer = true;\n",
    );

    for command in ["check", "exec"] {
        let output = work.invoke(command, &entry, false);
        let diagnostic = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{command}: {diagnostic}");
        assert!(output.stdout.is_empty());
        assert!(diagnostic.contains("मूल्य with space.srp:2:"), "{diagnostic}");
    }
}

#[test]
fn valid_import_in_a_unicode_space_path_preserves_successful_cli_output() {
    let work = Fixture::new();
    let entry = work.file(
        "main.srp",
        "import \"libs/मूल्य with space.srp\" as lib; print(lib.answer);",
    );
    work.file("libs/मूल्य with space.srp", "pub bind answer = 42;");

    for command in ["check", "exec"] {
        let output = work.invoke(command, &entry, false);
        assert!(output.status.success(), "{}", stderr(&output));
        assert!(output.stderr.is_empty());
        let expected: &[u8] = if command == "exec" { b"42\n" } else { b"" };
        assert_eq!(output.stdout, expected);
    }
}
