//! Executable-level checks for filesystem programs, including those launched
//! by editors or scripts whose working directory differs from the source root.

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Workspace(PathBuf);

impl Workspace {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "scarp alpha10 workflow {}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, relative: &str, source: &str) -> PathBuf {
        let path = self.0.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, source).unwrap();
        path
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn invoke(cwd: &Path, mode: &str, entry: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .current_dir(cwd)
        .arg(mode)
        .arg(entry)
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

#[test]
fn nested_imports_resolve_beside_each_importer_not_caller_or_entry() {
    let workspace = Workspace::new();
    let entry = workspace.write(
        "source tree/main file.srp",
        "import \"lib/outer.srp\" as outer; print(outer.value);",
    );
    workspace.write(
        "source tree/lib/outer.srp",
        "import \"inner.srp\" as inner; pub bind value = inner.value;",
    );
    workspace.write("source tree/lib/inner.srp", "pub bind value = \"actual\";");
    workspace.write("source tree/inner.srp", "pub bind value = \"entry decoy\";");
    workspace.write("launch dir/inner.srp", "pub bind value = \"cwd decoy\";");
    workspace.write(
        "launch dir/lib/outer.srp",
        "pub bind value = \"other outer\";",
    );
    let cwd = workspace.0.join("launch dir");
    let relative = Path::new("..").join("source tree").join("main file.srp");

    for path in [&entry, &relative] {
        for mode in ["exec", "run", "verify", "check"] {
            let output = invoke(&cwd, mode, path);
            assert_eq!(output.status.code(), Some(0), "{mode} {path:?}: {output:?}");
            let expected: &[u8] = if matches!(mode, "exec" | "run") {
                b"actual\n"
            } else {
                b""
            };
            assert_eq!(output.stdout, expected, "{mode} {path:?}");
            assert!(output.stderr.is_empty(), "{mode} {path:?}: {output:?}");
        }
    }
}

#[test]
fn imported_assertion_failure_is_atomic_and_repair_restores_execution() {
    let workspace = Workspace::new();
    let entry = workspace.write(
        "src/main.srp",
        "import \"lib.srp\" as lib; print(\"not committed\"); eprint(\"also not committed\"); print(lib.work());",
    );
    workspace.write(
        "src/lib.srp",
        "pub funcra work() -> integer { assert(false, \"deliberate failure\"); return 7; }",
    );

    // Verify resolves the entire import but deliberately does not evaluate
    // runtime statements. Legacy check evaluates with output suppressed.
    let verified = invoke(&workspace.0, "verify", &entry);
    assert_eq!(verified.status.code(), Some(0), "{verified:?}");
    assert!(verified.stdout.is_empty() && verified.stderr.is_empty());

    for mode in ["exec", "run", "check"] {
        let output = invoke(&workspace.0, mode, &entry);
        assert_eq!(output.status.code(), Some(1), "{mode}: {output:?}");
        assert!(output.stdout.is_empty(), "{mode}: {output:?}");
        let diagnostic = String::from_utf8(output.stderr).unwrap();
        assert!(diagnostic.contains("error[E0065]"), "{mode}: {diagnostic}");
        assert!(diagnostic.contains("lib.srp"), "{mode}: {diagnostic}");
        assert!(
            diagnostic.contains("deliberate failure"),
            "{mode}: {diagnostic}",
        );
        // Source excerpts can quote the program; only emitted output would
        // appear as a complete, unadorned line.
        assert!(
            !diagnostic.lines().any(|line| line == "also not committed"),
            "{mode}: {diagnostic}",
        );
    }

    workspace.write(
        "src/lib.srp",
        "pub funcra work() -> integer { assert(true); return 7; }",
    );
    let executed = invoke(&workspace.0, "exec", &entry);
    assert_eq!(executed.status.code(), Some(0), "{executed:?}");
    assert_eq!(executed.stdout, b"not committed\n7\n");
    assert_eq!(executed.stderr, b"also not committed\n");
}
