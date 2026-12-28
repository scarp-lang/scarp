//! Manifest-rooted graph inspection must not depend on the process directory
//! and import routes must retain authored paths rather than resolved names.
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Sandbox(PathBuf);

impl Sandbox {
    fn new() -> Self {
        // Keep this small generated project on the same filesystem as the test.
        let parent = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        fs::create_dir_all(&parent).unwrap();
        loop {
            let root = parent.join(format!(
                "module-manifest-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&root) {
                Ok(()) => return Self(root),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("could not create project fixture: {error}"),
            }
        }
    }

    fn dir(&self, name: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::create_dir_all(&path).unwrap();
        path
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write(root: &Path, relative: &str, text: &str) {
    let path = root.join(relative);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn inspect(directory: &Path, target: &Path, options: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(["inspect", "modules", "--no-color"])
        .args(options)
        .arg(target)
        .current_dir(directory)
        .output()
        .unwrap()
}

fn json(output: Output) -> String {
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.starts_with('{') && stdout.ends_with("}\n"),
        "{stdout}"
    );
    stdout
}

fn rejected(output: Output) -> String {
    assert!(!output.status.success(), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(!output.stderr.is_empty(), "{output:?}");
    String::from_utf8(output.stderr).unwrap()
}

const MODERN: &str = r#"project "module oracle" {
    version: "1.0.0"
    entry: "app/deep/launch.srp"
    type: "application"
}
"#;
const LEGACY: &str = "scarp-project: 1\nname: module oracle\nentry: app/deep/launch.srp\n";

fn populate(root: &Path) {
    write(
        root,
        "app/deep/launch.srp",
        "// पानी 🙂\r\nimport \"../adapter.srp\" as adapter;\r\nprint(1/0);",
    );
    write(
        root,
        "app/adapter.srp",
        "import \"../shared/café.srp\" as quality;\r\npub bind fuel = quality.value;",
    );
    write(root, "shared/café.srp", "pub bind value = 42;");
    // A successful default-file fallback would hide a broken manifest.
    write(root, "main.srp", "print(\"wrong entry sentinel\");");
}

fn check_redaction(report: &str, user_tree: &Path, other_tree: &Path) {
    for directory in [user_tree, other_tree] {
        let path = directory.to_str().unwrap();
        let normalized = path.replace('\\', "/");
        assert!(!report.contains(path), "{report}");
        assert!(!report.contains(&path.replace('\\', "\\\\")), "{report}");
        assert!(!report.contains(&normalized), "{report}");
    }
    assert!(!report.contains("wrong entry sentinel"), "{report}");
}

#[test]
fn both_manifest_formats_use_the_project_root_from_any_working_directory() {
    let sandbox = Sandbox::new();
    let other = sandbox.dir("unrelated cwd");
    write(&other, "shared/café.srp", "not even a valid program @");
    write(&other, "app/adapter.srp", "also invalid @");
    let modern = sandbox.dir("modern nested world");
    let legacy = sandbox.dir("legacy nested world");
    write(&modern, "scarp.project", MODERN);
    write(&legacy, "Scarp.project", LEGACY);
    for root in [&modern, &legacy] {
        populate(root);
        let inventory = json(inspect(&other, root, &["--json"]));
        assert_eq!(inventory, json(inspect(root, Path::new("."), &["--json"])));
        let portable = inventory.replace("\\\\", "/");
        for expected in ["app/deep/launch.srp", "app/adapter.srp", "shared/café.srp"] {
            assert!(portable.contains(expected), "{inventory}");
        }
        assert!(portable.contains(root.to_str().unwrap().replace('\\', "/").as_str()));

        let route = json(inspect(&other, root, &["--why=2", "--json"]));
        assert!(route.contains("\"source\":0,\"target\":2"), "{route}");
        for literal in [
            "\"path\":\"../adapter.srp\",\"alias\":\"adapter\"",
            "\"path\":\"../shared/café.srp\",\"alias\":\"quality\"",
        ] {
            assert!(route.contains(literal), "{route}");
        }
        check_redaction(&route, root, &other);
        let impact = json(inspect(&other, root, &["--affected=2", "--json"]));
        assert!(
            impact.contains("\"rebuild_waves\":[[2],[1],[0]]"),
            "{impact}"
        );
        assert!(
            impact.contains("\"source\":1,\"distance\":1,\"name\":\""),
            "{impact}"
        );
        assert!(impact.replace("\\\\", "/").contains("/app/adapter.srp\""));
    }
}

#[test]
fn malformed_manifest_never_uses_an_existing_default_file_or_plain_directory() {
    let sandbox = Sandbox::new();
    let caller = sandbox.dir("cwd");
    for (case, manifest, expected) in [
        (
            "bad-version",
            MODERN.replace("1.0.0", "not-a-version"),
            "version",
        ),
        (
            "missing-entry",
            MODERN.replace("app/deep/launch.srp", "missing.srp"),
            "missing.srp",
        ),
        (
            "outside-entry",
            MODERN.replace("app/deep/launch.srp", "../outside.srp"),
            "entry",
        ),
    ] {
        let root = sandbox.dir(case);
        populate(&root);
        write(&sandbox.0, "outside.srp", "print(42);");
        write(&root, "scarp.project", &manifest);
        let error = rejected(inspect(&caller, &root, &["--affected=0", "--json"]));
        assert!(error.contains(expected), "{case}: {error}");
        assert!(!error.contains("scarp.module-impact"), "{case}: {error}");
    }
    let root = sandbox.dir("directory-manifest");
    populate(&root);
    fs::create_dir(root.join("scarp.project")).unwrap();
    let error = rejected(inspect(&caller, &root, &["--json"]));
    assert!(error.contains("ordinary file"), "{error}");
}

#[test]
fn an_import_can_leave_the_entry_directory_but_not_the_project_root() {
    let sandbox = Sandbox::new();
    let root = sandbox.dir("trusted");
    let outside = sandbox.dir("outside");
    write(&outside, "decoy.srp", "pub bind value = 42;");
    write(&root, "scarp.project", MODERN);
    populate(&root);
    let manifest_success = json(inspect(&outside, &root, &["--json"]));
    assert!(
        manifest_success.contains("shared/café.srp"),
        "{manifest_success}"
    );
    // A project target enables its own trusted root. A source-file target
    // deliberately grants only the containing directory.
    let direct_failure = rejected(inspect(
        &outside,
        &root.join("app/deep/launch.srp"),
        &["--json"],
    ));
    assert!(
        direct_failure.contains("escapes the trusted source root"),
        "{direct_failure}"
    );

    write(
        &root,
        "app/adapter.srp",
        "// café\r\nimport \"../../outside/decoy.srp\" as escaped;",
    );
    let error = rejected(inspect(&outside, &root, &["--affected=0", "--json"]));
    assert!(error.contains("escapes the trusted source root"), "{error}");
    assert!(
        error.replace('\\', "/").contains("app/adapter.srp:2:8"),
        "{error}"
    );
    assert!(
        error.replace('\\', "/").contains("app/deep/launch.srp:2:8"),
        "{error}"
    );
    assert!(error.contains("imported from here"), "{error}");
}
