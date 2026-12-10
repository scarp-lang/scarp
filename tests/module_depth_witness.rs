use scarp::{
    diagnostics::DiagnosticKind,
    modules::{self, MemorySourceLoader, ModuleDiagnostic, ModuleLimits},
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

fn add(loader: &mut MemorySourceLoader, path: &str, code: &str) {
    loader.insert(path, code).unwrap();
}

fn memory_order(reused_first: bool, maximum: usize) -> ModuleDiagnostic {
    let mut loader = MemorySourceLoader::new();
    let direct = "import \"first.srp\" as direct;";
    let via = "import \"via.srp\" as via;";
    let entry = if reused_first {
        format!("{direct}\n{via}")
    } else {
        format!("{via}\n{direct}")
    };
    add(&mut loader, "entry.srp", &entry);
    add(&mut loader, "via.srp", "import \"first.srp\" as first;");
    add(&mut loader, "first.srp", "import \"middle.srp\" as middle;");
    add(&mut loader, "middle.srp", "import \"last.srp\" as last;");
    add(&mut loader, "last.srp", "pub bind sample = 42;");
    modules::compile_with_loader(
        "entry.srp",
        &loader,
        ModuleLimits {
            max_depth: maximum,
            ..ModuleLimits::default()
        },
    )
    .unwrap_err()
}

fn component(error: &ModuleDiagnostic, span: scarp::diagnostics::Span) -> (&str, &str) {
    let location = error.sources.locate_span(span).unwrap();
    let file = &error.sources.files()[location.source];
    let source = error.sources.source(location.source).unwrap();
    (&file.name, &source[location.span.start..location.span.end])
}

#[test]
fn reused_and_new_dependencies_report_the_file_that_crosses_the_limit() {
    for reused_first in [true, false] {
        let error = memory_order(reused_first, 3);
        assert_eq!(error.diagnostic.kind, DiagnosticKind::ModuleLimit);
        assert_eq!(
            component(&error, error.diagnostic.span),
            ("middle.srp", "\"last.srp\"")
        );
        let trace: Vec<_> = error
            .diagnostic
            .related
            .iter()
            .map(|note| component(&error, note.span))
            .collect();
        assert_eq!(
            trace,
            [
                ("entry.srp", "\"via.srp\""),
                ("via.srp", "\"first.srp\""),
                ("first.srp", "\"middle.srp\""),
            ]
        );
    }
}

#[test]
fn a_zero_limit_reports_only_the_entry_edge_and_cycles_keep_their_diagnostic() {
    let error = memory_order(false, 0);
    assert_eq!(
        component(&error, error.diagnostic.span),
        ("entry.srp", "\"via.srp\"")
    );
    assert!(error.diagnostic.related.is_empty());

    let mut loader = MemorySourceLoader::new();
    add(&mut loader, "entry.srp", "import \"entry.srp\" as again;");
    let cycle = modules::load(
        "entry.srp",
        &loader,
        ModuleLimits {
            max_depth: 0,
            ..ModuleLimits::default()
        },
    )
    .unwrap_err();
    assert_eq!(cycle.diagnostic.kind, DiagnosticKind::ModuleCycle);
}

static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "scarp-depth-witness-{}-{serial}",
            std::process::id()
        ));
        fs::create_dir(&directory).unwrap();
        Self(directory)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn verify(root: &Path, json: bool) -> String {
    let executable = env!("CARGO_BIN_EXE_scarp");
    let process = Command::new(executable)
        .arg("verify")
        .arg(if json {
            "--diagnostic-format=json"
        } else {
            "--diagnostic-format=text"
        })
        .current_dir(root)
        .arg("entry.srp")
        .output()
        .unwrap();
    assert_eq!(process.status.code(), Some(1), "{process:?}");
    assert!(process.stdout.is_empty(), "{process:?}");
    String::from_utf8(process.stderr).unwrap()
}

#[test]
fn cli_depth_witness_is_bounded_and_keeps_the_order_of_real_import_edges() {
    let fixture = Fixture::new();
    for i in 0..31 {
        fs::write(
            fixture.0.join(format!("node{i}.srp")),
            format!("import \"node{}.srp\" as next;", i + 1),
        )
        .unwrap();
    }
    fs::write(fixture.0.join("node31.srp"), "pub bind endpoint = 7;").unwrap();
    fs::write(fixture.0.join("via.srp"), "import \"node0.srp\" as nested;").unwrap();
    for text in [
        "import \"node0.srp\" as direct; import \"via.srp\" as branch;",
        "import \"via.srp\" as branch; import \"node0.srp\" as direct;",
    ] {
        fs::write(fixture.0.join("entry.srp"), text).unwrap();
        let json = verify(&fixture.0, true);
        let (primary, related) = json.split_once("\"related\":").unwrap();
        assert!(primary.contains("node30.srp"));
        assert!(primary.contains("\"code\":\"E0040\""));
        let mut cursor = 0;
        for i in 22..30 {
            let suffix = format!("node{i}.srp");
            cursor += related[cursor..].find(&suffix).unwrap() + suffix.len();
        }
        assert_eq!(
            related
                .matches("this import leads to the depth limit")
                .count(),
            8
        );
        assert!(!related.contains("node21.srp"));
        let plain = verify(&fixture.0, false);
        assert!(
            plain.lines().nth(1).unwrap().contains("node30.srp:1:8"),
            "{plain}"
        );
        assert_eq!(plain.matches(" = note: ").count(), 8);
    }
}
