use scarp::modules::{compile_with_loader, MemorySourceLoader, ModuleLimits};
use std::process::Command;

#[test]
fn impact_chooses_the_smallest_shortest_hop_even_with_multiple_imports() {
    let mut loader = MemorySourceLoader::new();
    for (name, text) in [
        (
            "main.srp",
            r#"import "right.srp" as r; import "left.srp" as l; import "long.srp" as b; print(0);"#,
        ),
        (
            "right.srp",
            r#"import "change.srp" as target; import "change.srp" as duplicate; pub bind n=1;"#,
        ),
        (
            "left.srp",
            r#"import "change.srp" as target; pub bind n=1;"#,
        ),
        ("long.srp", r#"import "left.srp" as l; pub bind n=1;"#),
        ("change.srp", "pub bind n=1;"),
    ] {
        loader.insert(name, text).unwrap();
    }
    let graph = compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap();
    let id = |name| {
        graph
            .sources()
            .files()
            .iter()
            .position(|file| file.name == name)
            .unwrap()
    };
    let (main, left, right, longer, changed) = (
        id("main.srp"),
        id("left.srp"),
        id("right.srp"),
        id("long.srp"),
        id("change.srp"),
    );
    let impact = graph.module_impact(changed).unwrap();
    let mut output = Vec::new();
    graph
        .write_module_impact_json(changed, &impact, &mut output)
        .unwrap();
    let json = String::from_utf8(output).unwrap();
    let smallest = left.min(right);
    for (origin, name, distance, next_hop) in [
        (main, "main.srp", 2, smallest),
        (left, "left.srp", 1, changed),
        (right, "right.srp", 1, changed),
        (longer, "long.srp", 2, left),
    ] {
        assert!(json.contains(&format!(
            "{{\"source\":{origin},\"distance\":{distance},\"name\":\"{name}\",\"next_hop\":{next_hop}}}"
        )), "{json}");
    }
    assert!(json.contains("\"next_hop\":null"));
}

#[test]
fn cli_exposes_the_same_witness_in_json_and_text() {
    let run = |format| {
        let output = Command::new(env!("CARGO_BIN_EXE_scarp"))
            .args(["inspect", "modules", "--affected=1"])
            .args(format)
            .arg("examples/module_inspection.srp")
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout).unwrap()
    };
    assert!(run(Some("--json")).contains("\"next_hop\":1"));
    assert!(run(None).contains("1 hops via [1]"));
}
