use scarp::modules::{compile_with_loader, MemorySourceLoader, ModuleLimits, ModuleProgram};
use std::io::{self, Write};
use std::process::{Command, Output};

fn fixture() -> ModuleProgram {
    let mut loader = MemorySourceLoader::new();
    // The direct shortcut to core also reaches existing transitive imports.
    loader
        .insert(
            "main.srp",
            r#"import "left.srp" as left;
            import "right.srp" as right;
            import "core.srp" as core;
            import "unrelated.srp" as unrelated;
            print(1/0);"#,
        )
        .unwrap();
    for name in ["left.srp", "right.srp"] {
        loader
            .insert(
                name,
                r#"import "core.srp" as core;
                import "core.srp" as alternate;
                pub bind value=1;"#,
            )
            .unwrap();
    }
    loader
        .insert(
            "core.srp",
            r#"import "leaf.srp" as leaf; pub bind value=1;"#,
        )
        .unwrap();
    loader.insert("leaf.srp", "pub bind value=1;").unwrap();
    loader.insert("unrelated.srp", "pub bind value=2;").unwrap();
    compile_with_loader("main.srp", &loader, ModuleLimits::default()).unwrap()
}

fn id(program: &ModuleProgram, name: &str) -> usize {
    program
        .sources()
        .files()
        .iter()
        .position(|file| file.name == name)
        .expect("module in fixture")
}

#[test]
fn impact_deduplicates_parallel_imports_and_orders_shortest_distances() {
    let graph = fixture();
    let main = id(&graph, "main.srp");
    let left = id(&graph, "left.srp");
    let right = id(&graph, "right.srp");
    let core = id(&graph, "core.srp");
    let leaf = id(&graph, "leaf.srp");

    let mut equally_close = [left, right, main];
    equally_close.sort_unstable();
    assert_eq!(
        graph.module_impact(core),
        Some(
            std::iter::once((core, 0))
                .chain(equally_close.iter().map(|&source| (source, 1)))
                .collect()
        )
    );
    assert_eq!(
        graph.module_impact(leaf),
        Some(
            std::iter::once((leaf, 0))
                .chain(std::iter::once((core, 1)))
                .chain(equally_close.iter().map(|&source| (source, 2)))
                .collect()
        )
    );
    assert_eq!(graph.module_impact(main), Some(vec![(main, 0)]));
    assert_eq!(graph.module_impact(usize::MAX), None);
    let mut middle_wave = vec![left, right];
    middle_wave.sort_unstable();
    // Main imports core directly, so its shortest distance is one. It must
    // still rebuild after both other imports that also depend on core.
    assert_eq!(
        graph.module_rebuild_waves(core),
        Some(vec![vec![core], middle_wave.clone(), vec![main]])
    );
    assert_eq!(
        graph.module_rebuild_waves(leaf),
        Some(vec![vec![leaf], vec![core], middle_wave, vec![main]])
    );
    assert_eq!(graph.module_rebuild_waves(main), Some(vec![vec![main]]));
    assert_eq!(graph.module_rebuild_waves(usize::MAX), None);
}

#[test]
fn impact_json_is_separate_and_never_contains_source_contents() {
    let graph = fixture();
    let main = id(&graph, "main.srp");
    let impact = graph.module_impact(main).unwrap();
    let mut json = Vec::new();
    graph
        .write_module_impact_json(main, &impact, &mut json)
        .unwrap();
    assert_eq!(
        String::from_utf8(json).unwrap(),
        format!("{{\"schema_version\":1,\"kind\":\"scarp.module-impact\",\"source\":{main},\"affected\":[{{\"source\":{main},\"distance\":0,\"name\":\"main.srp\",\"next_hop\":null}}],\"rebuild_waves\":[[{main}]]}}\n")
    );
}

#[test]
fn impact_writers_reject_mismatched_results_before_output() {
    let graph = fixture();
    let leaf = id(&graph, "leaf.srp");
    let wrong = graph.module_impact(0).unwrap();
    for supplied in [&[][..], wrong.as_slice()] {
        let mut output = Vec::new();
        for result in [
            graph.write_module_impact_text(leaf, supplied, &mut output),
            graph.write_module_impact_json(leaf, supplied, &mut output),
        ] {
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        }
        assert!(output.is_empty());
    }
}

#[test]
fn impact_output_keeps_writer_error_kind() {
    struct BrokenWriter;
    impl Write for BrokenWriter {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(io::ErrorKind::BrokenPipe))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let graph = fixture();
    let impact = graph.module_impact(0).unwrap();
    assert_eq!(
        graph
            .write_module_impact_text(0, &impact, &mut BrokenWriter)
            .unwrap_err()
            .kind(),
        io::ErrorKind::BrokenPipe
    );
    assert_eq!(
        graph
            .write_module_impact_json(0, &impact, &mut BrokenWriter)
            .unwrap_err()
            .kind(),
        io::ErrorKind::BrokenPipe
    );
}

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap()
}

#[test]
fn impact_cli_accepts_both_flag_forms_and_preserves_existing_modes() {
    let target = "examples/module_inspection.srp";
    let joined = cli(&["inspect", "modules", "--affected=1", "--json", target]);
    let split = cli(&["inspect", "modules", "--affected", "1", "--json", target]);
    assert!(joined.status.success(), "{joined:?}");
    assert!(split.status.success(), "{split:?}");
    assert!(joined.stderr.is_empty());
    assert_eq!(joined.stdout, split.stdout);
    let json = String::from_utf8(joined.stdout).unwrap();
    assert!(json.contains("\"kind\":\"scarp.module-impact\""));
    assert!(json.contains("\"source\":1,\"distance\":0"));
    assert!(json.contains("\"source\":0,\"distance\":1"));
    assert!(json.contains("\"rebuild_waves\":[[1],[0]]"));

    let human = cli(&["inspect", "modules", "--affected=0", target]);
    assert!(human.status.success(), "{human:?}");
    assert!(String::from_utf8(human.stdout)
        .unwrap()
        .contains("module impact for [0]: 1 affected"));

    let inventory = cli(&["inspect", "modules", "--json", target]);
    let route = cli(&["inspect", "modules", "--why=1", "--json", target]);
    assert!(inventory.status.success(), "{inventory:?}");
    assert!(route.status.success(), "{route:?}");
    assert!(!String::from_utf8_lossy(&inventory.stdout).contains("scarp.module-impact"));
    assert!(String::from_utf8_lossy(&route.stdout).contains("scarp.import-route"));
}

#[test]
fn impact_cli_rejects_conflicts_invalid_ids_and_the_legacy_alias() {
    let target = "examples/module_inspection.srp";
    for (options, expected) in [
        (
            vec!["--affected=0", "--affected=1"],
            "--affected cannot be repeated",
        ),
        (vec!["--affected=0", "--why=1"], "cannot be combined"),
        (vec!["--why=0", "--affected=1"], "cannot be combined"),
        (vec!["--affected="], "requires a decimal source ID"),
        (vec!["--affected", "-1"], "requires a decimal source ID"),
        (
            vec!["--affected=18446744073709551616"],
            "exceeds the supported range",
        ),
        (vec!["--affected=999"], "no module with source ID 999"),
    ] {
        let mut args = vec!["inspect", "modules"];
        args.extend(options);
        args.extend(["--diagnostic-format=json", target]);
        let output = cli(&args);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {output:?}");
        assert!(output.stdout.is_empty(), "{args:?}: {output:?}");
        let diagnostic = String::from_utf8(output.stderr).unwrap();
        assert_eq!(diagnostic.lines().count(), 1, "{diagnostic}");
        assert!(diagnostic.contains("\"schema_version\":1"), "{diagnostic}");
        assert!(diagnostic.contains(expected), "{diagnostic}");
    }

    let legacy = cli(&["modules", "--affected=0", target]);
    assert_eq!(legacy.status.code(), Some(2), "{legacy:?}");
    assert!(String::from_utf8_lossy(&legacy.stderr)
        .contains("--affected is only available for inspect modules"));
}
