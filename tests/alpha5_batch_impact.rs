//! Regression checks for multi-root, single-snapshot rebuild planning.
use scarp::modules::{compile_with_loader, MemorySourceLoader, ModuleLimits, ModuleProgram};
use std::io::{self, Write};
use std::process::{Command, Output};

fn graph(bits: u32) -> ModuleProgram {
    let mut loader = MemorySourceLoader::new();
    // The entry imports every module, so enumeration never drops a vertex.
    // Import in reverse order so discovery IDs need not follow filename order.
    let mut bit = 1;
    for i in 0..5 {
        let mut source = String::new();
        for j in ((i + 1)..5).rev() {
            if i == 0 || bits & bit != 0 {
                source.push_str(&format!("import \"lib{j}.srp\" as child{j};\n"));
                if i == 0 && j == 3 {
                    source.push_str("import \"lib3.srp\" as another;\n");
                }
            }
            if i != 0 {
                bit <<= 1;
            }
        }
        source.push_str(if i == 0 {
            "print(1 / 0);"
        } else {
            "pub bind value = 2;"
        });
        loader.insert(format!("lib{i}.srp"), source).unwrap();
    }
    compile_with_loader("lib0.srp", &loader, ModuleLimits::default()).unwrap()
}

fn id(program: &ModuleProgram, name: &str) -> usize {
    program
        .sources()
        .files()
        .iter()
        .position(|s| s.name == name)
        .unwrap()
}

#[test]
fn batch_waves_are_not_the_minimum_of_individual_rebuild_levels() {
    let program = graph(63);
    let a = id(&program, "lib1.srp");
    let d = id(&program, "lib4.srp");
    let plan = program.plan_module_impact(&[a, d, 0, a]).unwrap();
    let expected: Vec<_> = (0..5)
        .rev()
        .map(|i| vec![id(&program, &format!("lib{i}.srp"))])
        .collect();
    assert_eq!(plan.rebuild_waves(), expected);
    assert!(plan
        .witnesses()
        .any(|(file, distance, next)| file == a && distance == 0 && next.is_none()));
    assert_eq!(plan.changed().len(), 3);
    assert_eq!(plan.witnesses().len(), 5);
    let mut human = Vec::new();
    plan.write_text(&mut human).unwrap();
    let human = String::from_utf8(human).unwrap();
    assert!(human.starts_with("module impact for [0]"));
    assert!(human.ends_with("wave 4: [0]\n"));
    assert!(!human.contains("print("));
}

#[test]
fn all_small_dags_agree_with_a_forward_path_oracle() {
    // For every vertex enumerate paths toward changed files, without using
    // the reverse graph, impact API, or production wave algorithm.
    fn paths(
        p: &ModuleProgram,
        roots: &[usize],
        src: usize,
    ) -> Option<(usize, Option<usize>, usize)> {
        let mut shortest = roots.contains(&src).then_some((0, None));
        let mut longest = 0;
        for edge in p.imports().iter().filter(|e| e.source == src) {
            if let Some((length, _, depth)) = paths(p, roots, edge.target) {
                let candidate = (length + 1, Some(edge.target));
                shortest = Some(shortest.map_or(candidate, |best| best.min(candidate)));
                longest = longest.max(depth + 1);
            }
        }
        shortest.map(|(length, next)| (length, next, longest))
    }

    for bits in 0..64 {
        let p = graph(bits);
        for mask in 1..32 {
            let roots: Vec<_> = (0..5).filter(|&i| mask & (1 << i) != 0).collect();
            let plan = p.plan_module_impact(&roots).unwrap();
            let mut rows = Vec::new();
            let mut waves = Vec::<Vec<usize>>::new();
            for src in 0..5 {
                if let Some((distance, via, depth)) = paths(&p, &roots, src) {
                    rows.push((src, distance, via));
                    if waves.len() <= depth {
                        waves.resize(depth + 1, Vec::new());
                    }
                    waves[depth].push(src);
                }
            }
            rows.sort_unstable_by_key(|&(src, distance, _)| (distance, src));
            assert_eq!(plan.changed().collect::<Vec<_>>(), roots);
            assert_eq!(
                plan.witnesses().collect::<Vec<_>>(),
                rows,
                "graph {bits}, mask {mask}"
            );
            assert_eq!(plan.rebuild_waves(), waves, "graph {bits}, mask {mask}");
        }
    }
}

#[test]
fn unknown_ids_and_empty_batches_never_give_partial_plans() {
    let p = graph(0);
    for bad in [&[][..], &[5], &[0, usize::MAX, 1], &[1, 2, 3, 4, 5]] {
        assert!(p.plan_module_impact(bad).is_none());
    }
}

#[test]
fn single_change_preserves_legacy_json_and_text_for_all_ids() {
    let p = graph(45);
    for i in 0..5 {
        let plan = p.plan_module_impact(&[i, i]).unwrap();
        let files = p.module_impact(i).unwrap();
        assert_eq!(plan.affected(), files);
        assert_eq!(plan.rebuild_waves(), p.module_rebuild_waves(i).unwrap());
        let (mut old, mut batch) = (Vec::new(), Vec::new());
        p.write_module_impact_json(i, &files, &mut old).unwrap();
        plan.write_json(&mut batch).unwrap();
        assert_eq!(batch, old);
        old.clear();
        batch.clear();
        p.write_module_impact_text(i, &files, &mut old).unwrap();
        plan.write_text(&mut batch).unwrap();
        assert_eq!(batch, old);
    }
}

#[test]
fn batch_writers_propagate_errors_even_after_a_partial_write() {
    struct Limited(usize);
    impl Write for Limited {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            if self.0 == 0 {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            let n = self.0.min(b.len());
            self.0 -= n;
            Ok(n)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let p = graph(21);
    let plan = p.plan_module_impact(&[2, 1]).unwrap();
    for n in [0, 15, 95] {
        assert_eq!(
            plan.write_json(&mut Limited(n)).unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(
            plan.write_text(&mut Limited(n)).unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
    }
}

fn inspect(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["inspect", "modules"])
        .args(args)
        .args([
            "--json",
            "--diagnostic-format=json",
            "examples/module_inspection.srp",
        ])
        .output()
        .unwrap()
}

#[test]
fn batch_cli_canonicalizes_duplicates_and_keeps_real_dependency_order() {
    let out = inspect(&["--affected=1,0,01"]);
    assert!(out.status.success(), "{out:?}");
    assert!(out.stderr.is_empty());
    assert_eq!(out.stdout, inspect(&["--affected", "0,1"]).stdout);
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(s.starts_with(
        r#"{"schema_version":2,"kind":"scarp.module-impact","sources":[0,1],"affected":["#
    ));
    assert_eq!(s.matches(r#""distance":0"#).count(), 2);
    assert_eq!(s.matches(r#""next_hop":null"#).count(), 2);
    assert!(s.ends_with("\"rebuild_waves\":[[1],[0]]}\n"));
    assert_eq!(
        inspect(&["--affected=01,1"]).stdout,
        inspect(&["--affected=1"]).stdout
    );
}

#[test]
fn batch_errors_identify_the_bad_field_and_never_emit_an_incomplete_report() {
    let limit = ModuleLimits::default().max_files;
    let at_limit = format!("--affected={}", "1,".repeat(limit - 1) + "1");
    assert!(inspect(&[&at_limit]).status.success());
    let over = format!("{at_limit},0");
    for (input, fragment) in [
        ("--affected=,0", "position 1"),
        ("--affected=0,", "position 2"),
        ("--affected=0,,1", "position 2"),
        ("--affected=1, 0", "position 2"),
        ("--affected=1,-2", "position 2"),
        ("--affected=0,1,18446744073709551616", "position 3 exceeds"),
        ("--affected=1,77,88", "no module with source ID 77"),
        (&over, "at most 128"),
    ] {
        let out = inspect(&[input]);
        assert_eq!(out.status.code(), Some(2), "{input}");
        assert!(out.stdout.is_empty());
        let error = String::from_utf8(out.stderr).unwrap();
        assert_eq!(error.lines().count(), 1);
        assert!(error.contains(fragment), "{error}");
    }
    for flags in [
        ["--affected=1,0", "--why=0"],
        ["--why=1", "--affected=0,1"],
        ["--affected=1", "--affected=1,0"],
    ] {
        let out = inspect(&flags);
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
    }
}
