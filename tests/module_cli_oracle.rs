use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Project(PathBuf);

impl Project {
    fn new() -> Self {
        let parent = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        fs::create_dir_all(&parent).unwrap();
        loop {
            let path = parent.join(format!(
                "module-cli-oracle-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("create fixture: {error}"),
            }
        }
    }

    fn write(&self, file: &str, text: &str) {
        fs::write(self.0.join(file), text).unwrap();
    }

    fn inspect(&self, options: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .current_dir(&self.0)
            .args(["inspect", "modules", "--no-color"])
            .args(options)
            .arg("main.srp")
            .output()
            .unwrap()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn success(output: Output) -> String {
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

const NODES: usize = 8;

type Edges = [Vec<usize>; NODES];

fn generate(seed: u32) -> Edges {
    let mut edges: Edges = std::array::from_fn(|_| Vec::new());
    // Root imports every file in descending order. Since every other edge
    // points to a larger node, those edges cannot alter discovery IDs.
    edges[0].extend((1..NODES).rev());
    let mut state = seed;
    for (source, outgoing) in edges.iter_mut().enumerate().skip(1) {
        for target in source + 1..NODES {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            if state >> 29 < 3 {
                outgoing.push(target);
            }
        }
    }
    // A forced diamond plus shortcut separates shortest distance from wave.
    edges[1].extend([2, 3, 4]);
    edges[2].push(4);
    edges[3].push(4);
    for outgoing in &mut edges[1..] {
        outgoing.sort_unstable();
        outgoing.dedup();
    }
    edges
}

fn file(node: usize) -> String {
    if node == 0 {
        "main.srp".into()
    } else {
        format!("module-{node}.srp")
    }
}

fn id(node: usize) -> usize {
    if node == 0 {
        0
    } else {
        NODES - node
    }
}

fn write_graph(project: &Project, edges: &Edges) {
    for (node, outgoing) in edges.iter().enumerate() {
        let mut source = String::from("// Generated source 🙂\r\n");
        for (index, &target) in outgoing.iter().enumerate() {
            let name = file(target);
            source.push_str(&format!("import \"{name}\" as edge{index};\r\n"));
            if index == 0 {
                source.push_str(&format!("import \"./{name}\" as parallel;\r\n"));
            }
        }
        // Inspection must not accidentally execute the entry statement.
        source.push_str(if node == 0 {
            "print(1/0);"
        } else {
            "pub bind sample = 42;"
        });
        project.write(&file(node), &source);
    }
}

type Affected = (usize, usize, Option<usize>);
type Impact = (Vec<Affected>, Vec<Vec<usize>>);

fn oracle(edges: &Edges, changed: usize) -> Impact {
    // Natural IDs are an existing topological order, independent of the
    // implementation's reverse BFS and dependency-counter waves.
    let mut distance: [Option<usize>; NODES] = [None; NODES];
    let mut layer = [None; NODES];
    distance[changed] = Some(0);
    layer[changed] = Some(0);
    for node in (0..changed).rev() {
        distance[node] = edges[node]
            .iter()
            .filter_map(|&child| distance[child])
            .min()
            .map(|hops| hops + 1);
        layer[node] = edges[node]
            .iter()
            .filter_map(|&child| layer[child])
            .max()
            .map(|wave| wave + 1);
    }
    let mut affected: Vec<_> = distance
        .iter()
        .enumerate()
        .filter_map(|(node, value)| {
            let hops = (*value)?;
            // Natural node order is reversed in assigned source IDs, so
            // the greatest qualifying dependency is the smallest source ID.
            let next = hops.checked_sub(1).and_then(|remaining| {
                edges[node]
                    .iter()
                    .copied()
                    .filter(|&child| distance[child] == Some(remaining))
                    .max()
                    .map(id)
            });
            Some((id(node), hops, next))
        })
        .collect();
    affected.sort_unstable_by_key(|&(source, hops, _)| (hops, source));
    let last = layer.iter().flatten().max().copied().unwrap();
    let mut waves = vec![Vec::new(); last + 1];
    for (node, wave) in layer.into_iter().enumerate() {
        if let Some(wave) = wave {
            waves[wave].push(id(node));
        }
    }
    for wave in &mut waves {
        wave.sort_unstable();
    }
    (affected, waves)
}

fn bracketed_id(value: &str) -> usize {
    value
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
        .unwrap()
        .parse()
        .unwrap()
}

fn human_impact(text: &str) -> Impact {
    let mut lines = text.lines();
    assert!(lines.next().unwrap().starts_with("module impact for ["));
    let mut affected = Vec::new();
    for line in lines.by_ref() {
        if line == "rebuild waves (dependency first):" {
            break;
        }
        let (source, rest) = line.trim_start().split_once(' ').unwrap();
        let (_, distance) = rest.rsplit_once(": ").unwrap();
        let (distance, next) = match distance.split_once(" via ") {
            Some((distance, via)) => (distance, Some(bracketed_id(via))),
            None => (distance, None),
        };
        affected.push((
            bracketed_id(source),
            distance.strip_suffix(" hops").unwrap().parse().unwrap(),
            next,
        ));
    }
    let waves = lines
        .enumerate()
        .map(|(wave, line)| {
            line.trim()
                .strip_prefix(&format!("wave {wave}:"))
                .unwrap()
                .split_whitespace()
                .map(bracketed_id)
                .collect()
        })
        .collect();
    (affected, waves)
}

#[test]
fn generated_dags_match_forward_dynamic_programming_for_every_changed_file() {
    for seed in [1, 17, 529, u32::MAX] {
        let edges = generate(seed);
        let project = Project::new();
        write_graph(&project, &edges);
        for changed in 0..NODES {
            let mode = format!("--affected={}", id(changed));
            let actual = human_impact(&success(project.inspect(&[&mode])));
            assert_eq!(
                actual,
                oracle(&edges, changed),
                "seed {seed}, file {changed}"
            );
        }
    }
}

fn pair(start: usize, end: usize) -> String {
    format!("[{start},{end}]")
}

#[test]
fn route_spans_point_into_the_original_unicode_crlf_importing_files() {
    let project = Project::new();
    let root = "// 🙂\r\nimport \"café.srp\" as first;\r\n";
    let middle = "// 水 🙂\r\nimport \"leaf.srp\" as final_alias;\r\n";
    project.write("main.srp", root);
    project.write("café.srp", middle);
    project.write("leaf.srp", "pub bind value = 1;");
    let first = success(project.inspect(&["--why=2", "--json"]));
    assert_eq!(first, success(project.inspect(&["--why", "2", "--json"])));
    assert!(first.contains("\"source\":0,\"target\":2"));
    for (source, target, text, path, alias) in [
        (0, 1, root, "\"café.srp\"", "first"),
        (1, 2, middle, "\"leaf.srp\"", "final_alias"),
    ] {
        let statement = text.find("import ").unwrap();
        let path_start = text.find(path).unwrap();
        let alias_start = text.find(alias).unwrap();
        let range = format!(
            "\"span\":{},\"path_span\":{},\"alias_span\":{}",
            pair(statement, text.find(';').unwrap() + 1),
            pair(path_start, path_start + path.len()),
            pair(alias_start, alias_start + alias.len()),
        );
        assert!(first.contains(&format!("\"source\":{source},\"target\":{target}")));
        assert!(first.contains(&range), "expected {range} in {first}");
    }
}

#[test]
fn generated_missing_leaf_reports_the_importer_and_ancestor_without_stdout() {
    let project = Project::new();
    project.write("main.srp", "// 🙂\r\nimport \"bridge.srp\" as bridge;");
    project.write("bridge.srp", "// 水\r\nimport \"missing.srp\" as absent;");
    let output = project.inspect(&["--affected=0"]);
    assert!(!output.status.success(), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains("bridge.srp:2:8"), "{error}");
    assert!(error.contains("main.srp:2:8"), "{error}");
    assert!(error.contains("imported from here"), "{error}");
    assert!(error.contains("missing.srp"), "{error}");
}
