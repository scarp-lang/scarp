use std::{
    fs, io,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);
const FUNCTIONS: &str = r#"pure funcra blank<T>() -> list<T> { return [list: <T>]; }
pure funcra keep<T>(items: list<T>, accepted: boolean = true) -> list<T> { return items; }
pure funcra key<K: MapKey>(items: list<K>, accepted: boolean = true) -> K { return items[0]; }
"#;

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let target = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        fs::create_dir_all(&target).unwrap();
        loop {
            let dir = target.join(format!(
                "collection-cli-oracle-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("cannot create collection fixture: {error}"),
            }
        }
    }

    fn invoke(&self, command: &str, source: &str) -> Output {
        fs::write(self.0.join("main.srp"), source).unwrap();
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .current_dir(&self.0)
            .args([command, "--no-color", "main.srp"])
            .output()
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone, Copy, Debug)]
enum Form {
    List,
    Array,
    MapKey,
    MapValue,
}

impl Form {
    const ALL: [Self; 4] = [Self::List, Self::Array, Self::MapKey, Self::MapValue];

    fn collection(self, seed: &str, witness: Option<&str>, witness_first: bool) -> String {
        let (kind, seed, witness) = match self {
            Self::List => ("list", seed.to_owned(), witness.map(str::to_owned)),
            Self::Array => ("array", seed.to_owned(), witness.map(str::to_owned)),
            Self::MapKey => (
                "map",
                format!("{seed}: 10"),
                witness.map(|w| format!("{w}: 20")),
            ),
            Self::MapValue => (
                "map",
                format!("1: {seed}"),
                witness.map(|w| format!("2: {w}")),
            ),
        };
        match witness {
            None => format!("[{kind}: {seed}]"),
            Some(w) if witness_first => format!("[{kind}: {w}, {seed}]"),
            Some(w) => format!("[{kind}: {seed}, {w}]"),
        }
    }

    fn seed(self, syntax: Syntax, type_argument: Option<&str>) -> String {
        let suffix = type_argument.map_or_else(String::new, |kind| format!("::<{kind}>"));
        let blank = format!("blank{suffix}()");
        match (self, syntax) {
            (Self::MapKey, Syntax::Direct) => format!("key(items: {blank})"),
            (Self::MapKey, Syntax::Conditional) => {
                format!("key(items: if true {{ {blank} }} else {{ {blank} }})")
            }
            (_, Syntax::Direct) => blank,
            (_, Syntax::Conditional) => {
                format!("keep(items: if false {{ ({blank}) }} else {{ {blank} }})")
            }
        }
    }

    fn witness(self, flavor: Flavor, syntax: Syntax) -> String {
        match (self, syntax) {
            (Self::MapKey, _) => flavor.literal.to_owned(),
            (_, Syntax::Direct) => format!("[list: {}]", flavor.literal),
            (_, Syntax::Conditional) => format!("[list: <{}>]", flavor.kind),
        }
    }

    fn observation(self, witness_first: bool) -> Option<String> {
        match self {
            Self::List | Self::Array => Some(format!(
                "print(list_len(values[{}]));",
                usize::from(witness_first)
            )),
            Self::MapValue => Some("print(list_len(map_values(values)[0]));".into()),
            Self::MapKey => None, // Compile-only: the generic key producer indexes an empty list.
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Syntax {
    Direct,
    Conditional,
}

#[derive(Clone, Copy, Debug)]
struct Flavor {
    kind: &'static str,
    literal: &'static str,
    incompatible: &'static str,
}

const FLAVORS: [Flavor; 3] = [
    Flavor {
        kind: "integer",
        literal: "7",
        incompatible: "boolean",
    },
    Flavor {
        kind: "boolean",
        literal: "true",
        incompatible: "string",
    },
    Flavor {
        kind: "string",
        literal: "\"Scarp\"",
        incompatible: "integer",
    },
];

fn source(collection: &str, observation: Option<String>) -> String {
    format!(
        "{FUNCTIONS}bind values = {collection};\n{}\n",
        observation.unwrap_or_default()
    )
}

fn assert_clean(output: Output, expected: &[u8], scenario: &str) {
    assert!(output.status.success(), "{scenario}: {output:?}");
    assert!(output.stderr.is_empty(), "{scenario}: {output:?}");
    assert_eq!(output.stdout, expected, "{scenario}");
}

fn assert_error(output: Output, code: &str, source: &str, token: &str, scenario: &str) {
    assert_eq!(output.status.code(), Some(1), "{scenario}: {output:?}");
    assert!(output.stdout.is_empty(), "{scenario}: {output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    let (line, column) = source
        .lines()
        .enumerate()
        .filter(|(_, line)| line.starts_with("bind values"))
        .find_map(|(line, text)| text.find(token).map(|column| (line + 1, column + 1)))
        .expect("mutation target occurs on the binding line");
    assert!(
        stderr.starts_with(&format!("error[{code}]:")),
        "{scenario}: {stderr}"
    );
    let primary = stderr
        .lines()
        .find(|line| line.trim_start().starts_with("-->"))
        .unwrap();
    assert!(
        primary.ends_with(&format!("main.srp:{line}:{column}")),
        "{scenario}: {stderr}"
    );
}

#[test]
fn cli_context_conformance_depends_on_shape_not_member_order() {
    let fixture = Fixture::new();
    for form in Form::ALL {
        for syntax in [Syntax::Direct, Syntax::Conditional] {
            let seed = form.seed(syntax, None);
            for flavor in FLAVORS {
                let witness = form.witness(flavor, syntax);
                for witness_first in [false, true] {
                    let observation = form.observation(witness_first);
                    let (command, output): (&str, &[u8]) = if observation.is_some() {
                        ("exec", b"0\n")
                    } else {
                        ("verify", b"")
                    };
                    let text = source(
                        &form.collection(&seed, Some(&witness), witness_first),
                        observation,
                    );
                    let scenario = format!(
                        "{form:?} {syntax:?} {} witness-first={witness_first}",
                        flavor.kind
                    );
                    assert_clean(fixture.invoke(command, &text), output, &scenario);
                }
            }
        }
    }
}

#[test]
fn cli_context_without_evidence_or_with_explicit_conflict_retains_diagnostics() {
    let fixture = Fixture::new();
    for form in Form::ALL {
        for syntax in [Syntax::Direct, Syntax::Conditional] {
            let seed = form.seed(syntax, None);
            let text = source(&form.collection(&seed, None, false), None);
            assert_error(
                fixture.invoke("verify", &text),
                "E0086",
                &text,
                "blank",
                &format!("{form:?} {syntax:?} missing"),
            );
        }
        for flavor in FLAVORS {
            let explicit = form.seed(Syntax::Direct, Some(flavor.incompatible));
            let witness = form.witness(flavor, Syntax::Direct);
            let text = source(&form.collection(&explicit, Some(&witness), false), None);
            assert_error(
                fixture.invoke("verify", &text),
                "E0015",
                &text,
                &witness,
                &format!("{form:?} {} explicit conflict", flavor.kind),
            );
        }
    }
}

#[test]
fn qualified_collection_context_and_diagnostic_provenance_reach_the_cli() {
    let fixture = Fixture::new();
    let library = FUNCTIONS.replace("pure funcra", "pub pure funcra");
    fs::write(fixture.0.join("helpers.srp"), &library).unwrap();
    let entry = |collection: &str, observer: &str| {
        format!("import \"helpers.srp\" as lib;\nbind values = {collection};\n{observer}\n")
    };
    let key = "lib.key(items: if true { lib.blank() } else { lib.blank() })";
    let keys = entry(&format!("[map: {key}: 10, 2: 20]"), "");
    assert_clean(
        fixture.invoke("verify", &keys),
        b"",
        "qualified key and default",
    );
    let value = "lib.keep(items: if true { lib.blank() } else { lib.blank() })";
    let values = entry(
        &format!("[map: 1: {value}, 2: [list: <string>]]"),
        "print(list_len(map_values(values)[0]));",
    );
    assert_clean(
        fixture.invoke("exec", &values),
        b"0\n",
        "qualified map value and default",
    );
    let no_witness = entry(&format!("[map: 1: {value}]"), "");
    let error = fixture.invoke("verify", &no_witness);
    let stderr = String::from_utf8_lossy(&error.stderr);
    let declaration = library.lines().next().unwrap().find("<T>").unwrap() + 2;
    assert!(
        stderr
            .lines()
            .any(|line| line.trim_start().starts_with("-->")
                && line.ends_with(&format!("helpers.srp:1:{declaration}"))),
        "{stderr}"
    );
    assert_error(
        error,
        "E0086",
        &no_witness,
        "lib.blank",
        "qualified missing witness",
    );
}
