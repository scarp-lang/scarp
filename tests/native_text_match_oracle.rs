#![cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]

use std::{
    fmt::Write as _,
    fs, io,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::Duration,
};

const NATIVE_STACK: &str = "65536";
const NATIVE_WORK: &str = "80000";
const TEXT_BODY_LIMIT: usize = 65_536;
static SCRATCH_SEQUENCE: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let root = std::env::temp_dir();
        loop {
            let id = SCRATCH_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let dir = root.join(format!(
                "scarp-native-text-oracle-{}-{id}",
                std::process::id()
            ));
            match fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("create {}: {error}", dir.display()),
            }
        }
    }

    fn put(&self, name: &str, source: &str) -> PathBuf {
        let file = self.0.join(name);
        fs::write(&file, source).unwrap();
        file
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // Only files directly created in this owned directory, never a tree.
        if let Ok(entries) = fs::read_dir(&self.0) {
            for entry in entries.flatten() {
                let _ = fs::remove_file(entry.path());
            }
        }
        let _ = fs::remove_dir(&self.0);
    }
}

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_scarp"))
}

fn target() -> &'static str {
    if cfg!(target_os = "linux") {
        "linux-x86_64"
    } else {
        "windows-x86_64"
    }
}

fn emit(source: &Path, image: &Path) -> Output {
    cli()
        .args(["native-exe", target(), NATIVE_WORK, NATIVE_STACK])
        .arg(source)
        .arg("-o")
        .arg(image)
        .output()
        .unwrap()
}

fn native_output(image: &Path) -> Output {
    for delay in [5, 10, 20, 40, 80, 160] {
        match Command::new(image).output() {
            Ok(output) => return output,
            // Use the Linux errno rather than a post-1.74 ErrorKind.
            Err(error) if cfg!(target_os = "linux") && error.raw_os_error() == Some(26) => {
                thread::sleep(Duration::from_millis(delay));
            }
            Err(error) => panic!("launch {}: {error}", image.display()),
        }
    }
    Command::new(image).output().unwrap()
}

fn assert_exit(output: Output, expected: i32) {
    assert_eq!(output.status.code(), Some(expected), "{output:?}");
    assert!(
        output.stdout.is_empty() && output.stderr.is_empty(),
        "{output:?}"
    );
}

fn require_emission(output: Output, label: &str) {
    assert!(output.status.success(), "{label}: {output:?}");
}

// Encode control and non-ASCII characters as Scarp Unicode escapes. The
// expected results below, however, are computed on the unencoded UTF-8 bytes.
fn quote(text: &str) -> String {
    let mut result = String::from("\"");
    for ch in text.chars() {
        match ch {
            '"' => result.push_str("\\\""),
            '\\' => result.push_str("\\\\"),
            ' '..='~' => result.push(ch),
            _ => write!(result, "\\u{{{:x}}}", u32::from(ch)).unwrap(),
        }
    }
    result.push('"');
    result
}

const KEYS: [&str; 12] = [
    "",
    "a",
    "a\0",
    "a\0z",
    "caf\u{e9}",
    "cafe\u{301}",
    "\u{1f680}",
    "\u{1f680}\u{fe0f}",
    "\"",
    "\\",
    "A",
    "\r\n",
];
const SUBJECTS: [&str; 19] = [
    "a\0z",
    "a\0",
    "A",
    "",
    "a",
    "\0",
    "a\0z\0",
    "caf\u{e9}",
    "cafe\u{301}",
    "caF\u{e9}",
    "\u{1f680}",
    "\u{1f680}\u{fe0f}",
    "\u{fe0f}",
    "\"",
    "\\",
    "\r\n",
    "\n",
    "\u{fffd}",
    "\u{10ffff}",
];
const FALLBACK: usize = 61;

fn oracle(subject: &str) -> usize {
    KEYS.iter()
        .position(|key| key.as_bytes() == subject.as_bytes())
        .map_or(FALLBACK, |position| 20 + position)
}

fn permuted_probe(rotation: usize, reverse: bool) -> String {
    let mut source = String::from("pure funcra probe(which: integer) -> integer { match on (");
    for (index, subject) in SUBJECTS.iter().enumerate() {
        let keyword = if index == 0 { "if" } else { "elif" };
        // A selected subject reaches an inner lazy guard. An accidental
        // evaluation of the unchosen comparison aborts the checked artifact.
        writeln!(
            source,
            "{keyword} which == {index} {{ if true {{ {} }} elif 1 / 0 == 0 {{ \"fault\" }} else {{ \"unused\" }} }}",
            quote(subject),
        )
        .unwrap();
    }
    source.push_str("else { \"out of range\" }) {\n");
    for offset in 0..KEYS.len() {
        let shift = if reverse {
            KEYS.len() - 1 - offset
        } else {
            offset
        };
        let index = (rotation + shift) % KEYS.len();
        writeln!(
            source,
            "case {} {{ return {}; }}",
            quote(KEYS[index]),
            20 + index
        )
        .unwrap();
    }
    source.push_str(
        "case _ { match on \"\" { case \"\" { return 61; } case _ { return 62; } } }\n}}\n",
    );
    source
}

#[test]
fn generated_text_matches_agree_with_independent_utf8_oracle() {
    let scratch = Scratch::new();
    for (round, (rotation, reverse)) in [(0, false), (7, false), (3, true)].into_iter().enumerate()
    {
        let probe = permuted_probe(rotation, reverse);
        let mut interpreted = probe.clone();
        let mut expected = String::new();
        let mut native = probe;
        native.push_str("pure funcra main() -> integer {\n");
        for (index, subject) in SUBJECTS.iter().enumerate() {
            let answer = oracle(subject);
            writeln!(interpreted, "print(probe({index}));").unwrap();
            writeln!(expected, "{answer}").unwrap();
            // Return a unique failing case index, rather than masking a
            // mismatch through a sum or checksum of labels.
            writeln!(
                native,
                "if probe({index}) != {answer} {{ return {}; }}",
                index + 1
            )
            .unwrap();
        }
        native.push_str("return 0;\n}\n");
        let script = scratch.put(&format!("oracle-{round}.srp"), &interpreted);
        let interpreter = cli().arg("exec").arg(script).output().unwrap();
        assert!(interpreter.status.success(), "{interpreter:?}");
        assert_eq!(interpreter.stdout, expected.as_bytes(), "round {round}");
        let source = scratch.put(&format!("native-{round}.srp"), &native);
        let image = scratch.0.join(format!("native-{round}.exe"));
        require_emission(emit(&source, &image), "UTF-8 oracle fixture");
        assert_exit(native_output(&image), 0);
    }
}

#[test]
fn native_text_body_byte_ceiling_is_inclusive_and_publication_fails_closed() {
    let scratch = Scratch::new();
    for extra in [0, 1] {
        let text = format!(
            "{}{}",
            "\u{e9}".repeat(TEXT_BODY_LIMIT / 2),
            "x".repeat(extra)
        );
        assert_eq!(text.len(), TEXT_BODY_LIMIT + extra);
        // Embed literal UTF-8 for the large fixture: the limit must count the
        // decoded UTF-8 bytes, not Unicode scalars nor source token overhead.
        let src = format!(
            "pure funcra main() -> integer {{ match on \"\" {{
                case \"{text}\" {{ return 1; }} case _ {{ return 31; }}
            }} }}"
        );
        let source = scratch.put(&format!("byte-ceiling-{extra}.srp"), &src);
        let image = scratch.0.join(format!("byte-ceiling-{extra}.exe"));
        let emission = emit(&source, &image);
        if extra == 0 {
            require_emission(emission, "exact byte ceiling");
            assert_exit(native_output(&image), 31);
        } else {
            assert!(!emission.status.success(), "{emission:?}");
            let error = String::from_utf8_lossy(&emission.stderr);
            assert!(error.contains("65536-byte limit"), "{error}");
            assert!(!image.exists());
        }
    }
}

#[test]
fn stored_and_constructed_text_are_interpreter_only_not_silent_native_fallbacks() {
    let scratch = Scratch::new();
    for (index, (setup, subject)) in [("bind value = \"cold\";", "value"), ("", "\"co\" + \"ld\"")]
        .into_iter()
        .enumerate()
    {
        let source = format!(
            "pure funcra main() -> integer {{
                {setup}
                match on ({subject}) {{ case \"cold\" {{ return 43; }} case _ {{ return 19; }} }}
            }}"
        );
        let script = scratch.put(
            &format!("dynamic-{index}-exec.srp"),
            &format!("{source}\nprint(main());"),
        );
        let interpreter = cli().arg("exec").arg(script).output().unwrap();
        assert!(interpreter.status.success(), "{interpreter:?}");
        assert_eq!(interpreter.stdout, b"43\n");
        let native = scratch.put(&format!("dynamic-{index}-native.srp"), &source);
        let image = scratch.0.join(format!("dynamic-{index}.exe"));
        let emission = emit(&native, &image);
        assert!(!emission.status.success(), "{emission:?}");
        let error = String::from_utf8_lossy(&emission.stderr);
        assert!(
            error.contains("E0054") || error.contains("native text match"),
            "{error}"
        );
        assert!(!image.exists());
    }
}
