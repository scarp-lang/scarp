use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Program(PathBuf);

impl Program {
    fn new(source: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "scarp-call-transfer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join("main.srp"), source).unwrap();
        Self(directory)
    }

    fn invoke(&self, mode: &str, limits: &[&str]) -> Output {
        let path: &Path = &self.0;
        Command::new(env!("CARGO_BIN_EXE_scarp"))
            .arg(mode)
            .args(limits)
            .arg(path.join("main.srp"))
            .output()
            .unwrap()
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn nested_calls_preserve_caller_operands_and_named_argument_order() {
    let program = Program::new(
        r#"
        pure funcra one() -> integer { return 1; }
        pure funcra encode(left: integer, right: integer, scale: integer = 10) -> integer {
            return left * scale + right;
        }
        print(1000 + encode(right: encode(left: one(), right: 2),
                            left: encode(right: one(), left: 3),
                            scale: 100));
        "#,
    );
    for mode in ["run", "check"] {
        let output = program.invoke(mode, &["--max-calls", "5"]);
        assert!(output.status.success(), "{mode}: {:?}", output);
        assert_eq!(
            output.stdout,
            if mode == "run" {
                b"4112\n".as_slice()
            } else {
                b""
            }
        );
        assert!(output.stderr.is_empty());
    }
}

#[test]
fn terminal_transfer_releases_old_frame_but_preserves_owned_arguments_and_defaults() {
    let program = Program::new(
        r#"
        pure funcra spin(n: integer, left: string, right: string, extra: string = left) -> string
            needs text_len(left) > 0;
            {
                bind saved = right;
                if n == 0 { return extra; }
                return spin(right: left, n: n - 1, left: saved);
            }
        print(spin(extra: "first-only", n: 101, right: "right", left: "left"));
        "#,
    );
    for mode in ["run", "check"] {
        let ok = program.invoke(mode, &["--max-call-depth", "1", "--max-calls", "102"]);
        assert!(ok.status.success(), "{mode}: {:?}", ok);
        assert_eq!(
            ok.stdout,
            if mode == "run" {
                b"right\n".as_slice()
            } else {
                b""
            }
        );
        assert!(ok.stderr.is_empty());
        let failed = program.invoke(mode, &["--max-call-depth", "1", "--max-calls", "101"]);
        assert_eq!(failed.status.code(), Some(1));
        assert!(failed.stdout.is_empty());
        let diagnostic = String::from_utf8(failed.stderr).unwrap();
        assert!(
            diagnostic.contains("total function call limit of 101"),
            "{diagnostic}"
        );
    }
}

#[test]
fn rejected_nested_call_does_not_commit_pending_output() {
    let program = Program::new(
        r#"
        pure funcra identity(value: string) -> string { return value; }
        pure funcra reject(value: string) -> string
            ensures result == "different";
            { return identity(value); }
        print("pending");
        print("left", reject(value: "other"), "right");
        "#,
    );
    for mode in ["run", "check"] {
        let result = program.invoke(mode, &[]);
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        let diagnostic = String::from_utf8(result.stderr).unwrap();
        assert!(diagnostic.contains("ensures"), "{diagnostic}");
    }
}

#[test]
fn return_boundary_keeps_only_needed_storage_without_changing_ensures_results() {
    let program = Program::new(
        r#"
        pure funcra equal(a: string, b: string) -> boolean { return a == b; }
        pure funcra select(consumed: string, keep: string, also_keep: string) -> string
            needs text_len(consumed) > 0;
            ensures equal(result, "संस्कृत");
            ensures equal(keep, also_keep);
            { return text_concat(consumed, keep); }
        print(select("सं", "स्कृत", "स्कृत"));
        "#,
    );
    let run = program.invoke("run", &[]);
    assert!(run.status.success(), "{run:?}");
    assert_eq!(run.stdout, "संस्कृत\n".as_bytes());
    assert!(run.stderr.is_empty());
    let check = program.invoke("check", &[]);
    assert!(check.status.success(), "{check:?}");
    assert!(check.stdout.is_empty() && check.stderr.is_empty());
}

#[test]
fn nested_pattern_parent_cursors_resume_after_inline_and_spilled_levels() {
    // Every level has a following sibling to keep its parent cursor live
    // simultaneously with the deeper cursors.
    let mut pattern = "first".to_owned();
    let mut value = "1".to_owned();
    for level in 2..=10 {
        pattern = format!("({pattern}, v{level})");
        value = format!("({value}, {level})");
    }
    let program = Program::new(&format!(
        "bind {pattern} = {value}; print(first, v2, v3, v4, v5, v6, v7, v8, v9, v10);"
    ));
    let run = program.invoke("run", &[]);
    assert!(run.status.success(), "{run:?}");
    assert_eq!(run.stdout, b"1 2 3 4 5 6 7 8 9 10\n");
    assert!(run.stderr.is_empty());
    let check = program.invoke("check", &[]);
    assert!(check.status.success(), "{check:?}");
    assert!(check.stdout.is_empty() && check.stderr.is_empty());
}

#[test]
fn terminal_child_groups_resume_an_earlier_parent() {
    let program = Program::new(
        r#"
        bind ((head, ((last,),)), middle, [array_tail]) =
            ((1, ((2,),)), 3, [array: 4]);
        print(head, last, middle, array_tail);
        "#,
    );
    let run = program.invoke("run", &[]);
    assert!(run.status.success(), "{run:?}");
    assert_eq!(run.stdout, b"1 2 3 4\n");
    assert!(run.stderr.is_empty());
}

#[test]
fn repeated_unicode_literal_charges_bytes_per_visit_without_committing_output_on_failure() {
    let program = Program::new(
        r#"
        pure funcra label() -> string { return "éन"; }
        print("pending");
        var count = 0;
        repeat 20 as index { count += text_len(label()); }
        print(count);
        "#,
    );
    // "éन" occupies 5 UTF-8 bytes even when every call returns the same
    // physical backing. Raw output literals belong to the capture budget.
    for mode in ["run", "check"] {
        let exact = program.invoke(mode, &["--max-text-bytes", "100"]);
        assert!(exact.status.success(), "{exact:?}");
        assert_eq!(
            exact.stdout,
            if mode == "run" {
                b"pending\n40\n".as_slice()
            } else {
                b""
            }
        );
        assert!(exact.stderr.is_empty());
        let rejected = program.invoke(mode, &["--max-text-bytes", "99"]);
        assert_eq!(rejected.status.code(), Some(1));
        assert!(rejected.stdout.is_empty());
        let diagnostic = String::from_utf8(rejected.stderr).unwrap();
        assert!(diagnostic.contains("--max-text-bytes"), "{diagnostic}");
    }
}
