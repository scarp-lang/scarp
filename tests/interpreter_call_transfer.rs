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

#[test]
fn selected_conditional_tail_paths_do_not_accumulate_user_frames() {
    let program = Program::new(
        r#"
        pure funcra spin(n: integer, left: string, right: string, extra: string = left) -> string
            needs text_len(left) > 0;
        {
            return if n == 0 { extra }
                elif n % 2 == 0 { spin(right: left, n: n - 1, left: right) }
                else { if true { spin(n - 1, right, left) } else { "unselected" } };
        }
        print(spin(extra: "first-only", n: 401, right: "right", left: "left"));
        "#,
    );
    for mode in ["run", "check"] {
        let exact = ["--max-call-depth", "1", "--max-calls", "402"];
        let output = program.invoke(mode, &exact);
        assert!(output.status.success(), "{mode}: {:?}", output);
        assert_eq!(
            output.stdout,
            if mode == "run" {
                b"right\n".as_slice()
            } else {
                b""
            }
        );
        assert!(output.stderr.is_empty());

        let output = program.invoke(mode, &["--max-call-depth", "1", "--max-calls", "401"]);
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8(output.stderr)
            .unwrap()
            .contains("total function call limit of 401"));
    }
}

#[test]
fn conditional_calls_with_a_pending_value_use_or_contract_require_a_frame() {
    for source in [
        r#"
        pure funcra f(n: integer) -> integer {
            return if n == 0 { 0 } else { 1 + f(n - 1) };
        }
        print(f(2));
        "#,
        r#"
        pure funcra f(n: integer) -> boolean {
            return if n == 0 { true } else { if f(n - 1) { true } else { false } };
        }
        print(f(2));
        "#,
        r#"
        pure funcra f(n: integer) -> boolean {
            return if n == 0 { true } else { true and f(n - 1) };
        }
        print(f(2));
        "#,
        r#"
        pure funcra f(n: integer) -> integer
            ensures result == n;
        {
            return if n == 0 { 0 } else { f(n - 1) };
        }
        print(f(2));
        "#,
    ] {
        let program = Program::new(source);
        for mode in ["run", "check"] {
            let output = program.invoke(mode, &["--max-call-depth", "1"]);
            assert_eq!(output.status.code(), Some(1), "{source}");
            assert!(output.stdout.is_empty(), "{source}");
            assert!(
                String::from_utf8(output.stderr)
                    .unwrap()
                    .contains("function call depth limit of 1"),
                "{source}"
            );
        }
    }
}

#[test]
fn mutual_tail_replacement_checks_the_new_slots_without_counting_the_old_frame() {
    let program = Program::new(
        r#"
        pure funcra first(n: integer, word: string) -> string {
            bind saved = word;
            return if n == 0 { saved } else { second(out: saved, n: n - 1) };
        }
        pure funcra second(n: integer, out: string, marker: string = out) -> string
            needs text_len(marker) > 0;
        {
            bind proof = marker;
            bind count = n;
            return if count == 0 { proof } else { first(count - 1, proof) };
        }
        pure funcra parent(n: integer) -> string {
            bind prefix = "retained";
            return prefix + first(n, prefix);
        }
        print(parent(301));
        "#,
    );
    for mode in ["run", "check"] {
        let enough = [
            "--max-call-depth",
            "2",
            "--max-live-slots",
            "9",
            "--max-calls",
            "303",
        ];
        let result = program.invoke(mode, &enough);
        assert!(result.status.success(), "{mode}: {:?}", result);
        assert_eq!(
            result.stdout,
            if mode == "run" {
                b"retainedretained\n".as_slice()
            } else {
                b""
            }
        );
        assert!(result.stderr.is_empty());

        let result = program.invoke(mode, &["--max-call-depth", "2", "--max-live-slots", "8"]);
        assert_eq!(result.status.code(), Some(1), "{mode}: {:?}", result);
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8(result.stderr)
            .unwrap()
            .contains("live binding slot limit of 8"));

        let result = program.invoke(
            mode,
            &[
                "--max-call-depth",
                "2",
                "--max-live-slots",
                "9",
                "--max-calls",
                "302",
            ],
        );
        assert_eq!(result.status.code(), Some(1), "{mode}: {:?}", result);
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8(result.stderr)
            .unwrap()
            .contains("total function call limit of 302"));
    }
}

#[test]
fn only_a_recursive_group_can_forward_and_ensures_keep_their_caller() {
    let plain = Program::new(
        r#"
        pure funcra child(n: integer) -> integer { return n; }
        pure funcra parent(n: integer) -> integer { return child(n); }
        print(parent(1));
        "#,
    );
    let contracted = Program::new(
        r#"
        pure funcra first(n: integer) -> integer
            ensures result == n;
        {
            return if n == 0 { 0 } else { second(n) };
        }
        pure funcra second(n: integer) -> integer { return first(n - 1); }
        print("queued");
        print(first(1));
        "#,
    );
    for mode in ["run", "check"] {
        for program in [&plain, &contracted] {
            let result = program.invoke(mode, &["--max-call-depth", "1"]);
            assert_eq!(result.status.code(), Some(1));
            assert!(result.stdout.is_empty());
            assert!(String::from_utf8(result.stderr)
                .unwrap()
                .contains("function call depth limit of 1"));
        }
        let result = contracted.invoke(mode, &["--max-call-depth", "2"]);
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8(result.stderr)
            .unwrap()
            .contains("ensures contract failed"));
    }
}

#[test]
fn each_generic_instance_uses_the_group_of_its_declaration() {
    let program = Program::new(
        r#"
        pure funcra first<T>(n: integer, payload: T) -> T {
            return if n == 0 { payload } else { second::<T>(payload: payload, n: n - 1) };
        }
        pure funcra second<T>(n: integer, payload: T) -> T {
            return if n == 0 { payload } else { first::<T>(n - 1, payload) };
        }
        print(first::<string>(318, "payload"));
        print(second::<integer>(313, 42));
        "#,
    );
    let output = program.invoke("exec", &["--max-call-depth", "1"]);
    assert!(output.status.success(), "{:?}", output);
    assert_eq!(output.stdout, b"payload\n42\n");
    assert!(output.stderr.is_empty());
}

#[test]
fn wide_to_narrow_mutual_tails_keep_outgoing_bits_when_storage_is_trimmed() {
    let defaults = (0..160)
        .map(|index| format!(", a{index}: string = keep"))
        .collect::<String>();
    let source = format!(
        r#"
        pure funcra narrow(n: integer, keep: string) -> string {{
            return if n == 0 {{ keep }} else {{ wide(n - 1, keep, a159: "live") }};
        }}
        pure funcra wide(n: integer, keep: string{defaults}) -> string
            needs a0 == keep;
        {{
            return if n == 0 {{ a159 }} else {{ narrow(n - 1, a159) }};
        }}
        print(narrow(31, "seed"), narrow(32, "seed"));
        "#,
    );
    let program = Program::new(&source);
    for mode in ["run", "check"] {
        let output = program.invoke(mode, &["--max-call-depth", "1", "--max-live-slots", "163"]);
        assert!(output.status.success(), "{mode}: {:?}", output);
        assert_eq!(
            output.stdout,
            if mode == "run" {
                b"live live\n".as_slice()
            } else {
                b""
            }
        );
        assert!(output.stderr.is_empty());

        let smaller = program.invoke(mode, &["--max-call-depth", "1", "--max-live-slots", "162"]);
        assert_eq!(smaller.status.code(), Some(1));
        assert!(smaller.stdout.is_empty());
        assert!(String::from_utf8(smaller.stderr)
            .unwrap()
            .contains("live binding slot limit of 162"));
    }
}

#[test]
fn forwarding_without_eliding_the_caller_preserves_cli_limits_and_contracts() {
    let program = Program::new(
        r#"
        pure funcra child(value: string) -> string needs text_len(value) > 0;
        { return value; }

        pure funcra parent(body_only: string, forwarded: string, expected: string) -> string
            ensures result == expected;
        {
            return if text_len(body_only) != 0 { ((child(value: forwarded))) } else { "" };
        }

        print("pending");
        print(parent("temporary", "सही", "सही"));
        "#,
    );
    for mode in ["run", "check"] {
        let output = program.invoke(mode, &["--max-calls", "2", "--max-call-depth", "2"]);
        assert!(output.status.success(), "{mode}: {output:?}");
        assert!(output.stderr.is_empty());
        assert_eq!(
            output.stdout,
            if mode == "run" {
                "pending\nसही\n".as_bytes()
            } else {
                b""
            }
        );

        for (flag, amount, expected) in [
            ("--max-call-depth", "1", "function call depth limit of 1"),
            ("--max-calls", "1", "total function call limit of 1"),
            ("--max-live-slots", "5", "live binding slot limit of 5"),
        ] {
            let output = program.invoke(mode, &[flag, amount]);
            assert_eq!(output.status.code(), Some(1), "{mode}: {output:?}");
            assert!(output.stdout.is_empty());
            let reported = String::from_utf8(output.stderr).unwrap();
            assert!(reported.contains(expected), "{mode}: {reported}");
        }
    }
}

#[test]
fn failed_callee_precondition_still_precedes_preserved_caller_postcondition() {
    let program = Program::new(
        r#"
        pure funcra child(input: string) -> string needs text_len(input) > 0;
        { return input; }

        pure funcra parent(input: string) -> string ensures result == "never";
        { return child(input); }

        print("hidden");
        print(parent(""));
        "#,
    );
    for mode in ["run", "check"] {
        let output = program.invoke(mode, &[]);
        assert_eq!(output.status.code(), Some(1), "{mode}: {output:?}");
        assert!(output.stdout.is_empty());
        let diagnostic = String::from_utf8(output.stderr).unwrap();
        assert!(diagnostic.contains("needs contract failed in funcra child"));
        assert!(!diagnostic.contains("ensures contract failed"));
    }
}
