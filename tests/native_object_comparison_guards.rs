use scarp::native_object::{
    emit_elf64_bounded_integer_function, emit_elf64_checked_integer_function,
};

fn text(object: &[u8]) -> &[u8] {
    let read = |offset| {
        usize::try_from(u64::from_le_bytes(
            object[offset..offset + 8].try_into().unwrap(),
        ))
        .unwrap()
    };
    let header = read(40) + 64;
    let start = read(header + 24);
    &object[start..start + read(header + 32)]
}

fn contains_compare_branch(code: &[u8], cc: u8) -> bool {
    code.windows(5)
        .any(|group| group == [0x48, 0x39, 0xc8, 0x0f, cc])
}

#[test]
fn bounded_guard_branches_on_comparison_flags_without_materializing_boolean() {
    let checks = [
        ("==", 0x85, 0x85),
        ("!=", 0x84, 0x84),
        ("<", 0x8d, 0x83),
        ("<=", 0x8f, 0x87),
        (">", 0x8e, 0x86),
        (">=", 0x8c, 0x82),
    ];
    for (op, signed_cc, unsigned_cc) in checks {
        for (left, right, cc) in [
            ("a", "b", signed_cc),
            ("~to_u64(a & 31)", "to_u64(b & 31)", unsigned_cc),
        ] {
            let source = format!(
                "pure funcra f(a: integer, b: integer)->integer {{
                    return if {left} {op} {right} {{ 123 }} else {{ 234 }};
                }}"
            );
            let a = emit_elf64_bounded_integer_function(&source, 100).unwrap();
            let b = emit_elf64_bounded_integer_function(&source, 100).unwrap();
            assert_eq!(a, b);
            assert!(contains_compare_branch(text(&a.object), cc), "{source}");
        }
    }

    let source = "pure funcra f(a: integer, b: integer)->integer {
        return if a < b { 123 } else { 234 };
    }";
    let legacy = emit_elf64_checked_integer_function(source).unwrap();
    let code = text(&legacy.object);
    assert!(code.windows(3).any(|group| group == [0x0f, 0x9c, 0xc0]));
    assert!(!contains_compare_branch(code, 0x8d));
}

#[test]
fn a_retained_comparison_and_short_circuit_keep_their_boolean() {
    let source = "pure funcra f(a: integer, b: integer)->integer {
        bind compare=a < b;
        return if compare and b != 0 { 123 } else { 234 };
    }";
    let artifact = emit_elf64_bounded_integer_function(source, 100).unwrap();
    assert!(text(&artifact.object)
        .windows(3)
        .any(|group| group == [0x0f, 0x9c, 0xc0]));
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn linked_comparison_guards_match_interpreter_across_signedness_and_failures() {
    use std::{fs, path::PathBuf, process::Command};

    use scarp::{
        diagnostics::DiagnosticKind,
        native_object::{CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_INTEGER_OVERFLOW},
        RunError,
    };

    let cc = std::env::var_os("SCARP_CC").unwrap_or_else(|| "cc".into());
    if Command::new(&cc).arg("--version").output().is_err() {
        assert!(std::env::var_os("SCARP_REQUIRE_C").is_none());
        return;
    }
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let dir = Cleanup(
        std::env::temp_dir().join(format!("scarp-native-guard-parity-{}", std::process::id())),
    );
    fs::create_dir(&dir.0).unwrap();
    let harness = dir.0.join("main.c");
    let object = dir.0.join("kernel.o");
    let output = dir.0.join("main");
    fs::write(
        &harness,
        r#"#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
struct result { int64_t value; uint32_t status; uint32_t span; };
extern struct result scarp_bounded_integer_function(int64_t, int64_t);
int main(int argc, char **argv) {
    alarm(5);
    for (int i = 1; i + 1 < argc; i += 2) {
        int64_t a = strtoll(argv[i], NULL, 10);
        int64_t b = strtoll(argv[i + 1], NULL, 10);
        struct result r = scarp_bounded_integer_function(a, b);
        printf("%" PRId64 " %" PRIu32 " %" PRIu32 "\n", r.value, r.status, r.span);
    }
    return 0;
}
"#,
    )
    .unwrap();
    let args = [i64::MIN, -65, -1, 0, 1, 62, 65, i64::MAX];
    let pairs: Vec<_> = args
        .into_iter()
        .flat_map(|a| args.into_iter().map(move |b| [a, b]))
        .collect();
    for (x, y) in [
        ("a", "b"),
        ("~to_u64(a & 31)", "to_u64(b & 31)"),
        ("~to_u64(a & 31)", "~to_u64(b & 31)"),
    ] {
        // Return a six-bit fingerprint for the six relations. The trailing
        // mixed conditional chooses runtime divide/overflow paths.
        let expression = ["==", "!=", "<", "<=", ">", ">="]
            .into_iter()
            .enumerate()
            .map(|(bit, op)| format!("(if {x} {op} {y} {{ {} }} else {{ 0 }})", 1 << bit))
            .collect::<Vec<_>>()
            .join(" + ");
        let source = format!(
            "// शर्त\r\npure funcra f(a: integer, b: integer)->integer {{
                bind bits = {expression};
                return if b == 0 {{ 1 / b }}
                         elif a < b {{ bits + (0 - a) }}
                         else {{ bits }};
            }}"
        );
        let artifact = emit_elf64_bounded_integer_function(&source, 500).unwrap();
        fs::write(&object, &artifact.object).unwrap();
        let linked = Command::new(&cc)
            .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
            .arg(&harness)
            .arg(&object)
            .arg("-o")
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            linked.status.success(),
            "{}",
            String::from_utf8_lossy(&linked.stderr)
        );
        let native = Command::new(&output)
            .args(pairs.iter().flatten().map(i64::to_string))
            .output()
            .unwrap();
        assert!(native.status.success());
        let stdout = String::from_utf8(native.stdout).unwrap();
        let rows: Vec<_> = stdout.lines().collect();
        assert_eq!(rows.len(), pairs.len());
        for (row, [a, b]) in rows.into_iter().zip(&pairs) {
            let fields: Vec<_> = row.split_whitespace().collect();
            assert_eq!(fields.len(), 3);
            let value = fields[0].parse::<i64>().unwrap();
            let status = fields[1].parse::<u32>().unwrap();
            let span_id = fields[2].parse::<usize>().unwrap();
            let mut interpreter = Vec::new();
            match scarp::run(&format!("{source} print(f({a},{b}));"), &mut interpreter) {
                Ok(()) => {
                    assert_eq!(format!("{value}\n").as_bytes(), interpreter);
                    assert_eq!((status, span_id), (0, 0));
                }
                Err(RunError::Diagnostic(error)) => {
                    let expected = match error.kind {
                        DiagnosticKind::DivisionByZero => CHECKED_KERNEL_DIVISION_BY_ZERO,
                        DiagnosticKind::ArithmeticOverflow => CHECKED_KERNEL_INTEGER_OVERFLOW,
                        kind => panic!("unexpected diagnostic {kind:?}: {error:?}"),
                    };
                    assert_eq!(
                        (value, status, artifact.failure_spans[span_id]),
                        (0, expected, error.span)
                    );
                    assert!(interpreter.is_empty());
                }
                Err(error) => panic!("{error:?}"),
            }
        }
    }
}

#[test]
fn bounded_signed_literal_guards_use_exact_immediate_flags() {
    let checks = [
        ("==", 0x85),
        ("!=", 0x84),
        ("<", 0x8d),
        ("<=", 0x8f),
        (">", 0x8e),
        (">=", 0x8c),
    ];
    for (op, condition) in checks {
        for (literal, instruction) in [
            ("0", &[0x48, 0x85, 0xc0][..]),
            ("127", &[0x48, 0x83, 0xf8, 127]),
            ("128", &[0x48, 0x3d, 128, 0, 0, 0]),
            ("2147483647", &[0x48, 0x3d, 255, 255, 255, 127]),
        ] {
            let source = format!(
                "pure funcra f(x: integer)->integer {{ return if x {op} {literal} {{ 101 }} else {{ 102 }}; }}"
            );
            let bounded = emit_elf64_bounded_integer_function(&source, 32).unwrap();
            let pattern = [instruction, &[0x0f, condition]].concat();
            assert!(
                text(&bounded.object)
                    .windows(pattern.len())
                    .any(|window| window == pattern),
                "missing direct flag branch for {source}"
            );
        }
    }

    for (expression, condition) in [("x < 2147483648", 0x8d), ("7 < x", 0x8d), ("x >= y", 0x8c)] {
        let source = format!(
            "pure funcra f(x: integer,y:integer)->integer {{ return if {expression} {{ 101 }} else {{ 102 }}; }}"
        );
        let bounded = emit_elf64_bounded_integer_function(&source, 32).unwrap();
        assert!(contains_compare_branch(text(&bounded.object), condition));
    }
}
