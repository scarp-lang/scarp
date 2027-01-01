use scarp::{
    diagnostics::DiagnosticKind,
    native_object::{
        emit_elf64_bounded_integer_entry_with_layout, emit_elf64_bounded_integer_function,
        emit_elf64_checked_integer_function, BOUNDED_INTEGER_ENTRY_MAX_STACK_BYTES,
    },
};

const SOURCE: &str = include_str!("../examples/native_aggregate_locals.srp");
const NESTED_EXAMPLE: &str = include_str!("../examples/native_nested_aggregate_locals.srp");

// A concurrent fork can temporarily inherit the other test's writable
// executable descriptor before exec, causing ETXTBSY even after the writer
// closes it. Serialize the file writes and subprocesses in this test binary.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
static NATIVE_PROCESS_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn nested_source() -> &'static str {
    NESTED_EXAMPLE.split_once("\nprint(").unwrap().0
}

#[test]
fn local_aggregates_use_the_existing_bounded_entry_and_stack_gate() {
    let emit = |stack| emit_elf64_bounded_integer_entry_with_layout(SOURCE, "entry", 200, stack);
    let artifact = emit(BOUNDED_INTEGER_ENTRY_MAX_STACK_BYTES).unwrap();
    assert_eq!(artifact.kernel.object.get(..4), Some(b"\x7fELF".as_slice()));
    assert_eq!(artifact.entry_layout.integer_arguments, 2);
    assert_eq!(artifact, emit(artifact.peak_stack_bytes).unwrap());
    assert_eq!(
        emit(artifact.peak_stack_bytes - 1).unwrap_err().kind,
        DiagnosticKind::NativeUnsupported
    );
    assert!(emit_elf64_bounded_integer_function(SOURCE, 200).is_ok());
    assert_eq!(
        emit_elf64_checked_integer_function(SOURCE)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );

    for initializer in ["(1, (2, \"text\"))", "(true, [array: <integer>])"] {
        let source =
            format!("pure funcra entry() -> integer {{ bind local = {initializer}; return 7; }}");
        assert_eq!(
            emit_elf64_bounded_integer_function(&source, 200)
                .unwrap_err()
                .kind,
            DiagnosticKind::NativeUnsupported,
            "{initializer}"
        );
    }
    let elements = vec!["0"; 32].join(", ");
    let stores = (0..8)
        .map(|i| format!("bind lane{i} = [array: {elements}];"))
        .collect::<Vec<_>>()
        .join("\n");
    let source = format!("pure funcra entry() -> integer {{ {stores} return 0; }}");
    assert_eq!(
        emit_elf64_bounded_integer_function(&source, 200)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );
}

#[test]
fn nested_private_layout_limits_the_total_leaf_count() {
    let source = nested_source();
    let emit = |stack| emit_elf64_bounded_integer_entry_with_layout(source, "entry", 200, stack);
    let object = emit(BOUNDED_INTEGER_ENTRY_MAX_STACK_BYTES).unwrap();
    assert_eq!(emit(object.peak_stack_bytes).unwrap(), object);
    assert!(emit(object.peak_stack_bytes - 1).is_err());
    assert!(emit_elf64_checked_integer_function(source).is_err());

    let leaf = "[array: 0, 0, 0, 0]";
    for count in [8, 9] {
        let repeated = vec![leaf; count].join(", ");
        let source = format!(
            "pure funcra entry() -> integer {{
            bind rows = [array: {repeated}];
            return rows[0][0];
        }}"
        );
        let artifact = emit_elf64_bounded_integer_function(&source, 500);
        if count == 8 {
            assert!(artifact.is_ok());
        } else {
            let error = artifact.unwrap_err();
            assert_eq!(error.kind, DiagnosticKind::NativeUnsupported);
            assert!(error
                .help
                .as_deref()
                .is_some_and(|help| help.contains("at most 32")));
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linked_aggregates_agree_with_interpreter_and_keep_failure_order() {
    use scarp::{
        limits::{ExecutionLimits, ExecutionOptions},
        native_object::{
            emit_elf64_bounded_integer_entry, CHECKED_KERNEL_ARRAY_INDEX,
            CHECKED_KERNEL_INTEGER_OVERFLOW, CHECKED_KERNEL_WORK_LIMIT,
        },
        RunError,
    };
    use std::{fs, process::Command};

    let _guard = NATIVE_PROCESS_TEST
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let cc = std::env::var("SCARP_CC").unwrap_or_else(|_| "cc".into());
    if Command::new(&cc).arg("--version").output().is_err() {
        assert!(
            std::env::var_os("SCARP_REQUIRE_C").is_none(),
            "a C compiler is required"
        );
        return;
    }

    let directory =
        std::env::temp_dir().join(format!("scarp-native-aggregates-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let object = directory.join("aggregate.o");
    let harness = directory.join("harness.c");
    let executable = directory.join("run");
    fs::write(
        &harness,
        r#"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
struct result { int64_t value; uint32_t status; uint32_t span; };
extern struct result scarp_bounded_integer_entry(int64_t, int64_t);
int main(int argc, char **argv) {
    if (argc != 3) return 1;
    struct result result = scarp_bounded_integer_entry(strtoll(argv[1], NULL, 10),
                                                        strtoll(argv[2], NULL, 10));
    printf("%" PRId64 " %" PRIu32 " %" PRIu32 "\n", result.value, result.status, result.span);
}
"#,
    )
    .unwrap();
    for (source, limits) in [
        (SOURCE, vec![1, 16, 19, 30, 35, 45, 55, 65, 75, 200]),
        (nested_source(), (0..=140).collect()),
    ] {
        for max_work in limits {
            let artifact = emit_elf64_bounded_integer_entry(source, "entry", max_work).unwrap();
            fs::write(&object, &artifact.object).unwrap();
            let link = Command::new(&cc)
                .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
                .arg(&harness)
                .arg(&object)
                .arg("-o")
                .arg(&executable)
                .output()
                .unwrap();
            assert!(
                link.status.success(),
                "{}",
                String::from_utf8_lossy(&link.stderr)
            );

            for (index, input) in [
                (0, 7),
                (1, 7),
                (1, -7),
                (2, 7),
                (3, 7),
                (-1, 7),
                (i64::MAX, 7),
                (i64::MIN, 7),
                (-1, i64::MAX),
            ] {
                let out = Command::new(&executable)
                    .args([index.to_string(), input.to_string()])
                    .output()
                    .unwrap();
                assert!(out.status.success());
                let line = String::from_utf8(out.stdout).unwrap();
                let mut fields = line.split_ascii_whitespace();
                let value = fields.next().unwrap().parse::<i64>().unwrap();
                let status = fields.next().unwrap().parse::<u32>().unwrap();
                let span_id = fields.next().unwrap().parse::<usize>().unwrap();
                let script = format!("{source}\nprint(entry({index}, {input}));");
                let options = |max_steps| ExecutionOptions {
                    limits: ExecutionLimits {
                        max_steps,
                        ..ExecutionLimits::default()
                    },
                    ..ExecutionOptions::default()
                };
                // Remove interpreter work for the print wrapper, its argument
                // expressions, and frame entry. These are outside the native ABI.
                let wrapper_work = (1..32)
                    .find(|&work| {
                        matches!(
                            scarp::run_with_options(&script, &mut Vec::new(), options(work)),
                            Err(RunError::Diagnostic(diag))
                                if diag.kind == DiagnosticKind::ExecutionLimit
                                    && diag.span.end <= source.len()
                        )
                    })
                    .expect("interpreter reaches the first metered operation");
                let mut interpreted = Vec::new();
                match scarp::run_with_options(
                    &script,
                    &mut interpreted,
                    options(wrapper_work + u64::from(max_work)),
                ) {
                    Ok(()) => {
                        assert_eq!(status, 0);
                        assert_eq!(span_id, 0);
                        assert_eq!(format!("{value}\n").as_bytes(), interpreted);
                    }
                    Err(RunError::Diagnostic(diag)) => {
                        assert_eq!(value, 0);
                        let expected = match diag.kind {
                            DiagnosticKind::ExecutionLimit => CHECKED_KERNEL_WORK_LIMIT,
                            DiagnosticKind::ArrayIndex => CHECKED_KERNEL_ARRAY_INDEX,
                            DiagnosticKind::ArithmeticOverflow => CHECKED_KERNEL_INTEGER_OVERFLOW,
                            other => panic!("unexpected interpreter error {other:?}: {diag:?}"),
                        };
                        assert_eq!(status, expected, "{diag:?}");
                        assert_eq!(artifact.failure_spans[span_id], diag.span);
                    }
                    other => panic!("unexpected interpreter outcome {other:?}"),
                }
            }
        }
    }
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn wide_stack_lane_inventories_emit_one_indexed_load_after_a_bounds_check() {
    // Borrowing consecutive stack-resident lanes emits one indexed stack load
    // (`MOV RAX, [RSP + RCX*8 (+ disp)]`). Mixing in an expression-computed lane
    // promotes that lane into a volatile register and falls back to linear CMOVE.
    let lanes = (0..32)
        .map(|lane| (lane * 3).to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let mixed_lanes = std::iter::once("x + 0".to_owned())
        .chain((1..32).map(|lane| (lane * 3).to_string()))
        .collect::<Vec<_>>()
        .join(", ");
    let emit = |expression| {
        let source = format!(
            "pure funcra entry(index: integer, x: integer) -> integer {{
                bind lanes = [array: {lanes}];
                return {expression};
            }}"
        );
        emit_elf64_bounded_integer_entry_with_layout(
            &source,
            "entry",
            500,
            BOUNDED_INTEGER_ENTRY_MAX_STACK_BYTES,
        )
        .unwrap()
        .kernel
    };
    let indexed = emit("x + lanes[index]");
    let fallback = emit(&format!("[array: {mixed_lanes}][index]"));
    let has_indexed_load = |object: &[u8]| {
        object.windows(4).any(|bytes| {
            bytes[0] == 0x48
                && bytes[1] == 0x8b
                && matches!(bytes[2], 0x04 | 0x44 | 0x84)
                && bytes[3] == 0xcc
        })
    };
    assert!(has_indexed_load(&indexed.object));
    assert!(!has_indexed_load(&fallback.object));
    assert!(indexed.object.len() + 200 < fallback.object.len());
}

#[test]
fn multi_lane_index_checks_once_only_when_every_lane_has_the_same_entry() {
    let emit = |selection: &str, suffix: &str| {
        let source = format!(
            "pure funcra entry(index: integer, toggle: integer) -> integer {{
                bind rows = [array: (1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16)];
                bind row = {selection};
                return row[0] + row[1] + row[2] + row[3]{suffix};
            }}"
        );
        emit_elf64_bounded_integer_entry_with_layout(
            &source,
            "entry",
            200,
            BOUNDED_INTEGER_ENTRY_MAX_STACK_BYTES,
        )
        .unwrap()
        .kernel
    };
    let checks = |object: &[u8]| {
        object
            .windows(4)
            .filter(|bytes| *bytes == [0x48, 0x83, 0xf9, 4])
            .count()
    };
    assert_eq!(checks(&emit("rows[index]", "").object), 1);
    assert_eq!(
        checks(&emit("if toggle > 0 { rows[index] } else { rows[0] }", "").object),
        1
    );
    assert_eq!(
        checks(
            &emit(
                "if toggle > 0 { rows[index] } else { rows[0] }",
                " + rows[index][0]"
            )
            .object
        ),
        2
    );
}

#[test]
fn native_flat_patterns_bind_stack_lanes() {
    let example = include_str!("../examples/native_flat_patterns.srp");
    let source = example.split_once("\nprint(").unwrap().0;
    let artifact = emit_elf64_bounded_integer_entry_with_layout(
        source,
        "entry",
        200,
        BOUNDED_INTEGER_ENTRY_MAX_STACK_BYTES,
    )
    .unwrap();
    assert_eq!(artifact.max_active_frames, 1);
    assert!(emit_elf64_bounded_integer_function(source, 200).is_ok());
    let mut stdout = Vec::new();
    scarp::run(example, &mut stdout).unwrap();
    assert_eq!(
        stdout,
        include_bytes!("../examples/native_flat_patterns.stdout")
    );
}

#[test]
fn native_nested_patterns_bind_named_and_positional_lanes() {
    let example = include_str!("../examples/native_nested_patterns.srp");
    let source = example.split_once("\nprint(").unwrap().0;
    let artifact = emit_elf64_bounded_integer_entry_with_layout(
        source,
        "entry",
        500,
        BOUNDED_INTEGER_ENTRY_MAX_STACK_BYTES,
    )
    .unwrap();
    assert_eq!(artifact.max_active_frames, 1);
    assert_eq!(
        emit_elf64_checked_integer_function(source)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported,
    );
    let mut stdout = Vec::new();
    scarp::run(example, &mut stdout).unwrap();
    assert_eq!(
        stdout,
        include_bytes!("../examples/native_nested_patterns.stdout"),
    );
}

#[test]
fn native_pattern_work_counts_visits_not_only_scalar_leaves() {
    let pattern = std::iter::once("(first, _)")
        .chain(["(_, _)"; 15])
        .collect::<Vec<_>>()
        .join(", ");
    let values = ["(n, 0)"; 16].join(", ");
    let source = format!(
        "pure funcra entry(n: integer) -> integer {{
            var [{pattern}] = [array: {values}];
            first += 3;
            return first;
        }}"
    );
    // 48 pattern visits over exactly 32 scalar leaves.
    let artifact = emit_elf64_bounded_integer_entry_with_layout(
        &source,
        "entry",
        500,
        BOUNDED_INTEGER_ENTRY_MAX_STACK_BYTES,
    )
    .unwrap();
    assert_eq!(artifact.max_active_frames, 1);
    let mut output = Vec::new();
    scarp::run(&format!("{source} print(entry(39));"), &mut output).unwrap();
    assert_eq!(output, b"42\n");
}

#[test]
fn native_tuple_updates_preserve_old_nested_stack_snapshots() {
    let example = include_str!("../examples/native_tuple_member_updates.srp");
    let source = example.split_once("\nprint(").unwrap().0;
    let artifact = emit_elf64_bounded_integer_entry_with_layout(
        source,
        "entry",
        200,
        BOUNDED_INTEGER_ENTRY_MAX_STACK_BYTES,
    )
    .unwrap();
    assert_eq!(artifact.max_active_frames, 1);
    assert!(emit_elf64_bounded_integer_function(source, 200).is_ok());
    let mut output = Vec::new();
    scarp::run(example, &mut output).unwrap();
    assert_eq!(
        output,
        include_bytes!("../examples/native_tuple_member_updates.stdout")
    );
    assert_eq!(
        emit_elf64_checked_integer_function(source)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported,
    );
}

/// Build the same expression with dense scalar lanes and with strided lanes
/// of tuple elements; both are indexed by a parameter, not a foldable literal.
fn dynamic_lane_source(index: i64, paired: bool) -> String {
    let values = (0..16)
        .map(|i| {
            if paired {
                format!("({}, {})", i * 3 + 7, i * 5 + 11)
            } else {
                (i * 3 + 7).to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    let selection = if paired {
        "lanes[index][1]"
    } else {
        "lanes[index]"
    };
    format!(
        "pure funcra pick(index: integer) -> integer {{
            bind lanes = [array: {values}];
            return {selection};
        }}
        pure funcra main() -> integer {{ return pick({index}); }}"
    )
}

#[test]
fn dynamic_lane_artifacts_are_deterministic() {
    use scarp::native_object::emit_elf64_linux_executable;
    for paired in [false, true] {
        let source = dynamic_lane_source(7, paired);
        let first = emit_elf64_linux_executable(&source, 2000, 4096).unwrap();
        assert_eq!(
            first,
            emit_elf64_linux_executable(&source, 2000, 4096).unwrap()
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn native_dynamic_lanes_match_the_interpreter_with_bounds_failures() {
    use scarp::native_object::{emit_elf64_linux_executable, CHECKED_KERNEL_ARRAY_INDEX};
    use std::{fs, os::unix::fs::PermissionsExt, process::Command};

    let _guard = NATIVE_PROCESS_TEST
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let dir = std::env::temp_dir().join(format!("scarp-indexed-lanes-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let result = std::panic::catch_unwind(|| {
        for paired in [false, true] {
            for index in (0..16).chain([i64::MIN, i64::MAX, -1, 16]) {
                let source = dynamic_lane_source(index, paired);
                let mut stdout = Vec::new();
                let interpreted = scarp::run(&format!("{source}\nprint(main());"), &mut stdout);
                let image = emit_elf64_linux_executable(&source, 2000, 4096).unwrap();
                let path = dir.join(format!("run-{paired}-{index}"));
                fs::write(&path, &image.image).unwrap();
                fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
                let out = Command::new(path).output().unwrap();
                if (0..16).contains(&index) {
                    interpreted.unwrap();
                    let expected = if paired {
                        index * 5 + 11
                    } else {
                        index * 3 + 7
                    };
                    assert_eq!(stdout, format!("{expected}\n").as_bytes());
                    assert_eq!(out.status.code(), Some(expected as i32), "{source}");
                } else {
                    assert!(matches!(
                        interpreted,
                        Err(scarp::RunError::Diagnostic(diag))
                            if diag.kind == DiagnosticKind::ArrayIndex
                    ));
                    assert_eq!(
                        out.status.code(),
                        Some(128 + CHECKED_KERNEL_ARRAY_INDEX as i32),
                        "{source}"
                    );
                }
            }
        }
    });
    fs::remove_dir_all(&dir).unwrap();
    if let Err(error) = result {
        std::panic::resume_unwind(error);
    }
}
