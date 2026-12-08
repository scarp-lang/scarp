use scarp::native_object::{
    emit_elf64_bounded_integer_function, emit_elf64_checked_integer_function,
};

const MIXED_LOOPS: &str = include_str!("../examples/native_bounded_loops.srp");

const SUM: &str = "pure funcra f(n: integer) -> integer {
    var i = n;
    var total = 0;
    while i > 0 {
        total += i;
        i -= 1;
    }
    return total;
}";

#[test]
fn bounded_loop_objects_are_deterministic_and_opt_in() {
    let first = emit_elf64_bounded_integer_function(SUM, 1000).unwrap();
    let second = emit_elf64_bounded_integer_function(SUM, 1000).unwrap();
    assert_eq!(first, second);
    assert_ne!(
        first.object,
        emit_elf64_bounded_integer_function(SUM, 1001)
            .unwrap()
            .object
    );
    assert!(first
        .object
        .windows(b"\0scarp_bounded_integer_function\0".len())
        .any(|part| part == b"\0scarp_bounded_integer_function\0"));
    assert!(emit_elf64_checked_integer_function(SUM).is_err());
    assert!(emit_elf64_bounded_integer_function(SUM, 0).is_ok());
    for span in first.failure_spans {
        assert!(SUM.get(span.start..span.end).is_some());
    }
}

#[test]
fn bounded_native_rejects_unsupported_effects_and_calls() {
    for source in [
        "funcra f() -> integer { return 1; }",
        "pure funcra f(n: integer) -> integer { return f(n); }",
        "pure funcra f() -> integer { bind a = [array: (1, \"text\")]; return 1; }",
        "pure funcra f() -> integer { return 1; } print(f());",
    ] {
        assert!(
            emit_elf64_bounded_integer_function(source, 100).is_err(),
            "{source}"
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn native_loops_match_interpreter_and_exhaust_budget_per_invocation() {
    use scarp::{
        diagnostics::Span,
        native_object::{
            CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_REPEAT_COUNT, CHECKED_KERNEL_WORK_LIMIT,
        },
        RunError,
    };
    use std::{fs, process::Command};

    let cc = std::env::var_os("SCARP_CC").unwrap_or_else(|| "cc".into());
    if Command::new(&cc).arg("--version").output().is_err() {
        assert!(
            std::env::var_os("SCARP_REQUIRE_C").is_none(),
            "C compiler required"
        );
        return;
    }
    let directory =
        std::env::temp_dir().join(format!("scarp-native-bounded-{}", std::process::id()));
    fs::create_dir(&directory).unwrap();
    let object = directory.join("function.o");
    let harness = directory.join("harness.c");
    let binary = directory.join("harness");
    fs::write(
        &harness,
        r#"#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
struct result { int64_t value; uint32_t status; uint32_t span_id; };
extern struct result scarp_bounded_integer_function(int64_t);
int main(int argc, char **argv) {
    alarm(5);
    if (argc != 2) return 1;
    int64_t input = strtoll(argv[1], NULL, 10);
    for (int i = 0; i < 2; ++i) {
        struct result r = scarp_bounded_integer_function(input);
        printf("%" PRId64 " %" PRIu32 " %" PRIu32 "\n", r.value, r.status, r.span_id);
    }
    return 0;
}
"#,
    )
    .unwrap();
    let control = "pure funcra f(n: integer) -> integer {
        var i = 0; var total = 0;
        while i < n {
            i += 1;
            if i == 2 { continue; }
            if i == 5 { break; }
            bind item = i * 2;
            total += item;
        }
        return total;
    }";
    let nested = "pure funcra f(n: integer) -> integer {
        var i = 0; var total = 0;
        while i < n {
            var j = 0;
            while j < 3 {
                j += 1;
                total += i + j;
            }
            i += 1;
        }
        return total;
    }";
    let short = "pure funcra f(n: integer) -> integer {
        var i = n;
        while i > 0 and (i == 1 or 12 / i >= 0) {
            i -= 1;
        }
        return i;
    }";
    let constant = "pure funcra f(n: integer) -> integer { return 42; }";
    let failure = "pure funcra f(n: integer) -> integer { return n / 0; }";
    let counted = "pure funcra f(n: integer) -> integer {
        var total = 0;
        repeat n as i { total += i; }
        return total;
    }";
    let counted_nested = "pure funcra f(n: integer) -> integer {
        var total = 0;
        repeat n as i {
            repeat 4 as j {
                if j == 1 { continue; }
                if j == 3 { break; }
                total += i + j;
            }
        }
        return total;
    }";
    let count_snapshot = "pure funcra f(n: integer) -> integer {
        var count = n;
        var total = 0;
        repeat count as i {
            count = 0;
            total += i + 1;
        }
        return total;
    }";
    let early_return = "pure funcra f(n: integer) -> integer {
        repeat n as i {
            if i == 2 { return i + 10; }
        }
        return 0;
    }";
    let mixed = MIXED_LOOPS.split_once("\nprint(").unwrap().0;
    let cases = [
        (constant, 0, 0, true),
        (constant, 1, 0, true),
        (constant, 2, 0, false),
        (constant, u32::MAX, 0, false),
        (failure, 0, 8, true),
        (failure, 4, 8, true),
        (failure, 5, 8, false),
        (failure, 100, 8, false),
        (SUM, 1000, 10, false),
        (SUM, 1000, 0, false),
        (SUM, 1000, -3, false),
        (SUM, 0, 0, true),
        (SUM, 5, 10, true),
        (SUM, 100, 1000000, true),
        (control, 1000, 10, false),
        (nested, 1000, 4, false),
        (short, 1000, 0, false),
        (short, 1000, 4, false),
        (counted, 1000, 0, false),
        (counted, 1000, 1, false),
        (counted, 1000, 10, false),
        (counted, 1000, -1, false),
        (counted, 100, i64::MAX, true),
        (counted, 0, -1, true),
        (counted_nested, 1000, 4, false),
        (count_snapshot, 1000, 5, false),
        (early_return, 1000, 10, false),
        (early_return, 1000, 2, false),
        (mixed, 1000, 3, false),
        (mixed, 1000, 0, false),
    ];
    let link_object = |bytes: &[u8]| {
        fs::write(&object, bytes).unwrap();
        let link = Command::new(&cc)
            .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
            .arg(&harness)
            .arg(&object)
            .arg("-o")
            .arg(&binary)
            .output()
            .unwrap();
        assert!(
            link.status.success(),
            "{}",
            String::from_utf8_lossy(&link.stderr)
        );
    };
    let run_linked = |argument: i64| {
        let result = Command::new(&binary)
            .arg(argument.to_string())
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "native harness exited with {} for argument {argument}",
            result.status
        );
        let stdout = std::str::from_utf8(&result.stdout).unwrap();
        let rows = stdout.lines().collect::<Vec<_>>();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], rows[1], "meter must reset on each invocation");
        let values = rows[0].split_whitespace().collect::<Vec<_>>();
        assert_eq!(values.len(), 3);
        (
            values[0].parse::<i64>().unwrap(),
            values[1].parse::<u32>().unwrap(),
            values[2].parse::<usize>().unwrap(),
        )
    };
    let invoke = |source: &str, allowance, argument: i64| {
        let artifact = emit_elf64_bounded_integer_function(source, allowance).unwrap();
        link_object(&artifact.object);
        let (value, status, id) = run_linked(argument);
        (value, status, id, artifact.failure_spans)
    };
    for (source, allowance, argument, exhausted) in cases {
        let (value, status, id, spans) = invoke(source, allowance, argument);
        if exhausted {
            assert_eq!(value, 0);
            assert_eq!(status, CHECKED_KERNEL_WORK_LIMIT);
            let span = spans[id];
            let text = &source[span.start..span.end];
            if source == constant {
                assert_eq!(text, if allowance == 0 { "return 42;" } else { "42" });
            } else if source == failure && allowance == 4 {
                assert_eq!(text, "/");
            }
        } else {
            let mut expected = Vec::new();
            match scarp::run(&format!("{source} print(f({argument}));"), &mut expected) {
                Ok(()) => {
                    assert_eq!(format!("{value}\n").as_bytes(), expected);
                    assert_eq!((status, id), (0, 0));
                }
                Err(RunError::Diagnostic(error)) => {
                    let expected_status = match error.kind {
                        scarp::diagnostics::DiagnosticKind::DivisionByZero => {
                            CHECKED_KERNEL_DIVISION_BY_ZERO
                        }
                        scarp::diagnostics::DiagnosticKind::RepeatCount => {
                            CHECKED_KERNEL_REPEAT_COUNT
                        }
                        _ => panic!("{error:?}"),
                    };
                    assert_eq!(value, 0);
                    assert_eq!(status, expected_status);
                    assert_eq!(spans[id], error.span);
                    assert!(expected.is_empty());
                }
                Err(error) => panic!("{error:?}"),
            }
        }
    }

    let source = "// गणना\npure funcra f(n: integer) -> integer { repeat n as i {} return 7; }";
    let token_span = |text: &str, prefix: &str| {
        let start = source.find(prefix).unwrap() + prefix.len();
        assert_eq!(&source[start..start + text.len()], text);
        Span::new(start, start + text.len())
    };
    let count = token_span("n", "repeat ");
    let index = token_span("i", "repeat n as ");
    let return_start = source.find("return 7;").unwrap();
    let return_statement = Span::new(return_start, return_start + "return 7;".len());
    let literal = token_span("7", "return ");
    for (argument, expected_trace) in [
        (0, &[count, count, count, return_statement, literal][..]),
        (
            1,
            &[
                count,
                count,
                count,
                index,
                count,
                count,
                return_statement,
                literal,
            ],
        ),
    ] {
        for (allowance, &expected_span) in expected_trace.iter().enumerate() {
            let (value, status, id, spans) = invoke(source, allowance as u32, argument);
            assert_eq!(
                (value, status, spans[id]),
                (0, CHECKED_KERNEL_WORK_LIMIT, expected_span)
            );
        }
        let (value, status, id, _) = invoke(source, expected_trace.len() as u32, argument);
        assert_eq!((value, status, id), (7, 0, 0));
    }
    for (allowance, expected_status) in [
        (1, CHECKED_KERNEL_WORK_LIMIT),
        (2, CHECKED_KERNEL_REPEAT_COUNT),
    ] {
        let (value, status, id, spans) = invoke(source, allowance, -1);
        assert_eq!((value, status, spans[id]), (0, expected_status, count));
    }

    let source = "pure funcra f(n: integer) -> integer { repeat n / 0 as i {} return 7; }";
    let slash = source.find('/').unwrap();
    for (allowance, expected_status) in [
        (4, CHECKED_KERNEL_WORK_LIMIT),
        (5, CHECKED_KERNEL_DIVISION_BY_ZERO),
    ] {
        let (value, status, id, spans) = invoke(source, allowance, -1);
        assert_eq!(
            (value, status, spans[id]),
            (0, expected_status, Span::new(slash, slash + 1))
        );
    }
    // Keep 20 local lanes alive across the loop to exercise a full-width
    // RSP displacement for its count/index. Check budgets around repeat
    // entry, loop backedges, and return.
    let mut wide = "// गिनती\npure funcra f(n: integer) -> integer { var sum = 0; ".to_string();
    for i in 1..=20 {
        wide.push_str(&format!("bind a{i} = n + {i}; "));
    }
    wide.push_str("repeat n as outer { repeat 3 as inner { if inner == 1 { continue; } sum += outer + inner; } } return sum");
    for i in 1..=20 {
        wide.push_str(&format!(" + a{i}"));
    }
    wide.push_str("; }");
    let compare_interpreter = |source: &str, args: &[i64], allowances: &[u32]| {
        let max_work = |max_steps| scarp::ExecutionOptions {
            limits: scarp::ExecutionLimits {
                max_steps,
                ..scarp::ExecutionLimits::default()
            },
            ..scarp::ExecutionOptions::default()
        };
        let scripts: Vec<_> = args
            .iter()
            .map(|argument| format!("{source} print(f({argument}));"))
            .collect();
        let wrapper_costs: Vec<_> = scripts
            .iter()
            .map(|script| {
                (0..128)
                    .find(|&steps| {
                        matches!(
                            scarp::run_with_options(script, &mut Vec::new(), max_work(steps)),
                            Err(RunError::Diagnostic(error))
                                if error.kind == scarp::diagnostics::DiagnosticKind::ExecutionLimit
                                    && error.span.end <= source.len()
                        )
                    })
                    .expect("find first metered operation inside the function")
            })
            .collect();
        for &allowance in allowances {
            let artifact = emit_elf64_bounded_integer_function(source, allowance).unwrap();
            link_object(&artifact.object);
            for ((argument, script), wrapper) in args.iter().zip(&scripts).zip(&wrapper_costs) {
                let (value, status, id) = run_linked(*argument);
                let mut expected = Vec::new();
                match scarp::run_with_options(
                    script,
                    &mut expected,
                    max_work(wrapper + u64::from(allowance)),
                ) {
                    Ok(()) => {
                        assert_eq!((status, id), (0, 0));
                        assert_eq!(format!("{value}\n").as_bytes(), expected);
                    }
                    Err(RunError::Diagnostic(error)) => {
                        use scarp::diagnostics::DiagnosticKind;
                        let expected_status = match error.kind {
                            DiagnosticKind::ExecutionLimit => CHECKED_KERNEL_WORK_LIMIT,
                            DiagnosticKind::RepeatCount => CHECKED_KERNEL_REPEAT_COUNT,
                            DiagnosticKind::DivisionByZero => CHECKED_KERNEL_DIVISION_BY_ZERO,
                            DiagnosticKind::ArithmeticOverflow => {
                                scarp::native_object::CHECKED_KERNEL_INTEGER_OVERFLOW
                            }
                            DiagnosticKind::InvalidShift => {
                                scarp::native_object::CHECKED_KERNEL_INVALID_SHIFT
                            }
                            _ => panic!("unexpected interpreter failure {error:?}"),
                        };
                        assert_eq!(value, 0);
                        assert_eq!(
                            status, expected_status,
                            "n={argument}, allowance={allowance}"
                        );
                        assert_eq!(
                            artifact.failure_spans[id], error.span,
                            "n={argument}, allowance={allowance}"
                        );
                        assert!(expected.is_empty());
                    }
                    Err(other) => panic!("unexpected interpreter outcome {other:?}"),
                }
            }
        }
    };

    let args = [-1, 0, 1, 2];
    compare_interpreter(
        &wide,
        &args,
        &[
            0, 1, 79, 80, 81, 82, 83, 84, 85, 92, 106, 125, 153, 175, 224, 512,
        ],
    );

    // RHS can read the old LHS. Isolate arithmetic overflow from earlier
    // division failures, and cover negative operands in every bitwise update.
    let update_args = [i64::MIN, -100, -4, -1, 0, 1, 5, 63, 64, i64::MAX];
    let allowances = [0, 2, 3, 4, 5, 6, 7, 8, 9, 15, 23, 64];
    for body in [
        "var acc = n; acc += acc; return acc;",
        "var acc = n; acc -= 7; return acc;",
        "var acc = n; acc += 4 / n; return acc;",
        "var acc = n; acc &= -17; acc |= 32; acc ^= -3; return acc;",
        "var acc = n; acc ^= 123; acc <<= n; acc >>= 1; return acc;",
    ] {
        let source = format!("// जोड़\npure funcra f(n: integer) -> integer {{ {body} }}");
        compare_interpreter(&source, &update_args, &allowances);
    }

    // Metered binary expressions must read their RHS without reversing
    // subtraction/ordering, materialize canonical Boolean values, and
    // keep RHS errors and lazy evaluation ahead of the outer operation.
    let binary_args = [i64::MIN, -17, -3, -2, -1, 0, 1, 7, 17, i64::MAX];
    let binary_allowances = [0, 1, 3, 4, 5, 6, 8, 11, 17, 25, 48, 120];
    for body in [
        "return (n + 17) - 7;",
        "return (1 + n) - n;",
        "return (n & -17) | (n ^ 32);",
        "if n < -2 { return -2; } if n <= 0 { return 0; } if n != 7 { return 10; } return 7;",
        "if n > 0 and n >= 7 { return 10; } if n == -2 { return 20; } return 30;",
        "if (n < -2) == (n < 0) { return 1; } return 0;",
        "if n == 0 or (9 / n) >= 3 { return 1; } return 0;",
        "return ((n << 3) ^ 125) + (9 % n);",
    ] {
        let source = format!("// क्रम\npure funcra f(n: integer) -> integer {{ {body} }}");
        compare_interpreter(&source, &binary_args, &binary_allowances);
    }

    // Branch joins select exactly one payload. Outer values remain live
    // across the join; a failure in the unselected arm must stay dormant.
    let join_args = [i64::MIN, -8, -3, -1, 0, 1, 2, 7, 10, i64::MAX];
    for body in [
        "return if n == 0 { 30 } else { 90 / n };",
        "return n - if n < 0 { if n == -3 { n } else { -n } } else { n + 1 };",
        "bind flag = if n < 0 { n < -3 } else { n == 0 }; if flag { return n; } return -7;",
        "var total = 0; repeat 3 as i { total += if n == i { n } else { 99 / (n - i) }; } return total;",
    ] {
        let source = format!("// चयन\npure funcra f(n: integer) -> integer {{ {body} }}");
        compare_interpreter(&source, &join_args, &[0, 1, 2, 4, 6, 8, 11, 14, 17, 24, 40, 120]);
    }

    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn mixed_loop_example_runs_in_the_interpreter() {
    let mut output = Vec::new();
    scarp::run(MIXED_LOOPS, &mut output).unwrap();
    assert_eq!(
        output,
        include_bytes!("../examples/native_bounded_loops.stdout")
    );
}

#[test]
fn counted_repeat_is_supported_only_by_the_bounded_native_api() {
    let source = "pure funcra f(n: integer) -> integer {
        var total = 0;
        repeat n as i { total += i; }
        return total;
    }";
    let first = emit_elf64_bounded_integer_function(source, 1000).unwrap();
    let second = emit_elf64_bounded_integer_function(source, 1000).unwrap();
    assert_eq!(first, second);
    assert!(emit_elf64_checked_integer_function(source).is_err());
}
