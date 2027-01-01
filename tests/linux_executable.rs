use scarp::diagnostics::DiagnosticKind;
use scarp::native_object::emit_elf64_linux_executable;

// A concurrent fork can inherit a writable staging descriptor until it execs,
// making the published image temporarily busy for execution in the other test.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
static NATIVE_PROCESS_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct NativeProcessTest {
    path: std::path::PathBuf,
    _guard: std::sync::MutexGuard<'static, ()>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl NativeProcessTest {
    fn new(name: &str) -> Self {
        let _guard = NATIVE_PROCESS_TEST
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let path = std::env::temp_dir().join(format!("scarp-{name}-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self { path, _guard }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for NativeProcessTest {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

const SOURCE: &str = "
    pure funcra compute(x: integer) -> integer {
        var count = 0;
        repeat x as i { count += i; }
        return count;
    }
    pure funcra main() -> integer { return compute(10); }
";

#[test]
fn standalone_elf_has_a_deterministic_executable_envelope() {
    let first = emit_elf64_linux_executable(SOURCE, 1000, 4096).unwrap();
    let second = emit_elf64_linux_executable(SOURCE, 1000, 4096).unwrap();
    assert_eq!(first, second);
    assert_eq!(&first.image[..7], b"\x7fELF\x02\x01\x01");
    assert_eq!(&first.image[16..20], &[2, 0, 62, 0]);
    assert_eq!(&first.image[64..72], &[1, 0, 0, 0, 5, 0, 0, 0]);
    assert_eq!(
        &first.image[120..128],
        &[0x51, 0xe5, 0x74, 0x64, 6, 0, 0, 0]
    );
    assert_eq!(first.max_active_frames, 2);
    assert!(first.peak_stack_bytes < 4096);
    let exact = emit_elf64_linux_executable(SOURCE, 1000, first.peak_stack_bytes).unwrap();
    assert_eq!(first, exact);
    assert_eq!(
        emit_elf64_linux_executable(SOURCE, 1000, first.peak_stack_bytes - 1)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported,
    );
}

#[test]
fn executable_rejects_unsupported_programs_before_writing() {
    for source in [
        "pure funcra other() -> integer { return 0; }",
        "pure funcra main(x: integer) -> integer { return x; }",
        "pure funcra main() -> float { return 1.0; }",
        "pure funcra main() -> integer { return main(); }",
        "pure funcra main() -> integer { bind x: tensor<float, 1> = [4.0]; return 0; }",
        "pure funcra main() -> integer { bind x = to_u128(1); return to_integer(x); }",
        "pure funcra main() -> integer { return to_integer(to_u8(bigint(\"1\"))); }",
        "pure funcra main() -> integer { return 0; } print(main());",
    ] {
        let error = emit_elf64_linux_executable(source, 1000, 4096).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::NativeUnsupported, "{source}");
    }
}

#[test]
fn bounded_native_functions_compile_width_qualified_aggregate_lanes() {
    let source = "
        pure funcra compute(input: integer, by: integer) -> integer {
            var result = to_u8(input);
            result >>= by;
            var values = [array: result, to_u8(19)];
            bind snapshot = values;
            values = [array: to_u8(1), values[1]];
            return to_integer(snapshot[0]) + to_integer(values[0]);
        }
        pure funcra main() -> integer { return compute(130, 1); }
    ";
    let image = emit_elf64_linux_executable(source, 1000, 4096).unwrap();
    assert_eq!(image.max_active_frames, 2);
    assert_eq!(
        image,
        emit_elf64_linux_executable(source, 1000, 4096).unwrap()
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn native_fixed_width_signedness_and_failures_match_the_interpreter() {
    use scarp::native_object::write_elf64_linux_executable_new;
    use std::process::Command;

    let directory = NativeProcessTest::new("fixed-native");
    let cases = [
        ("to_integer((to_i8(a) >> b) + to_i8(4))", -8, 2, None),
        ("to_integer(to_i8(a) >>> b)", -128, 1, None),
        ("to_integer(to_i8(a) << b) + 100", -33, 1, None),
        ("to_integer(~to_u8(a) & to_u8(b))", 0, 63, None),
        (
            "to_integer((~to_u64(a) / to_u64(b)) % to_u64(100))",
            0,
            5,
            None,
        ),
        ("if ~to_u64(a) > to_u64(b) { 3 } else { 9 }", 0, 1, None),
        ("if to_i64(a) < to_i64(b) { 5 } else { 8 }", -2, 1, None),
        ("to_integer(to_i16(a) * to_i16(b))", 8, 9, None),
        ("to_integer(to_isize(a + b))", 12, 30, None),
        ("to_integer(to_usize(a) / to_usize(b))", 48, 4, None),
        ("to_integer(-to_u16(a))", 0, 1, None),
        (
            "to_integer(to_i8(a) + to_i8(b))",
            127,
            1,
            Some((DiagnosticKind::FixedIntegerOverflow, 129)),
        ),
        (
            "to_integer(~to_u64(a) + to_u64(b))",
            0,
            1,
            Some((DiagnosticKind::FixedIntegerOverflow, 129)),
        ),
        (
            "to_integer(~to_u64(a) * to_u64(b))",
            0,
            2,
            Some((DiagnosticKind::FixedIntegerOverflow, 129)),
        ),
        (
            "to_integer(to_u32(a) - to_u32(b))",
            0,
            1,
            Some((DiagnosticKind::FixedIntegerOverflow, 129)),
        ),
        (
            "to_integer(to_i8(a) % to_i8(b))",
            -128,
            -1,
            Some((DiagnosticKind::FixedIntegerOverflow, 129)),
        ),
        (
            "to_integer(-to_i16(a))",
            -32768,
            0,
            Some((DiagnosticKind::FixedIntegerOverflow, 129)),
        ),
        (
            "to_integer(-to_u16(a))",
            1,
            0,
            Some((DiagnosticKind::FixedIntegerOverflow, 129)),
        ),
        (
            "to_integer(to_u32(a) / to_u32(b))",
            1,
            0,
            Some((DiagnosticKind::DivisionByZero, 130)),
        ),
        (
            "to_integer(to_u8(a) << b)",
            3,
            8,
            Some((DiagnosticKind::InvalidShift, 131)),
        ),
        (
            "to_integer(to_i16(a) >> b)",
            3,
            -1,
            Some((DiagnosticKind::InvalidShift, 131)),
        ),
        (
            "to_integer(to_u8(a))",
            256,
            0,
            Some((DiagnosticKind::NumericConversion, 142)),
        ),
        (
            "to_integer(to_i8(a))",
            -129,
            0,
            Some((DiagnosticKind::NumericConversion, 142)),
        ),
        (
            "to_integer(to_u64(a))",
            -1,
            0,
            Some((DiagnosticKind::NumericConversion, 142)),
        ),
        (
            "to_integer(~to_u64(a))",
            0,
            0,
            Some((DiagnosticKind::NumericConversion, 142)),
        ),
    ];
    for (index, (expression, a, b, failure)) in cases.into_iter().enumerate() {
        let source = format!(
            "pure funcra vm(a: integer, b: integer) -> integer {{ return {expression}; }}
             pure funcra main() -> integer {{ return vm({a}, {b}); }}"
        );
        let interpreted = format!("{source}\nprint(main());");
        let expected = if let Some((kind, status)) = failure {
            assert_eq!(
                scarp::check(&interpreted).unwrap_err().kind,
                kind,
                "{expression}"
            );
            status
        } else {
            let mut output = Vec::new();
            scarp::run(&interpreted, &mut output).unwrap();
            String::from_utf8(output).unwrap().trim().parse().unwrap()
        };
        let image = emit_elf64_linux_executable(&source, 1000, 4096).unwrap();
        let path = directory.path.join(format!("case-{index}"));
        write_elf64_linux_executable_new(&path, &image.image).unwrap();
        let ran = Command::new(&path).output().unwrap();
        assert_eq!(ran.status.code(), Some(expected), "{expression}");
        assert!(ran.stdout.is_empty() && ran.stderr.is_empty());
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn native_fixed_intrinsics_match_the_interpreter_at_each_width() {
    use scarp::native_object::write_elf64_linux_executable_new;
    use std::process::Command;

    let directory = NativeProcessTest::new("native-intrinsics");
    for (kind, width, signed) in [
        ("i8", 8, true),
        ("u8", 8, false),
        ("i16", 16, true),
        ("u16", 16, false),
        ("i32", 32, true),
        ("u32", 32, false),
        ("i64", 64, true),
        ("u64", 64, false),
        ("isize", 64, true),
        ("usize", 64, false),
    ] {
        let top = width - 1;
        let byte_shift = width - 8;
        let minimum = if signed { "one << top" } else { "zero" };
        let doubled_max = if signed { "-two" } else { "maximum - one" };
        let signed_cases = if signed {
            "if saturating_mul(minimum, two) != minimum { return 19; }
             if saturating_mul(minimum, -one) != maximum { return 20; }
             if saturating_add(minimum, -one) != minimum { return 21; }
             if saturating_sub(maximum, -one) != maximum { return 22; }"
        } else {
            ""
        };
        let source = format!(
            "pure funcra verify(input: integer) -> integer {{
                bind zero = to_{kind}(0);
                bind one = to_{kind}(1);
                bind two = to_{kind}(2);
                bind top = {top};
                bind minimum = {minimum};
                bind maximum = ~minimum;
                bind a = overflowing_add(if input == 0 {{ maximum }} else {{ one }}, one);
                if a[1] != (input == 0) {{ return 1; }}
                if a[0] != (if input == 0 {{ minimum }} else {{ two }}) {{ return 2; }}
                if wrapping_add(maximum, one) != minimum {{ return 3; }}
                if wrapping_sub(minimum, one) != maximum {{ return 4; }}
                if wrapping_mul(maximum, two) != {doubled_max} {{ return 5; }}
                if saturating_add(maximum, one) != maximum {{ return 6; }}
                if saturating_sub(minimum, one) != minimum {{ return 7; }}
                if saturating_mul(maximum, two) != maximum {{ return 8; }}
                bind b = overflowing_sub(minimum, one);
                bind c = overflowing_mul(maximum, two);
                if b[0] != maximum or not b[1] {{ return 9; }}
                if c[0] != {doubled_max} or not c[1] {{ return 10; }}
                bind exact_sub = overflowing_sub(two, one);
                bind exact_mul = overflowing_mul(two, two);
                if exact_sub[0] != one or exact_sub[1] {{ return 11; }}
                if exact_mul[0] != to_{kind}(4) or exact_mul[1] {{ return 12; }}
                if bits_count_ones(~zero) != {width} or bits_count_ones(to_{kind}(85)) != 4 {{
                    return 13;
                }}
                if bits_leading_zeros(zero) != {width} or bits_trailing_zeros(zero) != {width} {{
                    return 14;
                }}
                if bits_leading_zeros(one) != top or bits_trailing_zeros(one << top) != top {{
                    return 15;
                }}
                if bits_reverse(one) != one << top or bits_reverse(one << top) != one {{
                    return 16;
                }}
                if bits_swap_bytes(one) != one << {byte_shift} {{ return 17; }}
                if bits_rotate_left(one, top) != one << top
                    or bits_rotate_right(one, 1) != one << top
                    or bits_rotate_left(one << top, 1) != one
                    or bits_rotate_right(~zero, 0) != ~zero {{
                    return 18;
                }}
                {signed_cases}
                return 0;
            }}
            pure funcra main() -> integer {{ return verify(0) + verify(1) * 2; }}"
        );
        let mut interpreter = Vec::new();
        scarp::run(&format!("{source}\nprint(main());"), &mut interpreter)
            .unwrap_or_else(|error| panic!("{kind}: {error:?}"));
        assert_eq!(interpreter, b"0\n", "{kind}");
        let image = emit_elf64_linux_executable(&source, 4096, 4096)
            .unwrap_or_else(|error| panic!("{kind}: {error:?}"));
        let path = directory.path.join(kind);
        write_elf64_linux_executable_new(&path, &image.image).unwrap();
        assert_eq!(
            Command::new(path).status().unwrap().code(),
            Some(0),
            "{kind}"
        );

        for (name, count) in [("bits_rotate_left", -1), ("bits_rotate_right", width)] {
            let source = format!(
                "pure funcra main() -> integer {{ return to_integer({name}(to_{kind}(1), {count})); }}"
            );
            assert_eq!(
                scarp::check(&format!("{source}\nprint(main());"))
                    .unwrap_err()
                    .kind,
                DiagnosticKind::InvalidShift,
                "{kind} {name} {count}",
            );
            let image = emit_elf64_linux_executable(&source, 100, 4096).unwrap();
            let path = directory.path.join(format!("{kind}-{name}"));
            write_elf64_linux_executable_new(&path, &image.image).unwrap();
            assert_eq!(
                Command::new(path).status().unwrap().code(),
                Some(131),
                "{kind} {name} {count}",
            );
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux_process_results_match_interpreter_and_checked_failures() {
    use scarp::native_object::write_elf64_linux_executable_new;
    use std::{fs, process::Command};

    let directory = NativeProcessTest::new("linux-exe");
    let program = directory.path.join("program.srp");
    fs::write(&program, SOURCE).unwrap();
    let binary = directory.path.join("program");
    let result = Command::new(env!("CARGO_BIN_EXE_scarp"))
        .args(["native-exe", "linux-x86_64", "1000", "4096"])
        .arg(&program)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{:?}",
        String::from_utf8_lossy(&result.stderr)
    );

    let mut interpreter = Vec::new();
    scarp::run(&format!("{SOURCE}\nprint(main());"), &mut interpreter).unwrap();
    let expected = String::from_utf8(interpreter)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let actual = Command::new(&binary).output().unwrap();
    assert_eq!(actual.status.code(), Some(expected));
    assert!(actual.stdout.is_empty() && actual.stderr.is_empty());

    for (i, (expression, work, code)) in [
        ("0", 100, 0),
        ("125", 100, 125),
        ("126", 100, 126),
        ("-1", 100, 126),
        ("9223372036854775807 + 1", 100, 129),
        ("1 / 0", 100, 130),
        ("1 << 64", 100, 131),
        ("1", 0, 132),
    ]
    .into_iter()
    .enumerate()
    {
        let source = format!("pure funcra main() -> integer {{ return {expression}; }}");
        let executable = emit_elf64_linux_executable(&source, work, 4096).unwrap();
        let path = directory.path.join(format!("case-{i}"));
        write_elf64_linux_executable_new(&path, &executable.image).unwrap();
        assert_eq!(
            Command::new(&path).status().unwrap().code(),
            Some(code),
            "{expression}"
        );
    }
    let bytes = fs::read(&binary).unwrap();
    assert_eq!(
        write_elf64_linux_executable_new(&binary, &bytes)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::AlreadyExists,
    );
    assert_eq!(fs::read(&binary).unwrap(), bytes);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn constant_branch_join_matches_interpreter_and_preserves_controlled_failures() {
    use scarp::native_object::write_elf64_linux_executable_new;
    use std::process::Command;

    let directory = NativeProcessTest::new("constant-branch-join");
    for (index, (expression, expected, failure)) in [
        ("(if 2 < 3 { 2 * 3 } else { 1 / 0 }) + 4", 10, None),
        (
            "(if 2 > 3 { 2 * 3 } else { 1 / 0 }) + 4",
            130,
            Some(DiagnosticKind::DivisionByZero),
        ),
        (
            "(if 3 > 1 { 9223372036854775807 } else { 0 }) + 1",
            129,
            Some(DiagnosticKind::ArithmeticOverflow),
        ),
        (
            "if (if 1 != 2 { 2 * 3 } else { -1 }) == 6 { 21 } else { 1 / 0 }",
            21,
            None,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let source = format!("pure funcra main() -> integer {{ return {expression}; }}");
        let interpreted = format!("{source}\nprint(main());");
        let mut stdout = Vec::new();
        match failure {
            Some(kind) => {
                assert!(matches!(
                    scarp::run(&interpreted, &mut stdout),
                    Err(scarp::RunError::Diagnostic(error)) if error.kind == kind
                ));
                assert!(stdout.is_empty());
            }
            None => {
                scarp::run(&interpreted, &mut stdout).unwrap();
                assert_eq!(stdout, format!("{expected}\n").as_bytes());
            }
        }
        let image = emit_elf64_linux_executable(&source, 100, 4096).unwrap();
        let path = directory.path.join(format!("branch-{index}"));
        write_elf64_linux_executable_new(&path, &image.image).unwrap();
        let execution = Command::new(&path).output().unwrap();
        assert_eq!(execution.status.code(), Some(expected), "{expression}");
        assert!(execution.stdout.is_empty() && execution.stderr.is_empty());

        let starved = emit_elf64_linux_executable(&source, 0, 4096).unwrap();
        let path = directory.path.join(format!("starved-{index}"));
        write_elf64_linux_executable_new(&path, &starved.image).unwrap();
        assert_eq!(Command::new(path).status().unwrap().code(), Some(132));
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn native_local_addresses_preserve_identity_and_distinct_storage() {
    use scarp::native_object::write_elf64_linux_executable_new;
    use std::process::Command;

    let source = r#"
        funcra check_parameter(value: integer) -> integer {
            bind duplicate = value;
            if address_of(value) == address_of(duplicate) { return 5; }
            return 0;
        }

        funcra main() -> integer {
            var x = 42;
            bind first = address_of(x);
            x = 99;
            if first != address_of(x) { return 1; }
            bind y = 99;
            if first == address_of(y) { return 2; }
            if first == to_usize(0) { return 3; }
            if first % to_usize(8) != to_usize(0) { return 4; }
            return check_parameter(x);
        }
    "#;
    let directory = NativeProcessTest::new("native-address");
    let image = emit_elf64_linux_executable(source, 1000, 4096).unwrap();
    let path = directory.path.join("program");
    write_elf64_linux_executable_new(&path, &image.image).unwrap();
    assert_eq!(Command::new(path).status().unwrap().code(), Some(0));
}

#[test]
fn x86_pause_emits_native_linux_instruction_without_a_runtime_library() {
    let source = "funcra main() -> integer {
        repeat 3 as step { x86_pause(); }
        return 7;
    }";
    let compiled = emit_elf64_linux_executable(source, 1000, 4096).unwrap();
    assert_eq!(
        compiled,
        emit_elf64_linux_executable(source, 1000, 4096).unwrap(),
    );
    assert!(
        compiled.image.windows(2).any(|bytes| bytes == [0xf3, 0x90]),
        "the standalone ELF must contain the x86 PAUSE encoding",
    );

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use scarp::native_object::write_elf64_linux_executable_new;
        let directory = NativeProcessTest::new("native-pause");
        let binary = directory.path.join("pause");
        write_elf64_linux_executable_new(&binary, &compiled.image).unwrap();
        assert_eq!(
            std::process::Command::new(binary).status().unwrap().code(),
            Some(7)
        );
    }
}
