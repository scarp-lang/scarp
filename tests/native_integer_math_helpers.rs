//! Differential coverage of ordinary signed integer helpers in the native
//! pipeline: the scalar IR retains checked semantics and source work charges.
use scarp::{
    diagnostics::{DiagnosticKind, Span},
    native_object::{
        emit_elf64_bounded_integer_function, emit_elf64_checked_integer_function,
        emit_elf64_linux_executable, emit_pe32plus_windows_executable,
    },
};

#[test]
fn bounded_math_helper_output_is_deterministic_and_shared_by_both_targets() {
    let source = "pure funcra main() -> integer { return integer_sign(-1) + integer_abs(-38); }";
    let object = emit_elf64_bounded_integer_function(source, 100).unwrap();
    assert_eq!(
        object,
        emit_elf64_bounded_integer_function(source, 100).unwrap()
    );
    // The legacy unbounded integer-function subset intentionally stays strict.
    assert_eq!(
        emit_elf64_checked_integer_function(source)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );
    let elf = emit_elf64_linux_executable(source, 100, 4096).unwrap();
    let pe = emit_pe32plus_windows_executable(source, 100, 4096).unwrap();
    assert!(elf.image.starts_with(b"\x7fELF"));
    assert!(pe.image.starts_with(b"MZ"));
}

#[test]
fn native_abs_records_the_original_operand_span() {
    let source = "pure funcra f(x: integer) -> integer { return integer_abs(x + 1); }";
    let offset = source.find("x + 1").unwrap();
    let operand = Span::new(offset, offset + "x + 1".len());
    let object = emit_elf64_bounded_integer_function(source, 100).unwrap();
    assert!(object.failure_spans.contains(&operand));
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
mod host {
    #[cfg(target_os = "linux")]
    use scarp::native_object::{
        emit_elf64_linux_executable as emit, write_elf64_linux_executable_new as write,
    };
    #[cfg(target_os = "windows")]
    use scarp::native_object::{
        emit_pe32plus_windows_executable as emit, write_pe32plus_windows_executable_new as write,
    };
    use scarp::{
        diagnostics::DiagnosticKind,
        native_object::{
            CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_INTEGER_OVERFLOW,
            CHECKED_KERNEL_WORK_LIMIT,
        },
        RunError,
    };
    use std::{
        fs,
        path::{Path, PathBuf},
        process::Command,
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct Workspace(PathBuf);
    impl Workspace {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let root = std::env::temp_dir().join(format!(
                "scarp-native-math-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            Self(root)
        }
        fn execute(&self, label: &str, source: &str, work: u32) -> i32 {
            let artifact = emit(source, work, 8192)
                .unwrap_or_else(|e| panic!("{label}: native compilation failed: {e:?}"));
            let image = self.0.join(format!("{label}.exe"));
            write(&image, &artifact.image).unwrap();
            execute(&image)
        }
        fn compare(&self, label: &str, source: &str, expected: i32) {
            let mut output = Vec::new();
            scarp::run(&format!("{source}\nprint(main());"), &mut output)
                .unwrap_or_else(|e| panic!("{label}: interpretation failed: {e:?}"));
            assert_eq!(output, format!("{expected}\n").as_bytes(), "{label}");
            assert_eq!(self.execute(label, source, 8192), expected, "{label}");
        }
    }
    impl Drop for Workspace {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn execute(path: &Path) -> i32 {
        // Linux may briefly inherit an open writer from a parallel spawn.
        // Retry the exact ETXTBSY launch error, never an incorrect exit status.
        for attempt in 0..=6 {
            match Command::new(path).status() {
                Ok(status) => return status.code().expect("native status"),
                Err(e)
                    if cfg!(target_os = "linux") && e.raw_os_error() == Some(26) && attempt < 6 =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(e) => panic!("{}: {e}", path.display()),
            }
        }
        unreachable!()
    }

    #[test]
    fn full_width_abs_and_sign_compare_to_rust_and_interpreter() {
        let workspace = Workspace::new();
        let cases = [
            i64::MAX,
            i64::MAX - 1,
            i64::MIN + 1,
            i64::MIN + 2,
            -4_294_967_297,
            -4_294_967_296,
            -4_294_967_295,
            -2_147_483_649,
            -2_147_483_648,
            -2_147_483_647,
            -65536,
            -32768,
            -256,
            -128,
            -17,
            -2,
            -1,
            0,
            1,
            2,
            17,
            127,
            128,
            255,
            256,
            32767,
            32768,
            65536,
            2_147_483_647,
            2_147_483_648,
            2_147_483_649,
            4_294_967_295,
            4_294_967_296,
            4_294_967_297,
            0x0123_4567_89ab_cdef,
            -0x0123_4567_89ab_cdef,
            0x5555_aaaa_5555_aaaa,
            -0x5555_aaaa_5555_aaaa,
        ];
        for (i, x) in cases.into_iter().enumerate() {
            let sign = x.signum();
            let magnitude = x.checked_abs().unwrap();
            let source = format!(
                "pure funcra check(x: integer, magnitude: integer, sign: integer) -> integer {{
                    if integer_abs(x) != magnitude {{ return 1; }}
                    if integer_sign(x) != sign {{ return 2; }}
                    if integer_sign(integer_abs(x)) != integer_abs(sign) {{ return 3; }}
                    return 37;
                 }}
                 pure funcra main() -> integer {{
                    return check({x}, {magnitude}, {sign});
                 }}"
            );
            workspace.compare(&format!("value-{i}"), &source, 37);
        }
        let source = "pure funcra check(x: integer) -> integer {
            return if integer_sign(x) == -1 { 37 } else { 1 };
        }
        pure funcra main() -> integer {
            return check(-9223372036854775808);
        }";
        workspace.compare("min-sign", source, 37);
    }

    #[test]
    fn fault_order_lazy_branches_and_nested_math_calls() {
        let workspace = Workspace::new();
        for (i, (body, expected)) in [
            ("return integer_abs(-9223372036854775808);",
                Err((DiagnosticKind::ArithmeticOverflow, CHECKED_KERNEL_INTEGER_OVERFLOW))),
            ("return integer_abs(1 / 0);",
                Err((DiagnosticKind::DivisionByZero, CHECKED_KERNEL_DIVISION_BY_ZERO))),
            ("return integer_sign(1 / 0);",
                Err((DiagnosticKind::DivisionByZero, CHECKED_KERNEL_DIVISION_BY_ZERO))),
            ("return integer_sign(integer_abs(-9223372036854775808));",
                Err((DiagnosticKind::ArithmeticOverflow, CHECKED_KERNEL_INTEGER_OVERFLOW))),
            ("return if true { 37 } else { integer_abs(-9223372036854775808) };", Ok(37)),
            ("return if false { integer_sign(1 / 0) } else { 37 };", Ok(37)),
            ("return if false and integer_abs(-9223372036854775808) == 0 { 1 } else { 37 };", Ok(37)),
            ("return if true or integer_sign(1 / 0) == 0 { 37 } else { 1 };", Ok(37)),
            ("return integer_abs(-37) * integer_sign(1);", Ok(37)),
            ("return integer_abs(integer_sign(-9223372036854775808) * 37);", Ok(37)),
            ("return integer_sign(integer_sign(-1)) + 38;", Ok(37)),
            ("return integer_abs(-9223372036854775807) - 9223372036854775770;", Ok(37)),
            ("var count: integer = 0; repeat 10 as i { count += integer_abs(i - 3); } return count;", Ok(27)),
        ].into_iter().enumerate() {
            let source = format!("pure funcra main() -> integer {{ {body} }}");
            let label = format!("fault-lazy-{i}");
            match expected {
                Ok(value) => workspace.compare(&label, &source, value),
                Err((kind, status)) => {
                    let mut output = Vec::new();
                    assert!(matches!(
                        scarp::run(&format!("{source}\nprint(main());"), &mut output),
                        Err(RunError::Diagnostic(ref error)) if error.kind == kind
                    ), "{label}");
                    assert!(output.is_empty());
                    assert_eq!(
                        workspace.execute(&label, &source, 8192),
                        128 + status as i32, "{label}"
                    );
                }
            }
        }
    }

    #[test]
    fn native_work_allowance_preserves_both_call_charges() {
        let workspace = Workspace::new();
        let minimum = |name: &str, body: &str| {
            let source = format!("pure funcra main() -> integer {{ return {body}; }}");
            (0..32)
                .find(|work| {
                    let status = workspace.execute(&format!("{name}-{work}"), &source, *work);
                    if status == 1 {
                        true
                    } else {
                        assert_eq!(status, 128 + CHECKED_KERNEL_WORK_LIMIT as i32);
                        false
                    }
                })
                .expect("work bound for scalar helper")
        };
        let literal = minimum("literal", "1");
        assert_eq!(minimum("abs", "integer_abs(1)"), literal + 3);
        assert_eq!(minimum("sign", "integer_sign(1)"), literal + 3);
        assert_eq!(
            minimum("sign-abs", "integer_sign(integer_abs(1))"),
            literal + 6
        );
    }
}
