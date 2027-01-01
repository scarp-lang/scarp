//! Native ordinary integer bit builtins agree with independently calculated
//! i64/u64 bit-pattern results, and preserve argument faults and work charges.
use scarp::{
    diagnostics::{DiagnosticKind, Span},
    native_object::{
        emit_elf64_bounded_integer_function, emit_elf64_checked_integer_function,
        emit_elf64_linux_executable, emit_pe32plus_windows_executable,
    },
};

#[test]
fn bounded_native_bit_calls_are_target_independent_and_keep_count_spans() {
    let source = "pure funcra main() -> integer { return bits_rotate_left(1, 32 + 32); }";
    let span = source.find("32 + 32").unwrap();
    let count_span = Span::new(span, span + "32 + 32".len());
    let object = emit_elf64_bounded_integer_function(source, 100).unwrap();
    assert_eq!(
        object,
        emit_elf64_bounded_integer_function(source, 100).unwrap()
    );
    assert_eq!(object.failure_spans.last(), Some(&count_span));
    assert_eq!(
        emit_elf64_checked_integer_function(source)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );
    let linux = emit_elf64_linux_executable(source, 100, 4096).unwrap();
    let windows = emit_pe32plus_windows_executable(source, 100, 4096).unwrap();
    assert!(linux.image.starts_with(b"\x7fELF"));
    assert!(windows.image.starts_with(b"MZ"));
    let unsupported = "pure funcra main() -> integer { return text_len(\"abc\"); }";
    assert_eq!(
        emit_elf64_bounded_integer_function(unsupported, 100)
            .unwrap_err()
            .kind,
        DiagnosticKind::NativeUnsupported
    );
    for supported in [
        "pure funcra main() -> integer { return integer_abs(-1); }",
        "pure funcra main() -> integer { return integer_gcd(2, 3); }",
    ] {
        assert!(emit_elf64_bounded_integer_function(supported, 100).is_ok());
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "windows", target_os = "linux")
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
            CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_INVALID_SHIFT,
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
                "scarp-native-integer-bits-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            Self(root)
        }
        fn exit(&self, label: &str, source: &str, work: u32) -> i32 {
            let image = emit(source, work, 4096).unwrap_or_else(|e| panic!("{label}: {e:?}"));
            let path = self.0.join(format!("{label}.exe"));
            write(&path, &image.image).unwrap();
            execute(&path)
        }
    }
    impl Drop for Workspace {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn execute(path: &Path) -> i32 {
        for attempt in 0..=6 {
            match Command::new(path).status() {
                Ok(status) => return status.code().expect("normal native exit"),
                Err(error)
                    if cfg!(target_os = "linux")
                        && error.raw_os_error() == Some(26)
                        && attempt < 6 =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(error) => panic!("{path:?}: {error}"),
            }
        }
        unreachable!()
    }

    fn interpret(source: &str) -> Result<Vec<u8>, RunError> {
        let mut out = Vec::new();
        scarp::run(&format!("{source}\nprint(main());"), &mut out)?;
        Ok(out)
    }

    const FUNCTIONS: &str = r#"
        pure funcra compare(x: integer, shift: integer, ones: integer,
                            leading: integer, trailing: integer, reverse: integer,
                            swapped: integer, left: integer, right: integer) -> integer {
            if bits_count_ones(x) != ones { return 1; }
            if bits_leading_zeros(x) != leading { return 2; }
            if bits_trailing_zeros(x) != trailing { return 3; }
            if bits_reverse(x) != reverse { return 4; }
            if bits_swap_bytes(x) != swapped { return 5; }
            if bits_rotate_left(x, shift) != left { return 6; }
            if bits_rotate_right(x, shift) != right { return 7; }
            if bits_rotate_right(bits_rotate_left(x, shift), shift) != x { return 8; }
            if bits_reverse(bits_reverse(x)) != x { return 9; }
            if bits_swap_bytes(bits_swap_bytes(x)) != x { return 10; }
            return 37;
        }
    "#;

    #[test]
    fn native_integer_bits_cover_boundaries_and_nested_calls() {
        let workspace = Workspace::new();
        let values = [
            0,
            1,
            -1,
            2,
            -2,
            i64::MIN,
            i64::MAX,
            i64::MIN + 1,
            0x0123_4567_89ab_cdef,
            0xfedc_ba98_7654_3210_u64 as i64,
            0x0000_0000_80ff_aa55,
            0x5555_aaaa_5555_aaaa,
        ];
        for (index, x) in values.into_iter().enumerate() {
            let shift = [0, 1, 31, 32, 63, 7, 16, 48, 8, 56, 23, 40][index];
            let pattern = x as u64;
            let source = format!(
                "{FUNCTIONS}\npure funcra main() -> integer {{ return compare({x}, {shift}, {}, {}, {}, {}, {}, {}, {}); }}",
                pattern.count_ones(), pattern.leading_zeros(), pattern.trailing_zeros(),
                pattern.reverse_bits() as i64, pattern.swap_bytes() as i64,
                pattern.rotate_left(shift) as i64, pattern.rotate_right(shift) as i64,
            );
            assert_eq!(interpret(&source).unwrap(), b"37\n", "x={x}");
            assert_eq!(
                workspace.exit(&format!("value-{index}"), &source, 2048),
                37,
                "x={x}"
            );
        }
    }

    #[test]
    fn invalid_rotations_preserve_argument_order_and_lazy_branches() {
        use DiagnosticKind::{DivisionByZero, InvalidShift};
        let workspace = Workspace::new();
        for (index, (body, failure)) in [
            (
                "return bits_rotate_left(1, -1);",
                Some((InvalidShift, CHECKED_KERNEL_INVALID_SHIFT)),
            ),
            (
                "return bits_rotate_right(1, 64);",
                Some((InvalidShift, CHECKED_KERNEL_INVALID_SHIFT)),
            ),
            (
                "return bits_rotate_left(1, 9223372036854775807);",
                Some((InvalidShift, CHECKED_KERNEL_INVALID_SHIFT)),
            ),
            (
                "return bits_rotate_right(1 / 0, -1);",
                Some((DivisionByZero, CHECKED_KERNEL_DIVISION_BY_ZERO)),
            ),
            (
                "return bits_rotate_left(1, 1 / 0);",
                Some((DivisionByZero, CHECKED_KERNEL_DIVISION_BY_ZERO)),
            ),
            (
                "return if false { bits_rotate_left(1, 64) } else { 17 };",
                None,
            ),
            (
                "return if true { 17 } else { bits_rotate_right(1 / 0, -1) };",
                None,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let source = format!("pure funcra main() -> integer {{ {body} }}");
            let result = interpret(&source);
            let exit = match failure {
                Some((kind, status)) => {
                    assert!(
                        matches!(result, Err(RunError::Diagnostic(e)) if e.kind == kind),
                        "{body}"
                    );
                    128 + status as i32
                }
                None => {
                    assert_eq!(result.unwrap(), b"17\n");
                    17
                }
            };
            assert_eq!(
                workspace.exit(&format!("fault-{index}"), &source, 1024),
                exit
            );
        }
    }

    #[test]
    fn work_meter_charges_call_dispatch_and_kernel_operation() {
        let workspace = Workspace::new();
        let minimum = |label: &str, body: &str| {
            let source = format!("pure funcra main() -> integer {{ return {body}; }}");
            (0..32)
                .find(|work| {
                    let status = workspace.exit(&format!("{label}-{work}"), &source, *work);
                    if status == 1 {
                        true
                    } else {
                        assert_eq!(status, 128 + CHECKED_KERNEL_WORK_LIMIT as i32);
                        false
                    }
                })
                .unwrap()
        };
        let literal = minimum("literal", "1");
        for op in ["bits_count_ones(1)", "bits_reverse(-9223372036854775808)"] {
            // visit call, dispatch call, and execute builtin; the argument is
            // one literal visit, already accounted for by the reference.
            assert_eq!(minimum(op.split('(').next().unwrap(), op), literal + 3);
        }
        assert_eq!(minimum("rotate", "bits_rotate_left(1, 0)"), literal + 4);
    }

    #[test]
    fn cli_compiles_and_executes_native_integer_bits() {
        let workspace = Workspace::new();
        let source = workspace.0.join("main.srp");
        let binary = workspace.0.join("main.exe");
        fs::write(
            &source,
            r#"
            pure funcra check(value: integer) -> integer {
                return if bits_count_ones(value) == 64 { 37 } else { 99 };
            }
            pure funcra main() -> integer { return check(-1); }
        "#,
        )
        .unwrap();
        let target = if cfg!(target_os = "windows") {
            "windows-x86_64"
        } else {
            "linux-x86_64"
        };
        let result = Command::new(env!("CARGO_BIN_EXE_scarp"))
            .args(["native-exe", target, "1000", "4096"])
            .arg(&source)
            .arg("-o")
            .arg(&binary)
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        assert_eq!(execute(&binary), 37);
        let interpreter_source = workspace.0.join("interpret.srp");
        let text = fs::read_to_string(&source).unwrap();
        fs::write(&interpreter_source, format!("{text}\nprint(main());")).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_scarp"))
            .arg("exec")
            .arg(&interpreter_source)
            .output()
            .unwrap();
        assert!(run.status.success(), "{run:?}");
        assert_eq!(run.stdout, b"37\n");
    }
}
