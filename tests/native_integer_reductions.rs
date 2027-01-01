//! Independent exact-magnitude oracles and native execution of integer GCD
//! and LCM. In particular, an intermediate magnitude 2^63 does not itself
//! mean GCD overflow, and a variadic LCM containing zero must not overflow.
use scarp::{
    diagnostics::Span,
    native_object::{
        emit_elf64_bounded_integer_function, emit_elf64_linux_executable,
        emit_pe32plus_windows_executable,
    },
};

#[test]
fn bounded_reductions_emit_both_native_images_with_source_spans() {
    let source = "pure funcra main() -> integer { return integer_gcd(42, 56); }";
    let object = emit_elf64_bounded_integer_function(source, 1024).unwrap();
    let start = source.find("integer_gcd").unwrap();
    let call = Span::new(start, start + "integer_gcd(42, 56)".len());
    assert!(object.failure_spans.contains(&call));
    assert_eq!(
        object,
        emit_elf64_bounded_integer_function(source, 1024).unwrap()
    );
    assert!(emit_elf64_linux_executable(source, 1024, 8192)
        .unwrap()
        .image
        .starts_with(b"\x7fELF"));
    assert!(emit_pe32plus_windows_executable(source, 1024, 8192)
        .unwrap()
        .image
        .starts_with(b"MZ"));
}

#[test]
fn reduction_envelope_is_bounded_independently_of_operand_magnitude() {
    // Dynamic operands ensure that the compiler must emit the shared
    // reduction body rather than relying solely on literal propagation.
    let small =
        "pure funcra reduce(a: integer, b: integer) -> integer { return integer_gcd(a, b); }
                 pure funcra main() -> integer { return reduce(2, 3); }";
    let large = "pure funcra reduce(a: integer, b: integer) -> integer { return integer_gcd(a, b); }
                 pure funcra main() -> integer { return reduce(-9223372036854775808, 7540113804746346429); }";
    let small_image = emit_elf64_linux_executable(small, 1000, 8192).unwrap();
    let large_image = emit_elf64_linux_executable(large, 1000, 8192).unwrap();
    let small_size = small_image.image.len();
    let large_size = large_image.image.len();
    assert!(small_size.abs_diff(large_size) <= 256);
    assert!(large_size < 100_000);
    eprintln!("dynamic binary gcd ELF bytes: small={small_size}, large={large_size}");

    // Source supports large variadic calls, but native expression lowering
    // is bounded. It must return E0049, not allocate an unbounded chain.
    let arguments = vec!["1"; 64].join(", ");
    let oversized = format!("pure funcra main() -> integer {{ return integer_gcd({arguments}); }}");
    let error = emit_elf64_bounded_integer_function(&oversized, 1000).unwrap_err();
    assert_eq!(
        error.kind,
        scarp::diagnostics::DiagnosticKind::NativeUnsupported
    );
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
mod host {
    use scarp::diagnostics::DiagnosticKind;
    #[cfg(target_os = "linux")]
    use scarp::native_object::{
        emit_elf64_linux_executable as emit, write_elf64_linux_executable_new as write,
    };
    #[cfg(target_os = "windows")]
    use scarp::native_object::{
        emit_pe32plus_windows_executable as emit, write_pe32plus_windows_executable_new as write,
    };
    use scarp::{
        native_object::{CHECKED_KERNEL_INTEGER_OVERFLOW, CHECKED_KERNEL_WORK_LIMIT},
        RunError,
    };
    use std::{
        fs,
        path::PathBuf,
        process::Command,
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct Workspace(PathBuf);

    impl Workspace {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let root = std::env::temp_dir().join(format!(
                "scarp-native-reductions-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            Self(root)
        }

        fn exit(&self, label: &str, source: &str, work: u32) -> i32 {
            let image = emit(source, work, 8192)
                .unwrap_or_else(|e| panic!("{label}: native compiler: {e:?}"));
            let exe = self.0.join(format!("{label}.exe"));
            write(&exe, &image.image).unwrap();
            for attempt in 0..=6 {
                match Command::new(&exe).status() {
                    Ok(status) => return status.code().expect("native process exit"),
                    Err(error)
                        if cfg!(target_os = "linux")
                            && error.raw_os_error() == Some(26)
                            && attempt < 6 =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(error) => panic!("{exe:?}: {error}"),
                }
            }
            unreachable!()
        }

        fn compare(&self, label: &str, source: &str, expected: i32) {
            let mut out = Vec::new();
            scarp::run(&format!("{source}\nprint(main());"), &mut out)
                .unwrap_or_else(|e| panic!("{label}: interpreter: {e:?}"));
            assert_eq!(out, format!("{expected}\n").as_bytes(), "{label}");
            assert_eq!(self.exit(label, source, 8192), expected, "{label}");
        }

        fn overflow(&self, label: &str, source: &str) {
            let mut out = Vec::new();
            assert!(
                matches!(
                    scarp::run(&format!("{source}\nprint(main());"), &mut out),
                    Err(RunError::Diagnostic(ref error))
                        if error.kind == DiagnosticKind::ArithmeticOverflow
                ),
                "{label}"
            );
            assert!(out.is_empty(), "{label}");
            assert_eq!(
                self.exit(label, source, 8192),
                128 + CHECKED_KERNEL_INTEGER_OVERFLOW as i32,
                "{label}"
            );
        }
    }

    impl Drop for Workspace {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A positive unsigned-u128 Euclidean oracle independent of the native
    /// implementation's signed-negative representation.
    fn gcd_oracle(values: &[i64]) -> i128 {
        fn pair(mut a: u128, mut b: u128) -> u128 {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        }
        let result = values
            .iter()
            .map(|x| i128::from(*x).unsigned_abs())
            .fold(0, pair);
        result as i128
    }

    fn lcm_oracle_binary(a: i64, b: i64) -> i128 {
        if a == 0 || b == 0 {
            0
        } else {
            (i128::from(a).abs() / gcd_oracle(&[a, b])) * i128::from(b).abs()
        }
    }

    const GCD_CHECK: &str = r#"
        pure funcra check(a: integer, b: integer, expected: integer) -> integer {
            return if integer_gcd(a, b) == expected { 1 } else { 0 };
        }
    "#;

    const LCM_CHECK: &str = r#"
        pure funcra check(a: integer, b: integer, expected: integer) -> integer {
            return if integer_lcm(a, b) == expected { 1 } else { 0 };
        }
    "#;

    #[test]
    fn dynamic_binary_gcd_matches_wide_oracle() {
        let workspace = Workspace::new();
        let vectors = [
            (2, 3),
            (0, 0),
            (0, 1),
            (1, 0),
            (0, -1),
            (-1, 0),
            (24, 36),
            (-24, 36),
            (24, -36),
            (-24, -36),
            (i64::MIN, 1),
            (i64::MIN, -1),
            (i64::MIN, 2),
            (i64::MIN, -2),
            (i64::MIN, i64::MAX),
            (i64::MAX, i64::MIN),
            (i64::MAX, 0),
            (0, i64::MIN + 1),
            (i64::MIN, 4_294_967_296),
            (-4_294_967_297, 4_294_967_295),
            (1_234_567_890, 987_654_321),
            (7540113804746346429, 4660046610375530309), // consecutive Fibonacci
            (4660046610375530309, 7540113804746346429),
            (7540113804746346429, -4660046610375530309),
            (3_000_000_000, 9_000_000_000),
            (1234567, 7654321),
            (17, 17),
            (-17, 17),
            (i64::MAX, i64::MAX),
            (i64::MIN + 1, i64::MIN + 1),
        ];
        let mut source = String::from(GCD_CHECK);
        source.push_str("pure funcra main() -> integer {\n");
        // One compiled image with dynamic operands avoids multiplying the
        // size of the Euclidean kernel for each input vector.
        for (i, (a, b)) in vectors.into_iter().enumerate() {
            let expected = gcd_oracle(&[a, b]);
            source.push_str(&format!(
                "if check({a}, {b}, {expected}) == 0 {{ return {}; }}\n",
                i + 1
            ));
        }
        source.push_str("return 37; }");
        workspace.compare("dynamic-gcd", &source, 37);
    }

    #[test]
    fn dynamic_binary_lcm_matches_wide_oracle() {
        let workspace = Workspace::new();
        let vectors = [
            (2, 3),
            (0, 0),
            (0, i64::MIN),
            (i64::MIN, 0),
            (0, i64::MAX),
            (i64::MAX, 0),
            (24, 36),
            (-24, 36),
            (24, -36),
            (-24, -36),
            (i64::MAX, 1),
            (1, i64::MAX),
            (i64::MAX, i64::MAX),
            (i64::MIN + 1, -1),
            (4_294_967_296, 2_147_483_648),
            (3_000_000_000, 6_000_000_000),
            (1000, 990),
            (9, 6),
            (-77, 21),
            (13, 17),
            (-13, -17),
            (1073741824, 2147483648),
        ];
        let mut source = String::from(LCM_CHECK);
        source.push_str("pure funcra main() -> integer {\n");
        for (i, (a, b)) in vectors.into_iter().enumerate() {
            let expected = lcm_oracle_binary(a, b);
            assert!(expected <= i128::from(i64::MAX));
            source.push_str(&format!(
                "if check({a}, {b}, {expected}) == 0 {{ return {}; }}\n",
                i + 1
            ));
        }
        source.push_str("return 37; }");
        workspace.compare("dynamic-lcm", &source, 37);
    }

    #[test]
    fn variadic_gcd_can_shrink_unrepresentable_intermediate_magnitude() {
        let workspace = Workspace::new();
        let source = r#"
            pure funcra check(a: integer, b: integer, c: integer) -> integer {
                return integer_gcd(a, b, c);
            }
            pure funcra main() -> integer {
                if check(-9223372036854775808, 0, 3) != 1 { return 1; }
                if check(0, -9223372036854775808, -4) != 4 { return 2; }
                if check(-9223372036854775808, -9223372036854775808, 2) != 2 { return 3; }
                if check(0, 0, -15) != 15 { return 4; }
                if check(0, 0, 0) != 0 { return 5; }
                if check(48, -18, 24) != 6 { return 6; }
                return 37;
            }
        "#;
        workspace.compare("gcd-variadic", source, 37);
    }

    #[test]
    fn variadic_lcm_zero_shortcut_after_operand_evaluation() {
        let workspace = Workspace::new();
        let source = r#"
            pure funcra check(a: integer, b: integer, c: integer) -> integer {
                return integer_lcm(a, b, c);
            }
            pure funcra main() -> integer {
                if check(9223372036854775807, 2, 0) != 0 { return 1; }
                if check(-9223372036854775808, 1, 0) != 0 { return 2; }
                if check(0, 9223372036854775807, 2) != 0 { return 3; }
                if check(2, 0, -9223372036854775808) != 0 { return 4; }
                if check(8, -6, 3) != 24 { return 5; }
                if check(0, 0, 0) != 0 { return 6; }
                return 37;
            }
        "#;
        workspace.compare("lcm-variadic", source, 37);
        // An argument fault comes before the variadic zero shortcut.
        let source = "pure funcra main() -> integer { return integer_lcm(0, 1 / 0, 3); }";
        let mut output = Vec::new();
        assert!(matches!(
            scarp::run(&format!("{source}\nprint(main());"), &mut output),
            Err(RunError::Diagnostic(ref error)) if error.kind == DiagnosticKind::DivisionByZero
        ));
        assert_eq!(
            workspace.exit("argument-fault", source, 8192),
            128 + scarp::native_object::CHECKED_KERNEL_DIVISION_BY_ZERO as i32
        );
    }

    #[test]
    fn checked_unrepresentable_reductions_and_skipped_branches() {
        let workspace = Workspace::new();
        for (i, body) in [
            "integer_gcd(-9223372036854775808, 0)",
            "integer_gcd(0, -9223372036854775808)",
            "integer_gcd(-9223372036854775808, -9223372036854775808)",
            "integer_lcm(-9223372036854775808, 1)",
            "integer_lcm(1, -9223372036854775808)",
            "integer_lcm(9223372036854775807, 2)",
            "integer_lcm(4294967296, 4294967295)",
            "integer_lcm(9223372036854775807, 1, 2)",
        ]
        .into_iter()
        .enumerate()
        {
            workspace.overflow(
                &format!("overflow-{i}"),
                &format!("pure funcra main() -> integer {{ return {body}; }}"),
            );
        }
        workspace.compare(
            "skip-overflow",
            "pure funcra main() -> integer { return if false { integer_lcm(9223372036854775807, 2) } else { 37 }; }",
            37,
        );
    }

    #[test]
    fn euclidean_remainders_are_metered_exactly() {
        let workspace = Workspace::new();
        let minimum = |label: &str, body: &str, expected: i32| {
            let source = format!("pure funcra main() -> integer {{ return {body}; }}");
            (0..32)
                .find(|work| {
                    let status = workspace.exit(&format!("{label}-{work}"), &source, *work);
                    if status == expected {
                        true
                    } else {
                        assert_eq!(status, 128 + CHECKED_KERNEL_WORK_LIMIT as i32);
                        false
                    }
                })
                .expect("small constant reduction work bound")
        };
        // Euclid on (0,0) costs no remainder; (48,18) costs three.
        let zero = minimum("gcd-zero", "integer_gcd(0, 0)", 0);
        assert_eq!(minimum("gcd-48-18", "integer_gcd(48, 18)", 6), zero + 3);
        assert_eq!(minimum("gcd-unit", "integer_gcd(3, 1)", 1), zero + 1);
        assert_eq!(minimum("gcd-0-1", "integer_gcd(0, 1)", 1), zero + 1);
        // LCM binary zero keeps historical remainder accounting.
        let lcm_zero = minimum("lcm-zero", "integer_lcm(0, 0)", 0);
        assert_eq!(minimum("lcm-0-3", "integer_lcm(0, 3)", 0), lcm_zero + 1);
        // Variadic invocation charges one extra argument expression, plus
        // one extra operand work unit; no remainder with zero anywhere.
        assert_eq!(
            minimum("lcm-variadic-zero", "integer_lcm(9, 5, 0)", 0),
            lcm_zero + 2
        );
    }
}
