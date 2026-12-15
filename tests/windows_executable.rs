use scarp::{
    diagnostics::DiagnosticKind,
    native_object::{emit_pe32plus_windows_executable, write_pe32plus_windows_executable_new},
};

const SOURCE: &str = r#"
    funcra compare(a: integer, b: integer) -> integer {
        bind first = address_of(a);
        if first == address_of(b) { return 1; }
        return 0;
    }
    funcra main() -> integer {
        var x = 10;
        bind first = address_of(x);
        x = 20;
        if first != address_of(x) { return 2; }
        bind y = 20;
        if first == address_of(y) { return 3; }
        if first == to_usize(0) { return 4; }
        return compare(x, y);
    }
"#;

fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

#[test]
fn deterministic_pe_has_console_subsystem_and_bounded_imports() {
    let exe = emit_pe32plus_windows_executable(SOURCE, 1000, 4096).unwrap();
    assert_eq!(
        exe,
        emit_pe32plus_windows_executable(SOURCE, 1000, 4096).unwrap()
    );
    assert_eq!(exe.max_active_frames, 2);
    assert!(exe.peak_stack_bytes <= 4096);
    let b = &exe.image;
    assert_eq!(&b[..2], b"MZ");
    let pe = u32_at(b, 0x3c) as usize;
    assert_eq!(&b[pe..pe + 4], b"PE\0\0");
    assert_eq!(u16_at(b, pe + 4), 0x8664);
    assert_eq!(u16_at(b, pe + 6), 3);
    let opt = pe + 24;
    assert_eq!(u16_at(b, opt), 0x20b);
    assert_eq!(u16_at(b, opt + 68), 3);
    assert_eq!(u16_at(b, opt + 70), 0x0160);
    let table = opt + 240;
    let text_rva = u32_at(b, table + 12);
    let text_raw = u32_at(b, table + 20) as usize;
    assert_eq!(u32_at(b, opt + 16), text_rva);
    assert_eq!(u32_at(b, table + 36), 0x6000_0020);
    assert_eq!(u32_at(b, table + 40 + 36), 0xc000_0040);
    assert_eq!(u32_at(b, table + 80 + 36), 0x4200_0040);
    let import_rva = u32_at(b, table + 40 + 12);
    let import_raw = u32_at(b, table + 40 + 20) as usize;
    assert_eq!(u32_at(b, opt + 120), import_rva);
    assert_eq!(u32_at(b, opt + 124), 40);
    let iat = u32_at(b, opt + 208);
    assert_eq!(iat, import_rva + 56);
    assert_eq!(u32_at(b, import_raw + 16), iat);
    assert_eq!(u32_at(b, import_raw), import_rva + 40);
    assert_eq!(u32_at(b, import_raw + 12), import_rva + 86);
    assert_eq!(&b[import_raw + 20..import_raw + 40], &[0; 20]);
    assert_eq!(u32_at(b, import_raw + 40), import_rva + 72);
    assert_eq!(u32_at(b, import_raw + 56), import_rva + 72);
    assert_eq!(&b[import_raw + 48..import_raw + 56], &[0; 8]);
    assert_eq!(&b[import_raw + 64..import_raw + 72], &[0; 8]);
    assert_eq!(&b[import_raw + 74..import_raw + 86], b"ExitProcess\0");
    assert_eq!(&b[import_raw + 86..import_raw + 99], b"KERNEL32.dll\0");
    let reloc_rva = u32_at(b, table + 80 + 12);
    let reloc_raw = u32_at(b, table + 80 + 20) as usize;
    assert_eq!(u32_at(b, opt + 152), reloc_rva);
    assert_eq!(u32_at(b, opt + 156), 12);
    assert_eq!(u32_at(b, reloc_raw), text_rva);
    assert_eq!(u32_at(b, reloc_raw + 4), 12);
    assert_eq!(&b[reloc_raw + 8..reloc_raw + 12], &[0; 4]);
    let displacement = u32_at(b, text_raw + 40) as i32;
    assert_eq!(
        i64::from(text_rva) + 44 + i64::from(displacement),
        i64::from(iat)
    );
}

#[test]
fn rejects_unsupported_entry_and_insufficient_stack_before_emission() {
    for source in [
        "pure funcra main(x: integer) -> integer { return x; }",
        "pure funcra main() -> integer { return main(); }",
        "funcra main() -> integer { print(1); return 0; }",
    ] {
        assert_eq!(
            emit_pe32plus_windows_executable(source, 1000, 4096)
                .unwrap_err()
                .kind,
            DiagnosticKind::NativeUnsupported
        );
    }
    assert!(emit_pe32plus_windows_executable(SOURCE, 1000, 1).is_err());
}

#[test]
fn cli_emits_pe_and_preserves_existing_destination() {
    let directory = std::env::temp_dir().join(format!("scarp-windows-pe-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(directory.clone());
    let source = directory.join("main.srp");
    let target = directory.join("main.exe");
    std::fs::write(&source, SOURCE).unwrap();
    let build = || {
        std::process::Command::new(env!("CARGO_BIN_EXE_scarp"))
            .args(["native-exe", "windows-x86_64", "1000", "4096"])
            .arg(&source)
            .arg("-o")
            .arg(&target)
            .output()
            .unwrap()
    };
    let first = build();
    assert!(first.status.success(), "{:?}", first.stderr);
    let bytes = std::fs::read(&target).unwrap();
    assert_eq!(
        bytes,
        emit_pe32plus_windows_executable(SOURCE, 1000, 4096)
            .unwrap()
            .image
    );
    assert!(!build().status.success());
    assert_eq!(std::fs::read(&target).unwrap(), bytes);
    assert!(write_pe32plus_windows_executable_new(directory.join("invalid.exe"), b"MZ").is_err());
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    assert_eq!(
        std::process::Command::new(&target).status().unwrap().code(),
        Some(0)
    );
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[test]
fn windows_process_exit_status_matches_checked_native_contract() {
    let directory = std::env::temp_dir().join(format!("scarp-windows-exit-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(directory.clone());
    for (index, (source, expected)) in [
        ("pure funcra main() -> integer { return 42; }", 42),
        ("pure funcra main() -> integer { return -1; }", 126),
        ("pure funcra main() -> integer { return 126; }", 126),
        (
            "pure funcra main() -> integer { var x = 0; return 1 / x; }",
            130,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let artifact = emit_pe32plus_windows_executable(source, 1000, 4096).unwrap();
        let path = directory.join(format!("case-{index}.exe"));
        write_pe32plus_windows_executable_new(&path, &artifact.image).unwrap();
        let output = std::process::Command::new(path).output().unwrap();
        assert_eq!(output.status.code(), Some(expected), "{source}");
        assert!(output.stdout.is_empty() && output.stderr.is_empty());
    }
}

#[test]
fn exact_stack_budget_is_enforced_for_windows_image() {
    let exe = emit_pe32plus_windows_executable(SOURCE, 1000, 4096).unwrap();
    let required = exe.peak_stack_bytes;
    assert_eq!(
        exe,
        emit_pe32plus_windows_executable(SOURCE, 1000, required).unwrap()
    );
    assert!(emit_pe32plus_windows_executable(SOURCE, 1000, required - 1).is_err());
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[test]
fn windows_native_call_chain_and_work_meter_match_scalar_contract() {
    let source = r#"
        pure funcra sum(a: integer, b: integer, c: integer, d: integer,
                        e: integer, f: integer, g: integer, h: integer) -> integer {
            return a + b + c + d + e + f + g + h;
        }
        funcra main() -> integer {
            var total = 0;
            repeat 2 as i {
                total += sum(i, 1, 2, 3, 4, 5, 6, 7);
            }
            return total;
        }
    "#;
    let directory = std::env::temp_dir().join(format!("scarp-windows-abi-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(directory.clone());
    for (work, expected) in [(1000, 57), (0, 132)] {
        let artifact = emit_pe32plus_windows_executable(source, work, 4096).unwrap();
        let path = directory.join(format!("work-{work}.exe"));
        write_pe32plus_windows_executable_new(&path, &artifact.image).unwrap();
        assert_eq!(
            std::process::Command::new(path).status().unwrap().code(),
            Some(expected)
        );
    }
}

#[test]
fn native_windows_cpuid_returns_cpu_leaf_and_preserves_rbx() {
    let source = r#"
        funcra probe() -> integer {
            bind maximum = x86_cpuid(0, 0, 0);
            bind vendor_b = x86_cpuid(0, 0, 1);
            bind vendor_c = x86_cpuid(0, 0, 2);
            bind vendor_d = x86_cpuid(0, 0, 3);
            if maximum < 1 or (vendor_b | vendor_c | vendor_d) == 0 {
                return 4;
            }
            return 0;
        }
        funcra main() -> integer { return probe(); }
    "#;
    let compiled = emit_pe32plus_windows_executable(source, 1000, 4096).unwrap();
    assert_eq!(
        compiled,
        emit_pe32plus_windows_executable(source, 1000, 4096).unwrap(),
    );
    let bytes = &compiled.image;
    let pe = u32_at(bytes, 0x3c) as usize;
    let text = pe + 24 + 240;
    let offset = u32_at(bytes, text + 20) as usize;
    let size = u32_at(bytes, text + 16) as usize;
    let code = &bytes[offset..offset + size];
    assert!(code.windows(2).any(|bytes| bytes == [0x0f, 0xa2]));
    assert!(code.windows(3).any(|bytes| bytes == [0x49, 0x89, 0xd9]));
    assert!(code.windows(3).any(|bytes| bytes == [0x4c, 0x89, 0xcb]));

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        let directory =
            std::env::temp_dir().join(format!("scarp-windows-cpuid-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(directory.clone());
        let executable = directory.join("cpuid.exe");
        write_pe32plus_windows_executable_new(&executable, &compiled.image).unwrap();
        assert_eq!(
            std::process::Command::new(executable)
                .status()
                .unwrap()
                .code(),
            Some(0),
        );
    }
}
