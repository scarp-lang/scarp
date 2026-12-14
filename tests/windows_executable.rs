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
    assert_eq!(u16_at(b, opt + 70), 0x0140);
    let table = opt + 240;
    let text_rva = u32_at(b, table + 12);
    let text_raw = u32_at(b, table + 20) as usize;
    assert_eq!(u32_at(b, opt + 16), text_rva);
    let import_rva = u32_at(b, table + 40 + 12);
    let import_raw = u32_at(b, table + 40 + 20) as usize;
    assert_eq!(u32_at(b, opt + 120), import_rva);
    assert_eq!(u32_at(b, opt + 124), 40);
    let iat = u32_at(b, opt + 208);
    assert_eq!(iat, import_rva + 56);
    assert_eq!(u32_at(b, import_raw + 16), iat);
    assert_eq!(&b[import_raw + 74..import_raw + 86], b"ExitProcess\0");
    assert_eq!(&b[import_raw + 86..import_raw + 99], b"KERNEL32.dll\0");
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
