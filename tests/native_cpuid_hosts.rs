//! Native x86 CPUID qualification on Linux and Windows executable images.
//! This dedicated test target avoids touching unrelated platform test suites.

use scarp::native_object::{emit_elf64_linux_executable, emit_pe32plus_windows_executable};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
// A concurrent fork can temporarily inherit a sibling test's writable stage,
// even when the descriptor closes on exec. Serialize the publish/spawn scopes.
static ELF_SPAWN_LANE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct NativeProcessTest {
    path: std::path::PathBuf,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl NativeProcessTest {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("scarp-{name}-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self { path }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for NativeProcessTest {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[test]
fn native_linux_cpuid_returns_cpu_leaf_and_preserves_rbx() {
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
    let compiled = emit_elf64_linux_executable(source, 1000, 4096).unwrap();
    assert_eq!(
        compiled,
        emit_elf64_linux_executable(source, 1000, 4096).unwrap(),
    );
    assert!(compiled.image.windows(2).any(|bytes| bytes == [0x0f, 0xa2]));
    assert!(compiled
        .image
        .windows(3)
        .any(|bytes| bytes == [0x49, 0x89, 0xd9]));
    assert!(compiled
        .image
        .windows(3)
        .any(|bytes| bytes == [0x4c, 0x89, 0xcb]));

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use scarp::native_object::write_elf64_linux_executable_new;
        let _lane = ELF_SPAWN_LANE.lock().unwrap();
        let directory = NativeProcessTest::new("native-cpuid");
        let executable = directory.path.join("cpuid");
        write_elf64_linux_executable_new(&executable, &compiled.image).unwrap();
        assert_eq!(
            std::process::Command::new(executable)
                .status()
                .unwrap()
                .code(),
            Some(0),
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
        use scarp::native_object::write_pe32plus_windows_executable_new;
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

#[test]
fn desktop_cpuid_does_not_expand_firmware_or_privileged_access() {
    use scarp::native_object::emit_pe32plus_uefi_application;

    let source = "funcra main() -> integer { return x86_cpuid(0, 0, 0); }";
    assert!(emit_pe32plus_uefi_application(source, "main", 1000, 4096).is_err());
    assert!(scarp::run(&format!("{source}\nprint(main());"), &mut Vec::new()).is_err());
    for source in [
        "funcra main() -> integer { return x86_read_cr3(); }",
        "funcra main() -> integer { return kernel_load64(0); }",
    ] {
        assert!(emit_elf64_linux_executable(source, 1000, 4096).is_err());
        assert!(emit_pe32plus_windows_executable(source, 1000, 4096).is_err());
    }
}

#[test]
fn desktop_cpuid_rejects_bad_arguments_with_a_checked_status() {
    use scarp::native_object::CHECKED_KERNEL_CPU_QUERY;

    for (id, (leaf, subleaf, selector)) in [
        ("4294967296", "0", "0"),
        ("0", "-1", "0"),
        ("0", "0", "4"),
        ("0", "0", "-1"),
    ]
    .into_iter()
    .enumerate()
    {
        let source = format!(
            "funcra main() -> integer {{ return x86_cpuid({leaf}, {subleaf}, {selector}); }}"
        );
        let linux = emit_elf64_linux_executable(&source, 1000, 4096).unwrap();
        let windows = emit_pe32plus_windows_executable(&source, 1000, 4096).unwrap();
        let expected = Some(128 + CHECKED_KERNEL_CPU_QUERY as i32);
        assert!(!linux.image.is_empty());
        assert!(!windows.image.is_empty());
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            use scarp::native_object::write_elf64_linux_executable_new;
            let _lane = ELF_SPAWN_LANE.lock().unwrap();
            let dir = NativeProcessTest::new(&format!("cpuid-bad-{id}"));
            let path = dir.path.join("query");
            write_elf64_linux_executable_new(&path, &linux.image).unwrap();
            assert_eq!(
                std::process::Command::new(path).status().unwrap().code(),
                expected
            );
        }
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            use scarp::native_object::write_pe32plus_windows_executable_new;
            let path = std::env::temp_dir()
                .join(format!("scarp-cpuid-bad-{}-{id}.exe", std::process::id()));
            struct Cleanup(std::path::PathBuf);
            impl Drop for Cleanup {
                fn drop(&mut self) {
                    let _ = std::fs::remove_file(&self.0);
                }
            }
            write_pe32plus_windows_executable_new(&path, &windows.image).unwrap();
            let _cleanup = Cleanup(path.clone());
            assert_eq!(
                std::process::Command::new(path).status().unwrap().code(),
                expected
            );
        }
        #[cfg(not(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64"
        )))]
        let _ = (id, expected);
    }
}
