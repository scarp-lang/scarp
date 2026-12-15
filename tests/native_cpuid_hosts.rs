//! Native x86 CPUID qualification on Linux and Windows executable images.
//! This dedicated test target avoids touching unrelated platform test suites.

use scarp::native_object::{
    emit_elf64_linux_executable, emit_pe32plus_windows_executable,
};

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
