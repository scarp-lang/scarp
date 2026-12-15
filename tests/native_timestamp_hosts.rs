//! Standalone Linux ELF and Windows PE32+ timestamp-counter qualification.
//! Neither platform requires a linker, foreign library, or privileged code.

use scarp::native_object::{emit_elf64_linux_executable, emit_pe32plus_windows_executable};

const SOURCE: &str = r#"
    funcra read_counter() -> integer {
        return x86_read_tsc();
    }
    funcra main() -> integer {
        bind first = read_counter();
        bind second = read_counter();
        if first == 0 or second == 0 { return 7; }
        return 0;
    }
"#;

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn assert_native_counter_instructions(code: &[u8]) {
    assert!(
        code.windows(2).any(|bytes| bytes == [0x0f, 0x31]),
        "missing RDTSC opcode"
    );
    assert!(
        code.windows(2).any(|bytes| bytes == [0x0f, 0xa2]),
        "missing CPUID feature query"
    );
    assert!(
        code.windows(3).any(|bytes| bytes == [0x0f, 0xae, 0xe8]),
        "missing LFENCE"
    );
    assert!(
        code.windows(3).any(|bytes| bytes == [0x49, 0x89, 0xd9]),
        "missing RBX save"
    );
    assert!(
        code.windows(3).any(|bytes| bytes == [0x4c, 0x89, 0xcb]),
        "missing RBX restore"
    );
}

#[test]
fn linux_timestamp_counter_compiles_deterministically_and_executes() {
    let first = emit_elf64_linux_executable(SOURCE, 1000, 4096).unwrap();
    let second = emit_elf64_linux_executable(SOURCE, 1000, 4096).unwrap();
    assert_eq!(first, second);
    assert_native_counter_instructions(&first.image);

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use scarp::native_object::write_elf64_linux_executable_new;
        let path = std::env::temp_dir().join(format!("scarp-tsc-host-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        let executable = path.join("scarp-tsc");
        write_elf64_linux_executable_new(&executable, &first.image).unwrap();
        let output = std::process::Command::new(&executable).output().unwrap();
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        assert!(output.stdout.is_empty() && output.stderr.is_empty());
        std::fs::remove_dir_all(path).unwrap();
    }
}

#[test]
fn windows_timestamp_counter_compiles_deterministically_and_executes() {
    let first = emit_pe32plus_windows_executable(SOURCE, 1000, 4096).unwrap();
    let second = emit_pe32plus_windows_executable(SOURCE, 1000, 4096).unwrap();
    assert_eq!(first, second);
    let image = &first.image;
    let pe = u32_at(image, 0x3c) as usize;
    let text = pe + 24 + 240;
    let offset = u32_at(image, text + 20) as usize;
    let size = u32_at(image, text + 16) as usize;
    assert_native_counter_instructions(&image[offset..offset + size]);

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        use scarp::native_object::write_pe32plus_windows_executable_new;
        let path = std::env::temp_dir().join(format!("scarp-tsc-win-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        let executable = path.join("scarp-tsc.exe");
        write_pe32plus_windows_executable_new(&executable, image).unwrap();
        let output = std::process::Command::new(&executable).output().unwrap();
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        assert!(output.stdout.is_empty() && output.stderr.is_empty());
        std::fs::remove_dir_all(path).unwrap();
    }
}

#[test]
fn native_host_timestamp_does_not_expose_privileged_kernel_operations() {
    for source in [
        "funcra main() -> integer { return x86_read_cr3(); }",
        "funcra main() -> integer { return kernel_load64(0); }",
    ] {
        assert!(emit_elf64_linux_executable(source, 1000, 4096).is_err());
        assert!(emit_pe32plus_windows_executable(source, 1000, 4096).is_err());
    }
}
