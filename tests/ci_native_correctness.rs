// Exercise the actual x86-64 machine code through its documented C ABI.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn generated_bitwise_kernels_match_reference() {
    use std::{fs, process::Command};

    let root = std::env::temp_dir().join(format!("scarp-ci-native-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(root.clone());
    let mut state = 0x1234_5678_9abc_def0_u64;
    for case in 0..24 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let a = (state & 0x7fff_ffff) as i64;
        let b = ((state >> 32) & 0x7fff_ffff) as i64;
        let expected = (a | b) ^ (!a & b);
        let source = format!("bind a={a}; bind b={b}; bind result=(a | b) ^ (~a & b);");
        let object = scarp::native_object::emit_elf64_integer_kernel(&source).unwrap();
        assert_eq!(
            object,
            scarp::native_object::emit_elf64_integer_kernel(&source).unwrap()
        );
        fs::write(root.join("kernel.o"), object).unwrap();
        fs::write(
            root.join("probe.c"),
            format!(
                "#include <stdint.h>\nextern int64_t scarp_scalar_kernel(void);\n\
                 int main(void) {{ return scarp_scalar_kernel() != INT64_C({expected}); }}\n"
            ),
        )
        .unwrap();
        let result = Command::new("cc")
            .current_dir(&root)
            .args(["-Wall", "-Werror", "probe.c", "kernel.o", "-o", "probe"])
            .output()
            .expect("CI requires a C linker");
        assert!(
            result.status.success(),
            "case {case}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(
            Command::new(root.join("probe")).status().unwrap().success(),
            "case {case}, source {source}, expected {expected}"
        );
    }
}
