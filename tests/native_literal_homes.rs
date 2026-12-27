#![cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]

#[cfg(target_os = "linux")]
use scarp::native_object::{
    emit_elf64_linux_executable as emit, write_elf64_linux_executable_new as write,
};
#[cfg(target_os = "windows")]
use scarp::native_object::{
    emit_pe32plus_windows_executable as emit, write_pe32plus_windows_executable_new as write,
};

#[test]
fn native_wide_literal_homes_agree_with_interpreter() {
    let root = std::env::temp_dir().join(format!("scarp-native-literals-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(root.clone());

    for (index, literal) in [
        i64::MIN,
        i64::from(i32::MIN) - 1,
        i64::from(i32::MIN),
        -1,
        0,
        1,
        i64::from(i32::MAX),
        i64::from(i32::MAX) + 1,
        i64::from(u32::MAX),
        i64::from(u32::MAX) + 1,
        i64::MAX,
    ]
    .into_iter()
    .enumerate()
    {
        let source = format!(
            "pure funcra sensitive(value: integer, choose: integer) -> integer {{
                bind typed = if choose != 0 {{ {literal} }} else {{ 17 }};
                bind seen = typed == value;
                return if seen and typed != (value ^ 4294967296) {{ 37 }} else {{ 91 }};
            }}
            pure funcra main() -> integer {{
                return sensitive({literal}, 1) + sensitive(17, 0);
            }}"
        );
        let mut output = Vec::new();
        scarp::run(&format!("{source}\nprint(main());"), &mut output).unwrap();
        assert_eq!(output, b"74\n", "literal={literal}");
        let native = emit(&source, 2048, 4096).unwrap();
        let exe = root.join(format!("literal-{index}.exe"));
        write(&exe, &native.image).unwrap();
        assert_eq!(
            std::process::Command::new(exe).status().unwrap().code(),
            Some(74),
            "literal={literal}"
        );
    }
}
