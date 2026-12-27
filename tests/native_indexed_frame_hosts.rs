#![cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]

use scarp::native_object::CHECKED_KERNEL_ARRAY_INDEX;
#[cfg(target_os = "linux")]
use scarp::native_object::{
    emit_elf64_linux_executable as emit, write_elf64_linux_executable_new as write,
};
#[cfg(target_os = "windows")]
use scarp::native_object::{
    emit_pe32plus_windows_executable as emit, write_pe32plus_windows_executable_new as write,
};

#[test]
fn native_nested_strided_lanes_keep_bounds_and_frame_slots() {
    let root =
        std::env::temp_dir().join(format!("scarp-native-indexed-frame-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(root.clone());
    for index in [i64::MIN, -1, 0, 1, 2, 3, 4, 5, i64::MAX] {
        let source = format!(
            "pure funcra offset(a: integer, b: integer, c: integer, d: integer,
                                 e: integer, f: integer) -> integer {{
                return a + b + c + d + e + f;
            }}
            pure funcra pick(index: integer) -> integer {{
                bind preserved = offset(1, 2, 3, 4, 5, 6);
                bind lanes = [array: (4, 11), (7, 16), (10, 21), (13, 26), (16, 31)];
                bind pair = lanes[index];
                return preserved + pair[0] + pair[1];
            }}
            pure funcra main() -> integer {{ return pick({index}); }}"
        );
        let expected = if (0..5).contains(&index) {
            (36 + 8 * index) as i32
        } else {
            128 + CHECKED_KERNEL_ARRAY_INDEX as i32
        };
        let image = emit(&source, 2000, 4096).unwrap();
        let exe = root.join(format!("index-{index}.exe"));
        write(&exe, &image.image).unwrap();
        assert_eq!(
            std::process::Command::new(exe).status().unwrap().code(),
            Some(expected),
            "index={index}"
        );
    }
}
