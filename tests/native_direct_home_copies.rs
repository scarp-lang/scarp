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

const SOURCE: &str = "
pure funcra weighted(a: integer, b: integer, c: integer, d: integer,
                     e: integer, f: integer) -> integer {
    return a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f;
}
pure funcra through(flag: integer, high: integer, low: integer) -> integer {
    bind initialized = if flag != 0 { high } else { low };
    bind forwarded = (((initialized + 0) * 1) & -1) >>> 0;
    bind weighted_value = weighted(1, 2, 3, 4, 5, 6);
    return if not (forwarded != high) {
        weighted_value
    } else {
        if not (forwarded != low) { weighted_value - 29 } else { 0 }
    };
}
";

#[test]
fn native_copies_preserve_signed_wide_values_across_branches_and_calls() {
    let root =
        std::env::temp_dir().join(format!("scarp-native-home-copies-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(root.clone());

    for (slot, high, low, flag, expected) in [
        (0, i64::MAX, -1, 1, 91),
        (1, i64::MAX, -1, 0, 62),
        (2, i64::MIN, 0, 1, 91),
        (3, i64::MIN, 0, 0, 62),
        (4, 4_294_967_296, 0, 1, 91),
        (5, 4_294_967_296, 0, 0, 62),
    ] {
        let source = format!(
            "{SOURCE}\npure funcra main() -> integer {{ return through({flag}, {high}, {low}); }}"
        );
        let mut output = Vec::new();
        scarp::run(&format!("{source}\nprint(main());"), &mut output).unwrap();
        assert_eq!(output, format!("{expected}\n").as_bytes());

        let image = emit(&source, 2048, 4096).unwrap();
        let exe = root.join(format!("copies-{slot}.exe"));
        write(&exe, &image.image).unwrap();
        assert_eq!(
            std::process::Command::new(exe).status().unwrap().code(),
            Some(expected),
            "flag={flag} high={high} low={low}"
        );
    }
}
