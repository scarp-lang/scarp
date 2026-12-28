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
use scarp::{
    diagnostics::DiagnosticKind, native_object::CHECKED_KERNEL_INTEGER_OVERFLOW, RunError,
};

const SOURCE: &str = "
pure funcra unary(value: integer, take_negate: integer) -> integer {
    return if take_negate == 0 { ~value } else { -value };
}
pure funcra check(value: integer, take_negate: integer, expected: integer) -> integer {
    bind result = unary(value, take_negate);
    return if result == expected { 37 } else { 99 };
}
";

fn execute(exe: &std::path::Path) -> Option<i32> {
    for attempt in 0..=6 {
        match std::process::Command::new(exe).status() {
            Ok(status) => return status.code(),
            Err(error)
                if cfg!(target_os = "linux") && error.raw_os_error() == Some(26) && attempt < 6 =>
            {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(error) => panic!("execute {exe:?}: {error}"),
        }
    }
    unreachable!("the last attempt returns or reports its error")
}

#[test]
fn native_i64_unary_preserves_full_width_and_checked_overflow() {
    let root = std::env::temp_dir().join(format!("scarp-native-i64-unary-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(root.clone());

    let mut slot = 0;
    for input in [i64::MIN, i64::MIN + 1, -4_294_967_297, -1, 0, 1, i64::MAX] {
        for (branch, result) in [(0, Some(!input)), (1, input.checked_neg())] {
            let expected = result.unwrap_or(0);
            let source = format!(
                "{SOURCE}\npure funcra main() -> integer {{ return check({input}, {branch}, {expected}); }}"
            );
            let mut output = Vec::new();
            let interpreted = scarp::run(&format!("{source}\nprint(main());"), &mut output);
            let exit_code = match result {
                Some(_) => {
                    interpreted.unwrap();
                    assert_eq!(output, b"37\n");
                    37
                }
                None => {
                    assert!(matches!(
                        interpreted,
                        Err(RunError::Diagnostic(ref error))
                            if error.kind == DiagnosticKind::ArithmeticOverflow
                    ));
                    assert!(output.is_empty());
                    // Standalone executables reserve low process exit codes for main.
                    128 + CHECKED_KERNEL_INTEGER_OVERFLOW as i32
                }
            };
            let image = emit(&source, 2048, 4096).unwrap();
            let exe = root.join(format!("integer-unary-{slot}.exe"));
            write(&exe, &image.image).unwrap();
            assert_eq!(
                execute(&exe),
                Some(exit_code),
                "input={input}, branch={branch}"
            );
            slot += 1;
        }
    }
}
