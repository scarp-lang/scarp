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
    diagnostics::DiagnosticKind,
    native_object::{
        CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_INTEGER_OVERFLOW,
        CHECKED_KERNEL_INVALID_SHIFT,
    },
    RunError,
};

const SOURCE: &str = "
pure funcra divide(n: integer, d: integer) -> integer { return n / d; }
pure funcra shift(count: integer) -> integer { return 1 << count; }
pure funcra combine(a: integer, b: integer, c: integer, d: integer, e: integer,
                    f: integer, g: integer, h: integer) -> integer {
    return a + b + c + d + e + f + 2 * g + 3 * h;
}
pure funcra entry(gate: integer, denominator: integer, count: integer) -> integer {
    if gate == 0 { return 17; }
    if gate == 1 {
        return combine(1, 2, 3, 4, 5, 6, divide(60, denominator), shift(count));
    }
    if gate == 2 {
        return combine(1, 2, 3, 4, 5, 6, shift(count), divide(60, denominator));
    }
    return combine(1, 2, 3, 4, 5, 6, divide(-9223372036854775808, denominator), shift(count));
}
";

#[test]
fn native_host_stack_argument_evaluation_preserves_order_and_short_circuiting() {
    use DiagnosticKind::{ArithmeticOverflow, DivisionByZero, InvalidShift};
    let root = std::env::temp_dir().join(format!("scarp-host-fault-order-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(root.clone());
    let cases = [
        (0, 0, -1, Ok(17)),
        (0, -1, 64, Ok(17)),
        (1, 6, 2, Ok(53)),
        (2, 6, 2, Ok(59)),
        (
            1,
            0,
            -1,
            Err((DivisionByZero, CHECKED_KERNEL_DIVISION_BY_ZERO)),
        ),
        (2, 0, -1, Err((InvalidShift, CHECKED_KERNEL_INVALID_SHIFT))),
        (1, 6, 64, Err((InvalidShift, CHECKED_KERNEL_INVALID_SHIFT))),
        (
            2,
            0,
            2,
            Err((DivisionByZero, CHECKED_KERNEL_DIVISION_BY_ZERO)),
        ),
        (
            3,
            -1,
            64,
            Err((ArithmeticOverflow, CHECKED_KERNEL_INTEGER_OVERFLOW)),
        ),
    ];
    for (index, (gate, denominator, count, expected)) in cases.into_iter().enumerate() {
        let source = format!(
            "{SOURCE}\npure funcra main() -> integer {{ return entry({gate}, {denominator}, {count}); }}"
        );
        let mut output = Vec::new();
        let interpreted = scarp::run(&format!("{source}\nprint(main());"), &mut output);
        let expected_exit = match expected {
            Ok(value) => {
                interpreted.unwrap();
                assert_eq!(output, format!("{value}\n").as_bytes());
                value
            }
            Err((kind, status)) => {
                assert!(
                    matches!(interpreted, Err(RunError::Diagnostic(error)) if error.kind == kind),
                    "gate={gate} denominator={denominator} count={count}"
                );
                128 + status as i32
            }
        };

        let native = emit(&source, 4096, 4096).unwrap();
        let exe = root.join(format!("case-{index}.exe"));
        write(&exe, &native.image).unwrap();
        assert_eq!(
            std::process::Command::new(exe).status().unwrap().code(),
            Some(expected_exit),
            "gate={gate} denominator={denominator} count={count}"
        );
    }
}
