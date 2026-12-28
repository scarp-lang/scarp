#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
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
        CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_INTEGER_OVERFLOW, CHECKED_KERNEL_WORK_LIMIT,
    },
    RunError,
};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct NativeCase(PathBuf);

impl NativeCase {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "scarp-native-optimizer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn exit(&self, name: &str, source: &str, budget: u32) -> i32 {
        let image = emit(source, budget, 4096).unwrap_or_else(|error| panic!("{name}: {error:?}"));
        let exe = self.0.join(format!("{name}.exe"));
        write(&exe, &image.image).unwrap();
        let mut retries = 0;
        let status = loop {
            match Command::new(&exe).status() {
                // A Linux runner can briefly hold a newly written executable
                // busy. Retry only ETXTBSY, never a compiler or program failure.
                Err(error)
                    if cfg!(target_os = "linux")
                        && error.raw_os_error() == Some(26)
                        && retries < 5 =>
                {
                    retries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                result => break result,
            }
        };
        status
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .code()
            .expect("native executable must exit normally")
    }
}

impl Drop for NativeCase {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn interpreted(source: &str) -> Result<Vec<u8>, RunError> {
    let mut output = Vec::new();
    scarp::run(&format!("{source}\nprint(main());"), &mut output)?;
    Ok(output)
}

#[test]
fn native_identities_preserve_values_and_faults_of_evaluated_operands() {
    use DiagnosticKind::{ArithmeticOverflow, DivisionByZero};
    let fixture = NativeCase::new();
    for (name, expression, expected) in [
        ("single", "(x + 0) * 1", Ok(37)),
        ("both-sides", "0 + (1 * x) - 0", Ok(37)),
        ("zero-value", "0 * (x / 2)", Ok(0)),
        ("zero-left-fault", "0 * (x / z)", Err(DivisionByZero)),
        ("zero-right-fault", "(x / z) * 0", Err(DivisionByZero)),
        ("add-overflow", "(m + 1) + 0", Err(ArithmeticOverflow)),
        ("zero-overflow", "0 * (m + 1)", Err(ArithmeticOverflow)),
    ] {
        let source = format!(
            "pure funcra calc(x: integer, z: integer, m: integer) -> integer {{
                 return {expression};
             }}
             pure funcra main() -> integer {{ return calc(37, 0, 9223372036854775807); }}"
        );
        let result = interpreted(&source);
        let expected_exit = match expected {
            Ok(value) => {
                assert_eq!(result.unwrap(), format!("{value}\n").as_bytes(), "{name}");
                value
            }
            Err(kind) => {
                assert!(
                    matches!(result, Err(RunError::Diagnostic(error)) if error.kind == kind),
                    "{name}"
                );
                128 + match kind {
                    DivisionByZero => CHECKED_KERNEL_DIVISION_BY_ZERO as i32,
                    ArithmeticOverflow => CHECKED_KERNEL_INTEGER_OVERFLOW as i32,
                    _ => unreachable!(),
                }
            }
        };
        assert_eq!(fixture.exit(name, &source, 4096), expected_exit, "{name}");
    }
}

#[test]
fn untaken_branch_neither_faults_nor_spends_work_but_taken_branch_does() {
    let fixture = NativeCase::new();
    for (name, gate, expected) in [("skip", 0, 17), ("repeat", 1, 81)] {
        let source = format!(
            "pure funcra calc(gate: integer, z: integer) -> integer {{
                 if gate == 2 {{ return 0 * (17 / z); }}
                 var value: integer = 17;
                 if gate == 1 {{
                     repeat 64 as step {{ value = value + 1; }}
                 }}
                 return value + 0;
             }}
             pure funcra main() -> integer {{ return calc({gate}, 0); }}"
        );
        assert_eq!(
            interpreted(&source).unwrap(),
            format!("{expected}\n").as_bytes()
        );
        assert_eq!(fixture.exit(name, &source, 4096), expected, "{name}");
        let tight = if gate == 0 {
            expected
        } else {
            128 + CHECKED_KERNEL_WORK_LIMIT as i32
        };
        assert_eq!(
            fixture.exit(&format!("{name}-tight"), &source, 32),
            tight,
            "{name}"
        );
    }
}
