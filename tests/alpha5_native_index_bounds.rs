#![cfg(all(
    any(target_os = "windows", target_os = "linux"),
    target_arch = "x86_64"
))]

use scarp::{
    diagnostics::DiagnosticKind,
    native_object::{
        emit_elf64_linux_executable, emit_pe32plus_windows_executable, CHECKED_KERNEL_ARRAY_INDEX,
        CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_WORK_LIMIT,
    },
    RunError,
};

const WORK: u32 = 2000;
const STACK: u32 = 4096;

const PROGRAM: &str = r#"
pure funcra combine(mode: integer, i: integer, d: integer) -> integer {
    bind small = [array: 3, 7];
    bind medium = [array: 11, 13, 17, 19];
    bind large = [array: 23, 29, 31, 37, 41];
    if mode == 0 { return small[i] + large[i]; }
    if mode == 1 { return large[i] + small[i]; }
    if mode == 2 { return if d > 0 { small[i] } else { medium[i] }; }
    if mode == 3 {
        return (if d > 0 { small[i] } else { medium[i] }) + large[i];
    }
    if mode == 4 {
        return (if d > 0 { small[i] } else { 5 }) + medium[i];
    }
    if mode == 5 { return small[i] + (8 / d) + large[i]; }
    return large[i] + (8 / d) + small[i];
}
"#;

fn oracle(mode: i64, index: i64, d: i64) -> Result<i64, DiagnosticKind> {
    let select = |values: &[i64]| {
        usize::try_from(index)
            .ok()
            .and_then(|i| values.get(i).copied())
            .ok_or(DiagnosticKind::ArrayIndex)
    };
    let small = [3, 7];
    let medium = [11, 13, 17, 19];
    let large = [23, 29, 31, 37, 41];
    let divide = || 8i64.checked_div(d).ok_or(DiagnosticKind::DivisionByZero);
    match mode {
        0 => Ok(select(&small)? + select(&large)?),
        1 => Ok(select(&large)? + select(&small)?),
        2 => {
            if d > 0 {
                select(&small)
            } else {
                select(&medium)
            }
        }
        3 => {
            let value = if d > 0 {
                select(&small)?
            } else {
                select(&medium)?
            };
            Ok(value + select(&large)?)
        }
        4 => {
            let value = if d > 0 { select(&small)? } else { 5 };
            Ok(value + select(&medium)?)
        }
        5 => Ok(select(&small)? + divide()? + select(&large)?),
        _ => Ok(select(&large)? + divide()? + select(&small)?),
    }
}

fn source(mode: i64, i: i64, d: i64) -> String {
    format!("{PROGRAM}\npure funcra main() -> integer {{ return combine({mode}, {i}, {d}); }}")
}

fn assert_interpreter(source: &str, expected: &Result<i64, DiagnosticKind>) {
    let mut output = Vec::new();
    match (
        expected,
        scarp::run(&format!("{source}\nprint(main());"), &mut output),
    ) {
        (Ok(value), Ok(_)) => assert_eq!(output, format!("{value}\n").as_bytes()),
        (Err(kind), Err(RunError::Diagnostic(diag))) => assert_eq!(&diag.kind, kind),
        (expected, _) => panic!("interpreter disagreed with independent oracle {expected:?}"),
    }
}

fn code(expected: &Result<i64, DiagnosticKind>) -> i32 {
    match expected {
        Ok(value) => i32::try_from(*value).unwrap(),
        Err(DiagnosticKind::ArrayIndex) => 128 + CHECKED_KERNEL_ARRAY_INDEX as i32,
        Err(DiagnosticKind::DivisionByZero) => 128 + CHECKED_KERNEL_DIVISION_BY_ZERO as i32,
        Err(kind) => panic!("unexpected oracle fault {kind:?}"),
    }
}

#[cfg(all(
    any(target_os = "windows", target_os = "linux"),
    target_arch = "x86_64"
))]
mod host {
    use super::*;
    use std::{
        path::{Path, PathBuf},
        process::Command,
    };

    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct Directory(PathBuf);
    impl Directory {
        fn new(label: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("scarp-alpha5-{label}-{}", std::process::id()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(target_os = "windows")]
    fn execute(path: &Path) -> i32 {
        Command::new(path)
            .status()
            .expect("native launch failed")
            .code()
            .expect("native process terminated abnormally")
    }

    #[cfg(target_os = "linux")]
    fn execute(path: &Path) -> i32 {
        // A brief inherited writer descriptor may cause ETXTBSY.
        for delay in [2, 4, 8, 16, 32] {
            match Command::new(path).status() {
                Ok(status) => return status.code().expect("native process terminated by signal"),
                Err(error) if error.raw_os_error() == Some(26) => {
                    std::thread::sleep(std::time::Duration::from_millis(delay));
                }
                Err(error) => panic!("native launch failed: {error}"),
            }
        }
        panic!("native launch remained busy")
    }

    fn run(path: &Path, source: &str, work: u32) -> i32 {
        #[cfg(target_os = "windows")]
        {
            let image = emit_pe32plus_windows_executable(source, work, STACK)
                .unwrap()
                .image;
            scarp::native_object::write_pe32plus_windows_executable_new(path, &image).unwrap();
        }
        #[cfg(target_os = "linux")]
        {
            let image = emit_elf64_linux_executable(source, work, STACK)
                .unwrap()
                .image;
            scarp::native_object::write_elf64_linux_executable_new(path, &image).unwrap();
        }
        let result = execute(path);
        std::fs::remove_file(path).unwrap();
        result
    }

    #[test]
    fn checked_aggregate_diamonds_and_fault_order_match_independent_oracle() {
        let _lock = SERIAL
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = Directory::new("index-matrix");
        let executable = dir.0.join("probe.exe");
        for mode in 0..=6 {
            for index in [i64::MIN, -1, 0, 1, 2, 3, 4, 5, i64::MAX] {
                for denominator in [0, 2] {
                    let source = source(mode, index, denominator);
                    let expected = oracle(mode, index, denominator);
                    assert_interpreter(&source, &expected);
                    assert_eq!(
                        run(&executable, &source, WORK),
                        code(&expected),
                        "mode={mode}, index={index}, divisor={denominator}"
                    );
                }
            }
        }
    }

    #[test]
    fn cli_emits_both_formats_and_executes_native_target() {
        let _lock = SERIAL
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = Directory::new("index-cli");
        let source = source(3, 1, 2);
        let source_path = dir.0.join("main.srp");
        std::fs::write(&source_path, &source).unwrap();
        for (target, bytes) in [
            (
                "linux-x86_64",
                emit_elf64_linux_executable(&source, WORK, STACK)
                    .unwrap()
                    .image,
            ),
            (
                "windows-x86_64",
                emit_pe32plus_windows_executable(&source, WORK, STACK)
                    .unwrap()
                    .image,
            ),
        ] {
            let output_path = dir.0.join(format!("{target}.exe"));
            let output = Command::new(env!("CARGO_BIN_EXE_scarp"))
                .args(["native-exe", target, "2000", "4096"])
                .arg(&source_path)
                .arg("-o")
                .arg(&output_path)
                .output()
                .unwrap();
            assert!(output.status.success(), "{:?}", output.stderr);
            assert_eq!(std::fs::read(&output_path).unwrap(), bytes);
            if cfg!(target_os = "windows") && target == "windows-x86_64"
                || cfg!(target_os = "linux") && target == "linux-x86_64"
            {
                assert_eq!(execute(&output_path), 36);
            }
        }
    }

    #[test]
    fn checked_work_boundary_stays_monotone_and_precedes_later_array_failure() {
        let _lock = SERIAL
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let dir = Directory::new("index-work");
        let executable = dir.0.join("work.exe");
        for (mode, index, denominator) in [(0, 0, 2), (3, 1, 2), (1, 3, 2), (5, 0, 0)] {
            let source = source(mode, index, denominator);
            let eventual = code(&oracle(mode, index, denominator));
            let work_fault = 128 + CHECKED_KERNEL_WORK_LIMIT as i32;
            // The work meter includes statement dispatch, evaluation of
            // all aggregate lanes, calls and branch conditions. Discover
            // the exact boundary by binary search instead of imposing a
            // guessed small upper budget on every path.
            assert_eq!(run(&executable, &source, 1), work_fault);
            assert_eq!(run(&executable, &source, WORK), eventual);
            let (mut below, mut above) = (1, WORK);
            while above - below > 1 {
                let middle = below + (above - below) / 2;
                let status = run(&executable, &source, middle);
                if status == work_fault {
                    below = middle;
                } else {
                    assert_eq!(status, eventual, "mode={mode}, budget={middle}");
                    above = middle;
                }
            }
            for work in below.saturating_sub(3).max(1)..=above + 3 {
                let expected = if work < above { work_fault } else { eventual };
                assert_eq!(
                    run(&executable, &source, work),
                    expected,
                    "mode={mode}, threshold={above}, budget={work}"
                );
            }
        }
    }
}

#[test]
fn repeated_same_local_index_keeps_one_dynamic_bounds_check_in_both_images() {
    let source = r#"
        pure funcra entry(index: integer) -> integer {
            bind a = [array: 5, 7, 11, 13];
            bind b = [array: 19, 23, 29, 31];
            return a[index] + b[index];
        }
        pure funcra main() -> integer { return entry(2); }
    "#;
    // A checked length-four index emits CMP RCX, 4. A lane selector
    // compares only positions 1..3. The second source-local Load must
    // preserve, not duplicate, the already established bound.
    for image in [
        emit_elf64_linux_executable(source, WORK, STACK)
            .unwrap()
            .image,
        emit_pe32plus_windows_executable(source, WORK, STACK)
            .unwrap()
            .image,
    ] {
        let checks = image
            .windows(4)
            .filter(|bytes| *bytes == [0x48, 0x83, 0xf9, 4])
            .count();
        assert_eq!(checks, 1);
    }
}
