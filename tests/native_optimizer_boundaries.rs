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
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "scarp-optimizer-boundaries-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn compare(&self, case: &str, source: &str) {
        let mut output = Vec::new();
        scarp::run(&format!("{source}\nprint(main());"), &mut output)
            .unwrap_or_else(|error| panic!("{case}: interpreter: {error:?}"));
        assert_eq!(output, b"0\n", "{case}: interpreter sentinel");
        let image = emit(source, 10000, 8192)
            .unwrap_or_else(|error| panic!("{case}: native compiler: {error:?}"));
        let exe = self.0.join(format!("{case}.exe"));
        write(&exe, &image.image).unwrap();
        // Parallel Linux spawns may transiently inherit a writer before
        // close-on-exec runs. Retry only that launch error, not the exit status.
        for attempt in 0..=4 {
            match Command::new(&exe).status() {
                Ok(status) => {
                    assert_eq!(status.code(), Some(0), "{case}");
                    return;
                }
                Err(error)
                    if cfg!(target_os = "linux")
                        && error.raw_os_error() == Some(26)
                        && attempt < 4 =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(error) => panic!("{case}: cannot launch {}: {error}", exe.display()),
            }
        }
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn host_bitwise_identity_preserves_every_bit_at_signed_extremes() {
    let fixture = Temp::new();
    let mut source = String::from("pure funcra check(x: integer, expect: integer) -> integer {");
    for (index, expression) in [
        "x | 0", "0 | x", "x ^ 0", "0 ^ x", "x & -1", "-1 & x", "x << 0", "x >> 0", "x >>> 0",
    ]
    .into_iter()
    .enumerate()
    {
        // Compare full-width results inside Scarp; process exit codes truncate them.
        source.push_str(&format!(
            "if ({expression}) != expect {{ return {}; }}",
            index + 1
        ));
    }
    source.push_str("return 0; }");
    for (case, integer) in [
        ("min", "-9223372036854775808"),
        ("max", "9223372036854775807"),
        ("negative-pattern", "-4294967297"),
        ("positive-pattern", "4294967297"),
    ] {
        let program = format!(
            "{source} pure funcra main() -> integer {{ return check({integer}, {integer}); }}"
        );
        fixture.compare(case, &program);
    }
}

#[test]
fn host_identity_does_not_import_one_branch_fact_into_a_join() {
    let fixture = Temp::new();
    let source = "
        pure funcra check(gate: integer, x: integer, expect: integer) -> integer {
            var mask: integer = 0;
            if gate == 0 { mask = -1; }
            else { mask = 255; }
            bind result = (x & mask) ^ 0;
            if result != expect { return 1; }
            return 0;
        }";
    for (case, gate, expected) in [
        ("identity-arm", 0, "-4294967297"),
        ("masking-arm", 1, "255"),
    ] {
        let program = format!(
            "{source} pure funcra main() -> integer {{ return check({gate}, -4294967297, {expected}); }}"
        );
        fixture.compare(case, &program);
    }
}
