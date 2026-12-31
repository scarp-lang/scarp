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
use std::{fs, path::PathBuf, process::Command, time::Duration};

const SOURCE: &str = r#"
pure funcra mix(a: integer, b: integer, c: integer) -> integer {
    return (a * 7 + b * 3 + c + 23) % 101;
}

pure funcra relay(a: integer, b: integer, c: integer) -> integer {
    bind left = mix(a, b, c);
    return mix(left, c, a);
}

pure funcra inner(seed: integer, start: integer, stop: integer) -> integer {
    var carry = start;
    repeat 5 as j {
        if j == 1 { continue; }
        if j == stop { break; }
        if j == 3 and seed == 2 { return mix(carry, seed, j); }
        carry = if (seed + j) % 2 == 0 {
            relay(carry, seed, j)
        } else {
            mix(j, carry, seed)
        };
    }
    return carry;
}

pure funcra evaluate(seed: integer, stop: integer) -> integer {
    var carry = seed + 11;
    repeat 4 as i {
        if (seed + i) % 4 == 0 { continue; }
        carry = inner(seed, carry, stop);
        if i == stop { break; }
        carry = relay(carry, i, seed);
    }
    return mix(carry, seed, stop);
}
"#;

fn mix(a: i32, b: i32, c: i32) -> i32 {
    (a * 7 + b * 3 + c + 23) % 101
}

fn relay(a: i32, b: i32, c: i32) -> i32 {
    mix(mix(a, b, c), c, a)
}

fn inner(seed: i32, carry: i32, stop: i32) -> i32 {
    let mut carry = carry;
    for j in 0..5 {
        if j == 1 {
            continue;
        }
        if j == stop {
            break;
        }
        if j == 3 && seed == 2 {
            return mix(carry, seed, j);
        }
        carry = if (seed + j) % 2 == 0 {
            relay(carry, seed, j)
        } else {
            mix(j, carry, seed)
        };
    }
    carry
}

fn expected(seed: i32, stop: i32) -> i32 {
    let mut carry = seed + 11;
    for i in 0..4 {
        if (seed + i) % 4 == 0 {
            continue;
        }
        carry = inner(seed, carry, stop);
        if i == stop {
            break;
        }
        carry = relay(carry, i, seed);
    }
    mix(carry, seed, stop)
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn nested_native_control_matches_interpreter_and_independent_model() {
    let root = std::env::temp_dir().join(format!(
        "scarp-alpha5-native-control-{}",
        std::process::id()
    ));
    fs::create_dir(&root).expect("unique native test directory");
    let scratch = Scratch(root);
    for seed in 0..4 {
        for stop in 0..6 {
            let context = format!("seed={seed}, stop={stop}");
            let source = format!(
                "{SOURCE}\npure funcra main() -> integer {{ return evaluate({seed}, {stop}); }}"
            );
            let expected = expected(seed, stop);
            // Keep the mathematical result below 128: Linux exit codes
            // must not truncate it or confuse it with native checked faults.
            assert!((0..101).contains(&expected));
            let mut interpreted = Vec::new();
            scarp::run(&format!("{source}\nprint(main());"), &mut interpreted)
                .unwrap_or_else(|error| panic!("{context}: interpreter: {error:?}"));
            assert_eq!(interpreted, format!("{expected}\n").as_bytes(), "{context}");

            let native = emit(&source, 80_000, 65_536)
                .unwrap_or_else(|error| panic!("{context}: native lowering: {error:?}"));
            let exe = scratch.0.join(format!("case-{seed}-{stop}.exe"));
            write(&exe, &native.image)
                .unwrap_or_else(|error| panic!("{context}: native publication: {error:?}"));
            let mut attempts = 0;
            let status = loop {
                match Command::new(&exe).status() {
                    // Only transient Linux text-file-busy is retried.
                    Err(error)
                        if cfg!(target_os = "linux")
                            && error.raw_os_error() == Some(26)
                            && attempts < 5 =>
                    {
                        attempts += 1;
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    result => break result,
                }
            }
            .unwrap_or_else(|error| panic!("{context}: native process: {error}"));
            assert_eq!(status.code(), Some(expected), "{context}");
        }
    }
}
