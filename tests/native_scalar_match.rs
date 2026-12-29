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

struct Workspace(PathBuf);

impl Workspace {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "scarp-native-matches-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn result(&self, source: &str) -> i32 {
        let output = emit(source, 50_000, 8_192).expect("native compilation");
        let image = self.0.join("match.exe");
        write(&image, &output.image).expect("write native image");
        let mut remaining = 6;
        let status = loop {
            match Command::new(&image).status() {
                Ok(status) => break status,
                Err(error)
                    if cfg!(target_os = "linux")
                        && error.raw_os_error() == Some(26)
                        && remaining > 0 =>
                {
                    remaining -= 1;
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(error) => panic!("run {image:?}: {error}"),
            }
        };
        status.code().expect("native process exited normally")
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn agrees(source: &str, expected: i32) {
    let mut output = Vec::new();
    scarp::run(&format!("{source}\nprint(main());"), &mut output).expect("interpret same program");
    assert_eq!(output, format!("{expected}\n").as_bytes());
    assert_eq!(Workspace::new().result(source), expected);
}

#[test]
fn unordered_integer_arms_distinguish_full_width_endpoints_and_fallback() {
    agrees(
        r#"
        pure funcra select(x: integer) -> integer {
            match on x {
                case 4294967297 { return 1; }
                case -9223372036854775808 { return 2; }
                case 0 { return 3; }
                case 9223372036854775807 { return 4; }
                case -2147483648 { return 5; }
                case 1 { return 6; }
                case _ { return 7; }
            }
        }
        pure funcra main() -> integer {
            if select(4294967297) != 1 { return 11; }
            if select(-9223372036854775808) != 2 { return 12; }
            if select(0) != 3 { return 13; }
            if select(9223372036854775807) != 4 { return 14; }
            if select(-2147483648) != 5 { return 15; }
            if select(1) != 6 { return 16; }
            if select(-4294967295) != 7 { return 17; }
            return 0;
        }
    "#,
        0,
    );
}

#[test]
fn signed_byte_match_keys_use_compact_compares_in_native_code() {
    let source = r#"
        pure funcra select(x: integer) -> integer {
            match on x {
                case -129 { return 11; }
                case -128 { return 12; }
                case -1 { return 13; }
                case 0 { return 14; }
                case 1 { return 15; }
                case 127 { return 16; }
                case 128 { return 17; }
                case _ { return 18; }
            }
        }

        pure funcra main() -> integer {
            if select(-129) != 11 { return 21; }
            if select(-128) != 12 { return 22; }
            if select(-1) != 13 { return 23; }
            if select(0) != 14 { return 24; }
            if select(1) != 15 { return 25; }
            if select(127) != 16 { return 26; }
            if select(128) != 17 { return 27; }
            if select(255) != 18 { return 28; }
            return 0;
        }
    "#;
    agrees(source, 0);

    let image = emit(source, 50_000, 8_192).unwrap().image;
    let has_bytes = |bytes: &[u8]| image.windows(bytes.len()).any(|window| window == bytes);
    for key in [-128_i8, -1, 1, 127] {
        assert!(has_bytes(&[0x48, 0x83, 0xf8, key as u8]), "key {key}");
        let mut old = vec![0x48, 0x3d];
        old.extend_from_slice(&i32::from(key).to_le_bytes());
        assert!(!has_bytes(&old), "key {key} still uses an imm32 compare");
    }
    for key in [-129_i32, 128] {
        let mut bytes = vec![0x48, 0x3d];
        bytes.extend_from_slice(&key.to_le_bytes());
        assert!(has_bytes(&bytes), "key {key}");
    }
}

#[test]
fn generated_match_keys_cover_signed_byte_domain_and_wide_boundaries() {
    use std::fmt::Write as _;

    let small = (-128_i64..=127).collect::<Vec<_>>();
    let wide = [
        i64::MIN,
        i64::from(i32::MIN) - 1,
        i64::from(i32::MIN),
        -65_536,
        -257,
        -129,
        128,
        255,
        256,
        65_536,
        i64::from(i32::MAX),
        i64::from(i32::MAX) + 1,
        i64::from(u32::MAX),
        i64::from(u32::MAX) + 1,
        i64::MAX,
    ];
    // Keep each source program small and give each key a unique result. The
    // actual native executable must select every arm and a wildcard miss.
    for keys in small.chunks(16).chain(std::iter::once(wide.as_slice())) {
        let mut source = String::from("pure funcra select(x: integer) -> integer { match on x {\n");
        for (index, key) in keys.iter().enumerate() {
            writeln!(source, "case {key} {{ return {}; }}", index + 1).unwrap();
        }
        source.push_str("case _ { return 100; } } }\npure funcra main() -> integer {\n");
        for (index, key) in keys.iter().enumerate() {
            writeln!(
                source,
                "if select({key}) != {} {{ return {}; }}",
                index + 1,
                index + 20,
            )
            .unwrap();
        }
        source.push_str("if select(300) != 100 { return 99; } return 0; }");
        agrees(&source, 0);

        let image = emit(&source, 50_000, 8_192).unwrap().image;
        for &key in keys {
            let bytes = if key == 0 {
                vec![0x48, 0x85, 0xc0] // test rax, rax
            } else if let Ok(byte) = i8::try_from(key) {
                vec![0x48, 0x83, 0xf8, byte as u8] // cmp rax, imm8
            } else if let Ok(word) = i32::try_from(key) {
                let mut cmp = vec![0x48, 0x3d]; // cmp rax, imm32
                cmp.extend_from_slice(&word.to_le_bytes());
                cmp
            } else {
                let mut cmp = if let Ok(word) = u32::try_from(key) {
                    let mut load = vec![0xb9]; // mov ecx, imm32
                    load.extend_from_slice(&word.to_le_bytes());
                    load
                } else {
                    let mut load = vec![0x48, 0xb9]; // mov rcx, imm64
                    load.extend_from_slice(&key.to_le_bytes());
                    load
                };
                cmp.extend_from_slice(&[0x48, 0x39, 0xc8]); // cmp rax, rcx
                cmp
            };
            assert!(
                image.windows(bytes.len()).any(|window| window == bytes),
                "native match key {key} omitted expected compare {bytes:02x?}"
            );
        }
    }
}

#[test]
fn boolean_dispatch_matches_both_orders_and_joins_live_slots() {
    agrees(
        r#"
        pure funcra classify(x: integer) -> integer {
            bind retained = x + 5;
            var r = 100;
            match on x == 0 {
                case true { bind bonus = 7; r += bonus; }
                case false { bind bonus = 11; r -= bonus; }
            }
            match on x < 0 {
                case true { r += 19; }
                case _ { r += 23; }
            }
            return r + retained;
        }
        pure funcra main() -> integer {
            if classify(0) != 135 { return 21; }
            if classify(-3) != 110 { return 22; }
            if classify(3) != 120 { return 23; }
            return 0;
        }
    "#,
        0,
    );
}

#[test]
fn nested_dispatch_inside_repeat_preserves_loop_edges_and_short_circuiting() {
    agrees(
        r#"
        pure funcra step(x: integer) -> integer { return x * 2 - 1; }
        pure funcra main() -> integer {
            var count = 0;
            repeat 7 as i {
                match on step(i) {
                    case 3 { continue; }
                    case 9 { break; }
                    case _ {
                        match on i == 0 or 12 / i > 4 {
                            case true { count += i; }
                            case false { count += 2; }
                        }
                    }
                }
            }
            return count;
        }
    "#,
        5,
    );
}

#[test]
fn literal_text_match_agrees_with_interpreter() {
    agrees(
        r#"
        pure funcra main() -> integer {
            match on (if true { "café" } else { "" }) {
                case "café" { return 1; }
                case "" { return 2; }
                case "café" { return 17; }
                case _ { return 3; }
            }
        }
    "#,
        17,
    );
}

#[test]
fn stored_text_match_stays_an_explicit_native_error() {
    let text = r#"
        pure funcra main() -> integer {
            bind subject = "a";
            match on subject {
                case "a" { return 1; }
                case _ { return 0; }
            }
        }
    "#;
    scarp::compile(text).expect("language permits text matching");
    let Err(error) = emit(text, 50_000, 8_192) else {
        panic!("native compilation unexpectedly accepted stored text match");
    };
    assert_eq!(
        error.kind,
        scarp::diagnostics::DiagnosticKind::NativeUnsupported
    );
}
