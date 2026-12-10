use scarp::native_object::{
    emit_elf64_bounded_integer_function, emit_elf64_checked_integer_function,
};

fn text(object: &[u8]) -> &[u8] {
    let read = |offset| {
        usize::try_from(u64::from_le_bytes(
            object[offset..offset + 8].try_into().unwrap(),
        ))
        .unwrap()
    };
    let header = read(40) + 64;
    let start = read(header + 24);
    &object[start..start + read(header + 32)]
}

#[test]
fn sufficiently_large_hosted_functions_pack_local_failures_only() {
    let decoder = [
        0x0f, 0xb6, 0xc2, 0xc1, 0xea, 8, 0x48, 0xc1, 0xe2, 32, 0x48, 0x09, 0xc2,
    ];
    let small = "pure funcra f()->integer { return 3; }";
    let larger = "pure funcra f(x:integer)->integer { return (x + 3) * 6; }";
    let plain = emit_elf64_checked_integer_function(larger).unwrap();
    let small = emit_elf64_bounded_integer_function(small, 30).unwrap();
    let larger = emit_elf64_bounded_integer_function(larger, 30).unwrap();
    let has_decoder = |object: &[u8]| text(object).windows(decoder.len()).any(|w| w == decoder);
    assert!(!has_decoder(&plain.object));
    assert!(!has_decoder(&small.object));
    assert!(has_decoder(&larger.object));
    let hosted = text(&larger.object);
    assert!(hosted.windows(6).any(|w| w == [0xba, 4, 0, 0, 0, 0x0f]));
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn nested_native_failures_retain_the_complete_sysv_result() {
    use std::{fs, path::PathBuf, process::Command};

    use scarp::{
        diagnostics::DiagnosticKind,
        native_object::{
            emit_elf64_bounded_integer_entry, CHECKED_KERNEL_DIVISION_BY_ZERO,
            CHECKED_KERNEL_INTEGER_OVERFLOW,
        },
        RunError,
    };

    let cc = std::env::var_os("SCARP_CC").unwrap_or_else(|| "cc".into());
    if Command::new(&cc).arg("--version").output().is_err() {
        assert!(std::env::var_os("SCARP_REQUIRE_C").is_none());
        return;
    }
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let dir = Cleanup(std::env::temp_dir().join(format!(
        "scarp-native-compact-failures-{}",
        std::process::id()
    )));
    fs::create_dir(&dir.0).unwrap();
    let harness = dir.0.join("main.c");
    let object = dir.0.join("kernel.o");
    let output = dir.0.join("main");
    fs::write(&harness, r#"#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
struct result { int64_t value; uint32_t status, span; };
extern struct result scarp_bounded_integer_entry(int64_t, int64_t);
int main(int argc, char **argv) {
    alarm(5);
    for (int i=1;i+1<argc;i+=2) {
        struct result r = scarp_bounded_integer_entry(strtoll(argv[i],0,10),strtoll(argv[i+1],0,10));
        printf("%" PRId64 " %" PRIu32 " %" PRIu32 "\n",r.value,r.status,r.span);
    }
    return 0;
}
"#).unwrap();

    let ladder = "    keep += 1;\r\n".repeat(120);
    let source = format!(
        "// स्थिति\r\n        pure funcra main(x:integer, stage:integer)->integer {{
            if stage == 0 {{ return middle(x); }}
            if stage == 1 {{ return tall(x); }}
            return x + 1;
        }}
        pure funcra middle(x:integer)->integer {{ return leaf(x) + 1; }}
        pure funcra leaf(x:integer)->integer {{ return 1/x; }}
        pure funcra tall(x:integer)->integer {{
            var keep=x;
{ladder}
            return keep/x;
        }}"
    );
    let artifact = emit_elf64_bounded_integer_entry(&source, "main", 1600).unwrap();
    fs::write(&object, &artifact.object).unwrap();
    let link = Command::new(&cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
        .arg(&harness)
        .arg(&object)
        .arg("-o")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        link.status.success(),
        "{}",
        String::from_utf8_lossy(&link.stderr)
    );
    let inputs: Vec<_> = [0, 1, 2]
        .into_iter()
        .flat_map(|stage| [i64::MIN, -3, -2, -1, 0, 1, 2, 3, i64::MAX].map(move |x| [x, stage]))
        .collect();
    let native = Command::new(&output)
        .args(inputs.iter().flatten().map(i64::to_string))
        .output()
        .unwrap();
    assert!(native.status.success());
    let stdout = String::from_utf8(native.stdout).unwrap();
    assert_eq!(stdout.lines().count(), inputs.len());
    let mut late_failure = false;
    for (row, [x, stage]) in stdout.lines().zip(inputs) {
        let fields: Vec<_> = row.split_whitespace().collect();
        assert_eq!(fields.len(), 3);
        let value = fields[0].parse::<i64>().unwrap();
        let status = fields[1].parse::<u32>().unwrap();
        let id = fields[2].parse::<usize>().unwrap();
        let mut expected = Vec::new();
        match scarp::run(
            &format!("{source} print(main({x},{stage}));"),
            &mut expected,
        ) {
            Ok(()) => {
                assert_eq!(format!("{value}\n").as_bytes(), expected);
                assert_eq!((status, id), (0, 0));
            }
            Err(RunError::Diagnostic(error)) => {
                let code = match error.kind {
                    DiagnosticKind::DivisionByZero => CHECKED_KERNEL_DIVISION_BY_ZERO,
                    DiagnosticKind::ArithmeticOverflow => CHECKED_KERNEL_INTEGER_OVERFLOW,
                    _ => panic!("{error:?}"),
                };
                assert_eq!(
                    (value, status, artifact.failure_spans[id]),
                    (0, code, error.span)
                );
                assert!(expected.is_empty());
                if x == 0 && stage == 1 {
                    assert!(
                        id > 255,
                        "late callee error must keep upper span bits: {id}"
                    );
                    late_failure = true;
                }
            }
            Err(error) => panic!("{error:?}"),
        }
    }
    assert!(late_failure);
}
