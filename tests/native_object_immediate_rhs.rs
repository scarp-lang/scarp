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
fn bounded_integer_literal_rhs_uses_sign_extended_immediate_only_when_exact() {
    let emit = |body: &str, bounded: bool| {
        let source = format!("pure funcra f(x:integer)->integer {{ return {body}; }}");
        if bounded {
            emit_elf64_bounded_integer_function(&source, 100).unwrap()
        } else {
            emit_elf64_checked_integer_function(&source).unwrap()
        }
    };
    let cases = [
        ("x + 127", &[0x48, 0x83, 0xc0, 127][..]),
        ("x - 128", &[0x48, 0x2d, 128, 0, 0, 0][..]),
        ("x ^ (-128)", &[0x48, 0x83, 0xf0, 0x80][..]),
        ("x & (-129)", &[0x48, 0x25, 0x7f, 0xff, 0xff, 0xff][..]),
        ("x * 127", &[0x48, 0x6b, 0xc0, 127][..]),
        ("x * 128", &[0x48, 0x69, 0xc0, 128, 0, 0, 0][..]),
    ];
    for (source, expected) in cases {
        let hosted = emit(source, true);
        let legacy = emit(source, false);
        assert!(
            text(&hosted.object)
                .windows(expected.len())
                .any(|w| w == expected),
            "{source}"
        );
        assert!(
            !text(&legacy.object)
                .windows(expected.len())
                .any(|w| w == expected),
            "{source}"
        );
    }

    // The last positive signed 32-bit boundary can use the accumulator
    // immediate. The following positive value cannot: the same bits
    // sign-extend to a negative operand.
    let boundary = emit("x + 2147483647", true);
    let refused = emit("x + 2147483648", true);
    assert!(text(&boundary.object)
        .windows(6)
        .any(|w| w == [0x48, 0x05, 0xff, 0xff, 0xff, 0x7f]));
    assert!(!text(&refused.object)
        .windows(6)
        .any(|w| w == [0x48, 0x05, 0, 0, 0, 0x80]));
    assert!(text(&refused.object)
        .windows(3)
        .any(|w| w == [0x48, 0x01, 0xc8]));
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn linked_literal_rhs_preserves_checked_arithmetic_and_exact_bitwise_results() {
    use std::{fs, path::PathBuf, process::Command};

    use scarp::{
        diagnostics::DiagnosticKind, native_object::CHECKED_KERNEL_INTEGER_OVERFLOW, RunError,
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
    let dir = Cleanup(
        std::env::temp_dir().join(format!("scarp-native-immediate-rhs-{}", std::process::id())),
    );
    fs::create_dir(&dir.0).unwrap();
    let harness = dir.0.join("main.c");
    let object = dir.0.join("kernel.o");
    let executable = dir.0.join("main");
    fs::write(&harness,r#"#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
struct result {int64_t value; uint32_t status,span;};
extern struct result scarp_bounded_integer_function(int64_t,int64_t);
int main(int argc,char **argv) {
    alarm(5);
    for(int i=1;i+1<argc;i+=2) {
        struct result r=scarp_bounded_integer_function(strtoll(argv[i],NULL,10),strtoll(argv[i+1],NULL,10));
        printf("%" PRId64 " %" PRIu32 " %" PRIu32 "\n",r.value,r.status,r.span);
    }
    return 0;
}
"#).unwrap();

    let immediates = [
        -2147483649_i64,
        -2147483648,
        -129,
        -128,
        0,
        127,
        128,
        2147483647,
        2147483648,
    ];
    for op in ['+', '-', '*', '&', '|', '^'] {
        let mut source =
            "// तात्कालिक\r\npure funcra f(x:integer,i:integer)->integer {\n".to_string();
        for (i, value) in immediates.iter().enumerate() {
            source.push_str(&format!("if i == {i} {{ return x {op} ({value}); }}\n"));
        }
        source.push_str("return 0; }");
        let artifact = emit_elf64_bounded_integer_function(&source, 300).unwrap();
        fs::write(&object, &artifact.object).unwrap();
        let linked = Command::new(&cc)
            .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
            .arg(&harness)
            .arg(&object)
            .arg("-o")
            .arg(&executable)
            .output()
            .unwrap();
        assert!(
            linked.status.success(),
            "{}",
            String::from_utf8_lossy(&linked.stderr)
        );
        let inputs: Vec<_> = immediates
            .iter()
            .enumerate()
            .flat_map(|(i, _)| {
                [
                    i64::MIN,
                    i64::MIN + 1,
                    -2147483649,
                    -2,
                    -1,
                    0,
                    1,
                    2,
                    2147483649,
                    i64::MAX - 1,
                    i64::MAX,
                ]
                .map(move |x| [x, i as i64])
            })
            .collect();
        let native = Command::new(&executable)
            .args(inputs.iter().flatten().map(i64::to_string))
            .output()
            .unwrap();
        assert!(native.status.success());
        let stdout = String::from_utf8(native.stdout).unwrap();
        assert_eq!(stdout.lines().count(), inputs.len());
        for (row, [x, i]) in stdout.lines().zip(inputs) {
            let literal = immediates[i as usize];
            let fields: Vec<_> = row.split_whitespace().collect();
            assert_eq!(fields.len(), 3);
            let value = fields[0].parse::<i64>().unwrap();
            let status = fields[1].parse::<u32>().unwrap();
            let id = fields[2].parse::<usize>().unwrap();
            let reference = match op {
                '+' => x.checked_add(literal),
                '-' => x.checked_sub(literal),
                '*' => x.checked_mul(literal),
                '&' => Some(x & literal),
                '|' => Some(x | literal),
                '^' => Some(x ^ literal),
                _ => unreachable!(),
            };
            let mut expected = Vec::new();
            match scarp::run(&format!("{source} print(f({x},{i}));"), &mut expected) {
                Ok(()) => {
                    assert_eq!(reference, Some(value), "{x} {op} {literal}");
                    assert_eq!(format!("{value}\n").as_bytes(), expected);
                    assert_eq!((status, id), (0, 0));
                }
                Err(RunError::Diagnostic(error)) => {
                    assert_eq!(reference, None, "{x} {op} {literal}");
                    assert_eq!(error.kind, DiagnosticKind::ArithmeticOverflow);
                    assert_eq!(
                        (value, status, artifact.failure_spans[id]),
                        (0, CHECKED_KERNEL_INTEGER_OVERFLOW, error.span)
                    );
                    assert_eq!(&source[error.span.start..error.span.end], op.to_string());
                    assert!(expected.is_empty());
                }
                Err(error) => panic!("{error:?}"),
            }
        }
    }
}
