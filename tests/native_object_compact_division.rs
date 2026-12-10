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
fn bounded_division_uses_checked_neg_and_skips_idiv_for_minus_one() {
    for op in ["/", "%"] {
        let source = format!("pure funcra f(a:integer,b:integer)->integer {{ return a {op} b; }}");
        let bounded = emit_elf64_bounded_integer_function(&source, 100).unwrap();
        let checked = emit_elf64_checked_integer_function(&source).unwrap();
        let encoded = [0x48, 0x83, 0xf9, 0xff, 0x75];
        let machine = text(&bounded.object);
        let start = machine
            .windows(encoded.len())
            .position(|window| window == encoded)
            .expect("short branch over guarded -1 path");
        let ordinary = start + encoded.len() + 1 + usize::from(machine[start + encoded.len()]);
        assert_eq!(
            &machine[start + encoded.len() + 1..start + encoded.len() + 4],
            &[0x48, 0xf7, 0xd8]
        );
        assert_eq!(
            &machine[ordinary..ordinary + 5],
            &[0x48, 0x99, 0x48, 0xf7, 0xf9]
        );
        assert!(text(&checked.object)
            .windows(6)
            .any(|window| window == [0x48, 0x83, 0xf9, 0xff, 0x0f, 0x85]));
        assert!(!text(&checked.object)
            .windows(encoded.len())
            .any(|window| window == encoded));
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn linked_checked_division_and_remainder_match_signed_reference() {
    use std::{fs, path::PathBuf, process::Command};

    use scarp::{
        diagnostics::DiagnosticKind,
        native_object::{CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_INTEGER_OVERFLOW},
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
    let dir =
        Cleanup(std::env::temp_dir().join(format!("scarp-native-division-{}", std::process::id())));
    fs::create_dir(&dir.0).unwrap();
    let harness = dir.0.join("main.c");
    let object = dir.0.join("kernel.o");
    let output = dir.0.join("main");
    fs::write(
        &harness,
        r#"#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
struct result { int64_t value; uint32_t status, span; };
extern struct result scarp_bounded_integer_function(int64_t, int64_t, int64_t);
int main(int argc, char **argv) {
    alarm(5);
    for (int i=1; i+2<argc; i+=3) {
        struct result r = scarp_bounded_integer_function(
            strtoll(argv[i],0,10), strtoll(argv[i+1],0,10), strtoll(argv[i+2],0,10));
        printf("%" PRId64 " %" PRIu32 " %" PRIu32 "\n", r.value, r.status, r.span);
    }
    return 0;
}
"#,
    )
    .unwrap();

    for (kind, width) in [
        ("integer", 64),
        ("i64", 64),
        ("isize", 64),
        ("i32", 32),
        ("i16", 16),
        ("i8", 8),
    ] {
        let contract = if kind == "integer" {
            "bind a=x; bind b=y;".to_string()
        } else {
            format!("bind a=to_{kind}(x); bind b=to_{kind}(y);")
        };
        let result = |op| {
            if kind == "integer" {
                format!("a {op} b")
            } else {
                format!("to_integer(a {op} b)")
            }
        };
        let quotient = result('/');
        let remainder = result('%');
        let source = format!(
            "// भागफल\r\npure funcra f(x:integer,y:integer,r:integer)->integer {{
            {contract}
            return if r==0 {{ {quotient} }} else {{ {remainder} }};
        }}"
        );
        let artifact = emit_elf64_bounded_integer_function(&source, 150).unwrap();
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
        let min = i64::MIN >> (64 - width);
        let max = i64::MAX >> (64 - width);
        let numerators: Vec<_> = if width == 8 {
            (min..=max).collect()
        } else {
            vec![
                min,
                min + 1,
                min + 2,
                -64,
                -9,
                -3,
                -2,
                -1,
                0,
                1,
                2,
                3,
                9,
                64,
                max - 2,
                max - 1,
                max,
            ]
        };
        let mut inputs = Vec::new();
        for a in numerators {
            for b in [min, -63, -3, -1, 0, 1, 2, 63, max] {
                for mode in [0, 1] {
                    inputs.push([a, b, mode]);
                }
            }
        }
        let native = Command::new(&output)
            .args(inputs.iter().flatten().map(i64::to_string))
            .output()
            .unwrap();
        assert!(native.status.success(), "{kind}");
        let stdout = String::from_utf8(native.stdout).unwrap();
        assert_eq!(stdout.lines().count(), inputs.len());
        for (row, [x, y, r]) in stdout.lines().zip(inputs) {
            let fields: Vec<_> = row.split_whitespace().collect();
            assert_eq!(fields.len(), 3);
            let value = fields[0].parse::<i64>().unwrap();
            let status = fields[1].parse::<u32>().unwrap();
            let span_id = fields[2].parse::<usize>().unwrap();
            let mut expected = Vec::new();
            let operator = if r == 0 { '/' } else { '%' };
            let reference = if y == 0 || (x == min && y == -1) {
                None
            } else if r == 0 {
                Some(x / y)
            } else {
                Some(x % y)
            };
            match scarp::run(&format!("{source} print(f({x},{y},{r}));"), &mut expected) {
                Ok(()) => {
                    assert_eq!(reference, Some(value), "{kind}: {x} {operator} {y}");
                    assert_eq!(format!("{value}\n").as_bytes(), expected);
                    assert_eq!((status, span_id), (0, 0));
                }
                Err(RunError::Diagnostic(error)) => {
                    let code = match error.kind {
                        DiagnosticKind::DivisionByZero => CHECKED_KERNEL_DIVISION_BY_ZERO,
                        DiagnosticKind::ArithmeticOverflow
                        | DiagnosticKind::FixedIntegerOverflow => CHECKED_KERNEL_INTEGER_OVERFLOW,
                        _ => panic!("{kind}: {error:?}"),
                    };
                    assert_eq!(reference, None, "{kind}: {x} {operator} {y}");
                    assert_eq!(
                        (value, status, artifact.failure_spans[span_id]),
                        (0, code, error.span)
                    );
                    assert_eq!(
                        &source[error.span.start..error.span.end],
                        operator.to_string()
                    );
                    assert!(expected.is_empty());
                }
                Err(error) => panic!("{kind}: {error:?}"),
            }
        }
    }
}
