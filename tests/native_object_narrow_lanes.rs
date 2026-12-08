use scarp::native_object::emit_elf64_bounded_integer_function;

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
fn narrow_byte_swaps_use_width_specific_hosted_instructions() {
    for (kind, expected) in [
        ("i16", &[0x66, 0xc1, 0xc8, 8][..]),
        ("u16", &[0x66, 0xc1, 0xc8, 8][..]),
        ("i32", &[0x0f, 0xc8][..]),
        ("u32", &[0x0f, 0xc8][..]),
    ] {
        let source = format!(
            "pure funcra f(x:integer)->integer {{
                return to_integer(bits_swap_bytes(to_{kind}(x)));
            }}"
        );
        let object = emit_elf64_bounded_integer_function(&source, 100).unwrap();
        let machine = text(&object.object);
        assert!(
            machine
                .windows(expected.len())
                .any(|bytes| bytes == expected),
            "{kind}"
        );
        assert!(
            !machine.windows(3).any(|bytes| bytes == [0x48, 0x0f, 0xc8]),
            "{kind}"
        );
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn linked_narrow_lanes_match_interpreter_and_independent_bit_oracle() {
    use std::{fs, path::PathBuf, process::Command};

    use scarp::{
        diagnostics::DiagnosticKind,
        native_object::{CHECKED_KERNEL_FIXED_INTEGER_CONVERSION, CHECKED_KERNEL_INVALID_SHIFT},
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
        Cleanup(std::env::temp_dir().join(format!("scarp-narrow-lanes-{}", std::process::id())));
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
struct result { int64_t value; uint32_t status; uint32_t span; };
extern struct result scarp_bounded_integer_function(int64_t, int64_t, int64_t);
int main(int argc, char **argv) {
    alarm(5);
    for (int i = 1; i + 2 < argc; i += 3) {
        struct result r = scarp_bounded_integer_function(
            strtoll(argv[i], NULL, 10), strtoll(argv[i+1], NULL, 10), strtoll(argv[i+2], NULL, 10));
        printf("%" PRId64 " %" PRIu32 " %" PRIu32 "\n", r.value, r.status, r.span);
    }
    return 0;
}
"#,
    )
    .unwrap();

    for (kind, width, signed) in [
        ("i8", 8, true),
        ("u8", 8, false),
        ("i16", 16, true),
        ("u16", 16, false),
        ("i32", 32, true),
        ("u32", 32, false),
    ] {
        let source = format!(
            "// बाइट\r\npure funcra f(mode:integer,x:integer,y:integer)->integer {{
                bind a=to_{kind}(x);
                if mode==0 {{ return to_integer(bits_swap_bytes(a)); }}
                if mode==1 {{ return to_integer(bits_reverse(a)); }}
                if mode==2 {{ return to_integer(a >>> y); }}
                bind b=to_{kind}(y);
                bind result=overflowing_add(a,b);
                return to_integer(result[0])*2 + (if result[1] {{1}} else {{0}});
            }}"
        );
        let mask = (1u64 << width) - 1;
        let narrow = |bits: u64| {
            let bits = bits & mask;
            if signed && bits >> (width - 1) != 0 {
                bits as i64 - (1i64 << width)
            } else {
                bits as i64
            }
        };
        let min = if signed { -(1i64 << (width - 1)) } else { 0 };
        let max = if signed {
            (1i64 << (width - 1)) - 1
        } else {
            mask as i64
        };
        let patterns = if width == 8 {
            (0..=mask).collect::<Vec<_>>()
        } else {
            let mut states = vec![0, 1, 0x80, 0x8101, 0xffff, 1 << (width - 1), mask];
            let mut seed = 0xdd22_8800_9fd9_4905_u64;
            for _ in 0..40 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                states.push((seed >> 27) & mask);
            }
            states
        };
        let mut cases = Vec::new();
        for p in patterns {
            let mut swap = 0;
            for i in (0..width).step_by(8) {
                swap |= ((p >> i) & 255) << (width - 8 - i);
            }
            let mut reverse = 0;
            for i in 0..width {
                reverse |= ((p >> i) & 1) << (width - 1 - i);
            }
            cases.push(([0, narrow(p), 0], Some(narrow(swap))));
            cases.push(([1, narrow(p), 0], Some(narrow(reverse))));
        }
        for count in [-1, 0, 1, width - 1, width] {
            for x in [min, max, -i64::from(signed), 1] {
                let expected = if (0..width).contains(&count) {
                    Some(narrow(((x as u64) & mask) >> count))
                } else {
                    None
                };
                cases.push(([2, x, count], expected));
            }
        }
        for (x, y) in [(max, 1), (max, max), (min, min), (min, 1), (1, 1), (0, 0)] {
            let sum = x + y;
            let value = narrow(sum as u64);
            cases.push((
                [3, x, y],
                Some(value * 2 + i64::from(!(min..=max).contains(&sum))),
            ));
        }
        cases.extend([([0, min - 1, 0], None), ([1, max + 1, 0], None)]);
        let artifact = emit_elf64_bounded_integer_function(&source, 250).unwrap();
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
        let args = cases
            .iter()
            .flat_map(|(inputs, _)| *inputs)
            .map(|x| x.to_string());
        let native = Command::new(&output).args(args).output().unwrap();
        assert!(native.status.success(), "{kind}");
        let stdout = String::from_utf8(native.stdout).unwrap();
        assert_eq!(stdout.lines().count(), cases.len(), "{kind}");
        for (row, ([mode, x, y], expected)) in stdout.lines().zip(cases) {
            let fields: Vec<_> = row.split_whitespace().collect();
            assert_eq!(fields.len(), 3);
            let value = fields[0].parse::<i64>().unwrap();
            let status = fields[1].parse::<u32>().unwrap();
            let span_id = fields[2].parse::<usize>().unwrap();
            let mut interpreter = Vec::new();
            match scarp::run(
                &format!("{source} print(f({mode},{x},{y}));"),
                &mut interpreter,
            ) {
                Ok(()) => {
                    assert_eq!(expected, Some(value), "{kind}: {mode} {x} {y}");
                    assert_eq!(format!("{value}\n").as_bytes(), interpreter);
                    assert_eq!((status, span_id), (0, 0));
                }
                Err(RunError::Diagnostic(error)) => {
                    let code = match error.kind {
                        DiagnosticKind::NumericConversion => {
                            CHECKED_KERNEL_FIXED_INTEGER_CONVERSION
                        }
                        DiagnosticKind::InvalidShift => CHECKED_KERNEL_INVALID_SHIFT,
                        _ => panic!("{kind}: {error:?}"),
                    };
                    assert_eq!(expected, None, "{kind}: {mode} {x} {y}");
                    assert_eq!(
                        (value, status, artifact.failure_spans[span_id]),
                        (0, code, error.span)
                    );
                    assert!(interpreter.is_empty());
                }
                Err(error) => panic!("{kind}: {error:?}"),
            }
        }
    }
}
