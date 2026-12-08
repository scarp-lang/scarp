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

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|bytes| bytes == needle)
}

#[test]
fn bounded_literal_shifts_emit_the_exact_immediate_forms() {
    for (operator, mod_rm) in [("<<", 0xe0), (">>", 0xf8), (">>>", 0xe8)] {
        for count in [0, 1, 7, 31, 63, 64] {
            let source =
                format!("pure funcra f(x:integer)->integer {{ return x {operator} {count}; }}");
            let optimized = emit_elf64_bounded_integer_function(&source, 100).unwrap();
            let checked = emit_elf64_checked_integer_function(&source).unwrap();
            let native = text(&optimized.object);
            assert!(contains(text(&checked.object), &[0x48, 0xd3, mod_rm]));
            match count {
                0 => assert!(
                    !contains(native, &[0x48, 0xd3, mod_rm])
                        && !contains(native, &[0x48, 0xd1, mod_rm])
                        && !contains(native, &[0x48, 0xc1, mod_rm])
                ),
                1 => assert!(contains(native, &[0x48, 0xd1, mod_rm])),
                64 => assert!(contains(native, &[0x48, 0xd3, mod_rm])),
                _ => assert!(contains(native, &[0x48, 0xc1, mod_rm, count])),
            }
            assert_eq!(
                optimized
                    .failure_spans
                    .iter()
                    .filter(|span| &source[span.start..span.end] == operator)
                    .count(),
                // Keep the source Work span. Only an invalid literal
                // additionally preserves the checked shift's failure span.
                if count == 64 { 2 } else { 1 }
            );
        }
    }
    for (kind, op, shift, width, extension) in [
        ("i8", ">>>", 0xe8, 8, &[0x0f, 0xb6, 0xc0][..]),
        ("i16", ">>>", 0xe8, 16, &[0x0f, 0xb7, 0xc0][..]),
        ("u32", ">>", 0xe8, 32, &[][..]),
        ("i32", ">>", 0xf8, 32, &[][..]),
    ] {
        let source = format!(
            "pure funcra f(x:integer)->integer {{
                return to_integer(to_{kind}(x) {op} {count});
            }}",
            count = width - 1
        );
        let object = emit_elf64_bounded_integer_function(&source, 100).unwrap();
        let mut pattern = extension.to_vec();
        pattern.extend([0x48, 0xc1, shift, width - 1]);
        assert!(contains(text(&object.object), &pattern), "{kind} {op}");
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod linked {
    use super::*;
    use scarp::{
        diagnostics::DiagnosticKind,
        native_object::{CHECKED_KERNEL_INVALID_SHIFT, CHECKED_KERNEL_WORK_LIMIT},
        RunError,
    };
    use std::{
        fs,
        path::{Path, PathBuf},
        process::Command,
    };

    struct TempDirectory(PathBuf);
    impl Drop for TempDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn check_command(command: &mut Command) -> Vec<u8> {
        let result = command.output().unwrap();
        assert!(
            result.status.success(),
            "{command:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        result.stdout
    }

    fn emit(directory: &Path, source: &str, budget: u32) -> PathBuf {
        let input = directory.join("शिफ्ट.srp");
        let object = directory.join("shift.o");
        if object.exists() {
            fs::remove_file(&object).unwrap();
        }
        fs::write(&input, source).unwrap();
        check_command(
            Command::new(env!("CARGO_BIN_EXE_scarp"))
                .args(["native-object", "--json", "x86_64-none", "bounded"])
                .arg(budget.to_string())
                .arg(input)
                .arg("-o")
                .arg(&object),
        );
        object
    }

    fn read_results(stdout: Vec<u8>) -> Vec<(i64, u32, usize)> {
        String::from_utf8(stdout)
            .unwrap()
            .lines()
            .map(|line| {
                let mut columns = line.split_whitespace();
                let value = columns.next().unwrap().parse().unwrap();
                let status = columns.next().unwrap().parse().unwrap();
                let span = columns.next().unwrap().parse().unwrap();
                assert!(columns.next().is_none());
                (value, status, span)
            })
            .collect()
    }

    fn reference(x: i64, count: i64, op: &str, width: u8, signed: bool) -> Option<i64> {
        if !(0..i64::from(width)).contains(&count) {
            return None;
        }
        let mask = u64::MAX >> (64 - width);
        let bits = x as u64 & mask;
        let result = match op {
            "<<" => bits << count & mask,
            ">>" if signed => (x >> count) as u64 & mask,
            ">>" | ">>>" => bits >> count,
            _ => unreachable!(),
        };
        if signed {
            let pad = 64 - width;
            Some(((result << pad) as i64) >> pad)
        } else {
            Some(result as i64)
        }
    }

    #[test]
    fn linked_cli_objects_match_interpreter_and_independent_width_oracle() {
        let cc = std::env::var_os("SCARP_CC").unwrap_or_else(|| "cc".into());
        if Command::new(&cc).arg("--version").output().is_err() {
            assert!(std::env::var_os("SCARP_REQUIRE_C").is_none());
            return;
        }
        let dir = TempDirectory(
            std::env::temp_dir().join(format!("scarp-native-shifts-{}", std::process::id())),
        );
        fs::create_dir(&dir.0).unwrap();
        let harness = dir.0.join("main.c");
        let exe = dir.0.join("main");
        fs::write(
            &harness,
            r#"#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
struct result {int64_t value; uint32_t status, span;};
extern struct result scarp_bounded_integer_function(int64_t,int64_t);
int main(int argc,char **argv) {
    alarm(5);
    for (int i=1;i+1<argc;i+=2) {
        struct result r=scarp_bounded_integer_function(strtoll(argv[i],0,10),strtoll(argv[i+1],0,10));
        printf("%" PRId64 " %" PRIu32 " %" PRIu32 "\n",r.value,r.status,r.span);
    }
    return 0;
}
"#,
        )
        .unwrap();

        let link = |object: &Path| {
            check_command(
                Command::new(&cc)
                    .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
                    .arg(&harness)
                    .arg(object)
                    .arg("-o")
                    .arg(&exe),
            );
        };

        for (kind, width, signed) in [
            ("i8", 8, true),
            ("u8", 8, false),
            ("i16", 16, true),
            ("u16", 16, false),
            ("i32", 32, true),
            ("u32", 32, false),
            ("i64", 64, true),
            ("u64", 64, false),
            ("integer", 64, true),
        ] {
            let mut source =
                "// गणना 😀\r\npure funcra f(x:integer,mode:integer)->integer{\n".to_string();
            let wide_unsigned = kind == "u64";
            if wide_unsigned {
                // Transport all u64 bit patterns through the signed ABI.
                // Build the high marker by addition, not by the shift under test.
                source.push_str(
                    "bind high = to_u64(9223372036854775807) + to_u64(1);
                     bind unsigned_x = if x < 0 {
                        high + to_u64(x - (-9223372036854775808))
                     } else { to_u64(x) };
",
                );
            }
            let left = match kind {
                "integer" => "x".to_string(),
                "u64" => "unsigned_x".to_string(),
                _ => format!("to_{kind}(x)"),
            };
            let mut modes = Vec::new();
            for op in ["<<", ">>", ">>>"] {
                for count in [0, 1, 2, i64::from(width) - 1, i64::from(width), -1] {
                    let case = format!("{left} {op} ({count})");
                    let payload = match kind {
                        "integer" => format!("return {case};"),
                        "u64" => format!(
                            "bind bits = {case};
                             if bits < high {{ return to_integer(bits); }}
                             return to_integer(bits - high) + (-9223372036854775808);"
                        ),
                        _ => format!("return to_integer({case});"),
                    };
                    source.push_str(&format!("if mode=={} {{ {payload} }}\n", modes.len()));
                    modes.push((op, count));
                }
            }
            source.push_str("return 0; }");
            let budget = 10_000;
            let object = emit(&dir.0, &source, budget);
            let artifact = emit_elf64_bounded_integer_function(&source, budget).unwrap();
            assert_eq!(fs::read(&object).unwrap(), artifact.object);
            link(&object);
            let min = if signed || wide_unsigned {
                i64::MIN >> (64 - width)
            } else {
                0
            };
            let max = if signed || wide_unsigned {
                i64::MAX >> (64 - width)
            } else {
                (1_i64 << width) - 1
            };
            let mut values = vec![min, min + 1, max - 1, max, 0, 1, 3];
            if signed || wide_unsigned {
                values.extend([-1, -7, -127]);
            }
            let mut seed = 0x0eef_e300_caa5_99ce_u64;
            for _ in 0..17 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let offset = seed >> (64 - width);
                values.push((min as u64).wrapping_add(offset) as i64);
            }
            let cases = modes
                .iter()
                .enumerate()
                .flat_map(|(index, &(op, count))| {
                    values.iter().map(move |&x| (x, index, op, count))
                })
                .collect::<Vec<_>>();
            let args = cases
                .iter()
                .flat_map(|&(x, i, _, _)| [x.to_string(), i.to_string()]);
            let results = read_results(check_command(Command::new(&exe).args(args)));
            assert_eq!(results.len(), cases.len());
            for ((value, status, id), (x, mode, op, count)) in results.into_iter().zip(cases) {
                let expected = reference(x, count, op, width, signed);
                let mut interpreted = Vec::new();
                let invocation = format!("{source} print(f({x},{mode}));");
                match scarp::run(&invocation, &mut interpreted) {
                    Ok(()) => {
                        assert_eq!(expected, Some(value), "{kind}: {x} {op} {count}");
                        assert_eq!(format!("{value}\n").as_bytes(), interpreted);
                        assert_eq!((status, id), (0, 0));
                    }
                    Err(RunError::Diagnostic(error)) => {
                        assert_eq!(expected, None, "{kind}: {error:?}");
                        assert_eq!(error.kind, DiagnosticKind::InvalidShift);
                        assert_eq!(
                            (value, status, artifact.failure_spans[id]),
                            (0, CHECKED_KERNEL_INVALID_SHIFT, error.span)
                        );
                        assert_eq!(&source[error.span.start..error.span.end], op);
                    }
                    Err(error) => panic!("{kind}: {error:?}"),
                }
            }
        }

        // Both native encodings must charge the literal/read and operator
        // at exactly the same work allowance. A valid count cannot hide
        // work exhaustion and an invalid count cannot precede that guard.
        let fixed = "pure funcra f(x:integer,n:integer)->integer{return x << 1;}";
        let dynamic = "pure funcra f(x:integer,n:integer)->integer{return x << n;}";
        let invalid = "pure funcra f(x:integer,n:integer)->integer{return x << 64;}";
        for work in 0..=8 {
            let read = |source| {
                let object = emit(&dir.0, source, work);
                link(&object);
                let result = read_results(check_command(Command::new(&exe).args(["3", "1"])));
                assert_eq!(result.len(), 1);
                (result[0].0, result[0].1)
            };
            let a = read(fixed);
            let b = read(dynamic);
            let c = read(invalid);
            assert_eq!(a, b, "budget {work}");
            if a.1 == 0 {
                assert_eq!(a, (6, 0));
                assert_eq!(c, (0, CHECKED_KERNEL_INVALID_SHIFT));
            } else {
                assert_eq!(a, (0, CHECKED_KERNEL_WORK_LIMIT));
                assert_eq!(c, a);
            }
        }
    }
}
