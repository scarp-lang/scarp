use scarp::native_object::{
    emit_elf64_bounded_integer_function, emit_elf64_checked_integer_function,
};

fn exec_text(object: &[u8]) -> &[u8] {
    let word = |offset| {
        usize::try_from(u64::from_le_bytes(
            object[offset..offset + 8].try_into().unwrap(),
        ))
        .unwrap()
    };
    let section = word(40) + 64;
    let start = word(section + 24);
    &object[start..start + word(section + 32)]
}

fn has_idiv(object: &[u8]) -> bool {
    exec_text(object)
        .windows(3)
        .any(|bytes| bytes == [0x48, 0xf7, 0xf9])
}

#[test]
fn only_eligible_power_of_two_literals_lose_hardware_division() {
    for operator in ["/", "%"] {
        for divisor in [
            "1",
            "2",
            "128",
            "2147483648",
            "4611686018427387904",
            "-1",
            "-2",
            "-128",
            "-2147483648",
            "-4611686018427387904",
            "-9223372036854775808",
        ] {
            let src =
                format!("pure funcra f(x:integer)->integer {{return x {operator} {divisor};}}");
            let bounded = emit_elf64_bounded_integer_function(&src, 32).unwrap();
            let legacy = emit_elf64_checked_integer_function(&src).unwrap();
            assert!(!has_idiv(&bounded.object), "{src}");
            assert!(has_idiv(&legacy.object), "{src}");
            assert_eq!(
                bounded
                    .failure_spans
                    .iter()
                    .filter(|span| &src[span.start..span.end] == operator)
                    .count(),
                2,
                "retain the work and arithmetic failure IDs for {src}"
            );
        }
        for divisor in ["0", "3", "-3", "-7", "n"] {
            let src = format!(
                "pure funcra f(x:integer,n:integer)->integer {{return x {operator} {divisor};}}"
            );
            assert!(
                has_idiv(
                    &emit_elf64_bounded_integer_function(&src, 32)
                        .unwrap()
                        .object
                ),
                "{src}"
            );
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linked {
    use std::{
        fs,
        path::{Path, PathBuf},
        process::Command,
    };

    const ENTRY: &str = "scarp_bounded_integer_function";

    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn command(command: &mut Command) -> String {
        let out = command.output().unwrap();
        assert!(
            out.status.success(),
            "{command:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }

    fn emit(dir: &Path, src: &str, budget: u32) -> PathBuf {
        let input = dir.join("power.srp");
        let object = dir.join("power.o");
        if object.exists() {
            fs::remove_file(&object).unwrap();
        }
        fs::write(&input, src).unwrap();
        command(
            Command::new(env!("CARGO_BIN_EXE_scarp"))
                .args(["native-object", "--json", "x86_64-none", "bounded"])
                .arg(budget.to_string())
                .arg(input)
                .arg("-o")
                .arg(&object),
        );
        object
    }

    /// Independent magnitude arithmetic reconstructs the signed quotient and
    /// dividend-signed remainder without a biased signed right shift.
    fn reference(dividend: i64, divisor: u64, remainder: bool) -> i64 {
        let magnitude = dividend.unsigned_abs();
        let magnitude = if remainder {
            magnitude % divisor
        } else {
            magnitude / divisor
        };
        let result = i128::from(magnitude);
        i64::try_from(if dividend < 0 { -result } else { result }).unwrap()
    }

    #[test]
    fn real_cli_and_host_link_match_wide_oracle_for_all_powers() {
        let cc = std::env::var_os("SCARP_CC").unwrap_or_else(|| "cc".into());
        if Command::new(&cc).arg("--version").output().is_err() {
            assert!(std::env::var_os("SCARP_REQUIRE_C").is_none());
            return;
        }
        let dir =
            Temp(std::env::temp_dir().join(format!("scarp-native-power-{}", std::process::id())));
        fs::create_dir(&dir.0).unwrap();
        let harness = dir.0.join("power.c");
        let exe = dir.0.join("power");
        fs::write(
            &harness,
            format!(
                "#include <inttypes.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <unistd.h>\n\
                 struct result {{ int64_t value; uint32_t status, span; }};\n\
                 extern struct result {ENTRY}(int64_t, int64_t);\n\
                 int main(int argc, char **argv) {{\n\
                   alarm(5);\n\
                   for (int i=1;i+1<argc;i+=2) {{\n\
                     struct result r={ENTRY}(strtoll(argv[i],0,10),strtoll(argv[i+1],0,10));\n\
                     printf(\"%\" PRId64 \" %\" PRIu32 \" %\" PRIu32 \"\\n\",r.value,r.status,r.span);\n\
                   }}\n\
                   return 0;\n\
                 }}\n"
            ),
        )
        .unwrap();
        let link = |object: &Path| {
            command(
                Command::new(&cc)
                    .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
                    .arg(&harness)
                    .arg(object)
                    .arg("-o")
                    .arg(&exe),
            );
        };

        for start in (0..63).step_by(7) {
            let stop = (start + 7).min(63);
            let mut source = "pure funcra f(x:integer,mode:integer)->integer {\n".to_owned();
            let mut cases = Vec::new();
            for shift in start..stop {
                let divisor = 1_i64 << shift;
                let mut values = vec![
                    i64::MIN,
                    i64::MIN + 1,
                    i64::MAX - 1,
                    i64::MAX,
                    0,
                    1,
                    -1,
                    -divisor,
                    1 - divisor,
                    -divisor - 1,
                    divisor,
                    divisor + 1,
                    divisor - 1,
                ];
                let mut seed = 0x43d7_90c0_8f81_f228_u64 ^ u64::try_from(shift).unwrap();
                for _ in 0..12 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    values.push(seed as i64);
                }
                for (rem, symbol) in [(false, "/"), (true, "%")] {
                    let mode = shift * 2 + i32::from(rem);
                    source.push_str(&format!(
                        "if mode == {mode} {{ return x {symbol} {divisor}; }}\n"
                    ));
                    cases.extend(values.iter().map(|&value| (value, mode, divisor, rem)));
                }
            }
            source.push_str("return 0;\n}");
            let object = emit(&dir.0, &source, 2048);
            assert!(!super::has_idiv(&fs::read(&object).unwrap()));
            link(&object);
            let outputs = command(
                Command::new(&exe).args(
                    cases
                        .iter()
                        .flat_map(|(value, mode, _, _)| [value.to_string(), mode.to_string()]),
                ),
            );
            assert_eq!(outputs.lines().count(), cases.len());
            for (line, (value, mode, divisor, remainder)) in outputs.lines().zip(cases) {
                let expected = reference(value, divisor as u64, remainder);
                assert_eq!(
                    line,
                    format!("{expected} 0 0"),
                    "{value}, mode={mode}, divisor={divisor}"
                );
                if matches!(value, i64::MIN | -1 | i64::MAX) {
                    let mut interpreted = Vec::new();
                    scarp::run(
                        &format!("{source}\nprint(f({value},{mode}));"),
                        &mut interpreted,
                    )
                    .unwrap();
                    assert_eq!(interpreted, format!("{expected}\n").as_bytes());
                }
            }
        }
    }
}
