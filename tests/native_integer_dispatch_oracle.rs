// SPDX-License-Identifier: Apache-2.0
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
use scarp::{
    diagnostics::DiagnosticKind,
    native_object::{CHECKED_KERNEL_DIVISION_BY_ZERO, CHECKED_KERNEL_WORK_LIMIT},
    ExecutionLimits, RunError,
};
use std::{fs, path::PathBuf, process::Command};

const ANSWERS: [i64; 4] = [48, 56, 68, 74];
const FUEL_EXHAUSTED: i32 = 128 + CHECKED_KERNEL_WORK_LIMIT as i32;

struct Images(PathBuf);

impl Images {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "scarp-integer-dispatch-{}-{label}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn execute(&self, source: &str, budget: u32) -> i32 {
        let image = emit(source, budget, 8192).expect("compile native fixture");
        let exe = self.0.join("dispatch.exe");
        write(&exe, &image.image).expect("publish temporary image");
        let mut retries = 5;
        let status = loop {
            match Command::new(&exe).status() {
                Ok(status) => break status,
                Err(error)
                    if cfg!(target_os = "linux")
                        && error.raw_os_error() == Some(26)
                        && retries > 0 =>
                {
                    retries -= 1;
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(error) => panic!("run generated image: {error}"),
            }
        };
        fs::remove_file(exe).expect("discard generated image");
        status.code().expect("native image exited normally")
    }
}

impl Drop for Images {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn source(keys: [i64; 3], raw: i64, subject_divisor: i64, divisors: [i64; 4]) -> String {
    let [a, b, c] = keys;
    let [da, db, dc, df] = divisors;
    let [ra, rb, rc, rf] = ANSWERS;
    format!(
        "pure funcra select(raw: integer, denom: integer, a: integer,
                            b: integer, c: integer, d: integer) -> integer {{
            match on (raw / denom) {{
                case {a} {{ return {ra} / a; }}
                case {b} {{ return {rb} / b; }}
                case {c} {{ return {rc} / c; }}
                case _ {{ return {rf} / d; }}
            }}
        }}
        pure funcra main() -> integer {{
            return select({raw}, {subject_divisor}, {da}, {db}, {dc}, {df});
        }}"
    )
}

fn first_key(keys: [i64; 3], value: i64) -> usize {
    keys.iter().position(|key| *key == value).unwrap_or(3)
}

fn interpreter(source: &str, budget: u32) -> Result<i32, DiagnosticKind> {
    let mut output = Vec::new();
    match scarp::run_with_limits(
        &format!("{source}\nprint(main());"),
        &mut output,
        ExecutionLimits {
            max_steps: u64::from(budget),
            ..ExecutionLimits::default()
        },
    ) {
        Ok(()) => Ok(std::str::from_utf8(&output)
            .unwrap()
            .trim()
            .parse()
            .unwrap()),
        Err(RunError::Diagnostic(error)) => {
            assert!(output.is_empty());
            Err(error.kind)
        }
        Err(error) => panic!("unexpected interpreter error: {error}"),
    }
}

#[test]
fn full_width_aliases_select_only_the_authored_body() {
    let images = Images::new("aliases");
    // Deliberately place 32-bit aliases and 8-bit signed aliases ahead of
    // their targets, then rotate order. All untaken bodies divide by zero.
    for (keys, queries) in [
        (
            [1, 4_294_967_297, -4_294_967_295],
            [1, 4_294_967_297, -4_294_967_295, 8_589_934_593],
        ),
        ([-1, 255, i64::MAX], [-1, 255, i64::MAX, 511]),
        (
            [0, i64::MIN, i64::MAX],
            [0, i64::MIN, i64::MAX, i64::MIN + 1],
        ),
    ] {
        for shift in 0..keys.len() {
            let mut ordered = keys;
            ordered.rotate_left(shift);
            for query in queries {
                let arm = first_key(ordered, query);
                let mut divisors = [0; 4];
                divisors[arm] = 2;
                let fixture = source(ordered, query, 1, divisors);
                let answer = (ANSWERS[arm] / 2) as i32;
                assert_eq!(interpreter(&fixture, 100), Ok(answer));
                assert_eq!(
                    images.execute(&fixture, 100),
                    answer,
                    "{ordered:?}: {query}"
                );
            }
        }
    }

    // One subject fault and one chosen-body fault, with an otherwise-usable
    // fallback, so either accidental fallback would return a normal result.
    for fixture in [
        source([1, 2, 3], 2, 0, [2; 4]),
        source([1, 2, 3], 2, 1, [2, 0, 2, 2]),
    ] {
        assert_eq!(
            interpreter(&fixture, 100),
            Err(DiagnosticKind::DivisionByZero)
        );
        assert_eq!(
            images.execute(&fixture, 100),
            128 + CHECKED_KERNEL_DIVISION_BY_ZERO as i32
        );
    }
}

#[test]
fn every_tried_key_costs_one_work_unit_regardless_of_its_encoding() {
    let images = Images::new("fuel");
    for keys in [
        [-128, 0, 127],
        [-129, 128, 65_536],
        [i64::MIN, 4_294_967_296, i64::MAX],
    ] {
        for (query, additional) in [(keys[1], 1), (keys[2], 2), (17, 2)] {
            // Keep the subject/arguments identical in the reference. In
            // particular, a signed source expression may itself cost more.
            let mut first_keys = keys;
            if let Some(position) = keys.iter().position(|&key| key == query) {
                first_keys.swap(0, position);
            } else {
                first_keys[0] = query;
            }
            let first = source(first_keys, query, 1, [2; 4]);
            let base = first_success(|budget| images.execute(&first, budget) != FUEL_EXHAUSTED);
            let interpreter_base = first_success(|budget| interpreter(&first, budget).is_ok());
            assert_eq!(images.execute(&first, base), 24);
            assert_eq!(interpreter(&first, interpreter_base), Ok(24));

            let fixture = source(keys, query, 1, [2; 4]);
            let arm = first_key(keys, query);
            let answer = (ANSWERS[arm] / 2) as i32;
            assert_eq!(
                images.execute(&fixture, base + additional - 1),
                FUEL_EXHAUSTED,
                "native just-below threshold: keys={keys:?}, query={query}"
            );
            assert_eq!(images.execute(&fixture, base + additional), answer);
            // The interpreter harness adds an outer print; compare relative
            // comparison charges separately rather than conflating ABI costs.
            assert_eq!(
                interpreter(&fixture, interpreter_base + additional - 1),
                Err(DiagnosticKind::ExecutionLimit),
                "interpreter just-below threshold: keys={keys:?}, query={query}"
            );
            assert_eq!(
                interpreter(&fixture, interpreter_base + additional),
                Ok(answer)
            );
        }
    }
}

fn first_success(mut succeeds: impl FnMut(u32) -> bool) -> u32 {
    let (mut low, mut high) = (1, 64);
    assert!(succeeds(high), "fixture must complete at the probe ceiling");
    while low < high {
        let middle = low + (high - low) / 2;
        if succeeds(middle) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    assert!(low > 1 && !succeeds(low - 1));
    low
}

#[test]
fn duplicate_negative_key_reports_both_exact_byte_spans() {
    let source = "// भूगोल Ω\npure funcra main() -> integer {\n\
                  match on 0 { case -128 { return 1; }\n\
                  case -128 { return 2; } case _ { return 3; } } }";
    let offsets: Vec<_> = source
        .match_indices("-128")
        .map(|(offset, _)| offset)
        .collect();
    let Err(frontend) = scarp::compile(source) else {
        panic!("frontend accepted a duplicate integer key");
    };
    let Err(native) = emit(source, 64, 8192) else {
        panic!("native frontend accepted a duplicate integer key");
    };
    for diagnostic in [frontend, native] {
        assert_eq!(diagnostic.kind, DiagnosticKind::MatchCoverage);
        assert_eq!(
            (diagnostic.span.start, diagnostic.span.end),
            (offsets[1], offsets[1] + 4)
        );
        assert_eq!(diagnostic.related.len(), 1);
        let first = diagnostic.related[0].span;
        assert_eq!((first.start, first.end), (offsets[0], offsets[0] + 4));
    }
}
