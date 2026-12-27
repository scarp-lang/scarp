// Deterministic, bounded source generation; never executes generated programs.
#[rustfmt::skip]
const TOKENS: &[&str] = &[
    "bind ", "var ", "print", "x", "y", "0", "1", "-", "+", "*", "/", "=", ";", "(", ")", "{",
    "}", "[", "]", ",", ":", "true", "false", "\"text\"", "\"", "नमस्ते", "\n", "// comment\n",
];

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn bounded_generated_inputs_do_not_panic() {
    for seed in [1_u64, 0x9e37_79b9_7f4a_7c15, 0x1234_5678_9abc_def0] {
        let mut state = seed;
        for case in 0..1000 {
            let mut source = String::new();
            for _ in 0..(1 + next(&mut state) % 32) {
                source.push_str(TOKENS[(next(&mut state) % TOKENS.len() as u64) as usize]);
                source.push(' ');
            }
            eprintln!("seed={seed:#x} case={case} source={source:?}");
            let parsed = scarp::parse(&source).is_ok();
            let compiled = scarp::compile(&source).is_ok();
            assert!(!compiled || parsed, "compiled source did not parse");
        }
    }
}

#[test]
fn generated_arithmetic_has_known_results() {
    let mut state = 17;
    for _ in 0..256 {
        let a = next(&mut state) % 100;
        let b = next(&mut state) % 100;
        let c = next(&mut state) % 100;
        let source = format!("print({a} + {b} * {c});");
        let mut output = Vec::new();
        scarp::run(&source, &mut output).unwrap_or_else(|err| panic!("{source}: {err}"));
        assert_eq!(output, format!("{}\n", a + b * c).as_bytes(), "{source}");
    }
}
