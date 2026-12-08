use scarp::{
    diagnostics::{Diagnostic, DiagnosticKind},
    ExecutionLimits, ExecutionOptions, RunError,
};

fn run(source: &str, options: ExecutionOptions) -> String {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap();
    assert!(err.is_empty());
    String::from_utf8(out).unwrap()
}

fn reject(source: &str, options: ExecutionOptions, kind: DiagnosticKind) -> Diagnostic {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let RunError::Diagnostic(error) =
        scarp::run_with_io_and_options(source, &mut out, &mut err, options).unwrap_err()
    else {
        panic!("expected an atomic diagnostic");
    };
    assert_eq!(error.kind, kind, "{error:?}");
    assert!(out.is_empty() && err.is_empty());
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err(),
        error
    );
    error
}

#[test]
fn small_residues_match_an_independent_exact_factorial_oracle() {
    let mut source = String::new();
    let mut expected = String::new();
    let mut exact = 1_u128;
    for n in 0..=32 {
        exact *= n.max(1);
        for m in [1, 2, 4, 9, 17, 91, 97, 256, 999] {
            source.push_str(&format!(
                "print(bigint_factorial_mod({n},bigint(\"{m}\")));\n"
            ));
            expected.push_str(&format!("{}\n", exact % m));
        }
    }
    assert_eq!(run(&source, ExecutionOptions::default()), expected);
}

#[test]
fn word_residues_do_not_need_bigint_product_or_full_factorial_space() {
    let source = r#"print(bigint_factorial_mod(500,bigint("18446744073709551557")));"#;
    let options = ExecutionOptions {
        max_bigint_digits: 20,
        max_bigint_bytes: 24, // just 3 limbs for each of the input and output
        ..ExecutionOptions::default()
    };
    assert_eq!(run(source, options), "10722218035488231112\n");
    reject(
        source,
        ExecutionOptions {
            max_bigint_bytes: 23,
            ..options
        },
        DiagnosticKind::BigIntLimit,
    );
}

#[test]
fn wide_modulus_residues_still_obey_the_tight_input_digit_cap() {
    let source = r#"
        pure funcra factorial_mod(n:integer,m:bigint)->bigint {
            return bigint_factorial_mod(n,m);
        }
        print(factorial_mod(350,bigint("10000000000000000000000000000000000000087")));
    "#;
    assert_eq!(
        run(
            source,
            ExecutionOptions {
                max_bigint_digits: 41,
                ..ExecutionOptions::default()
            }
        ),
        "8268722155890079184122844017140431761167\n"
    );
}

#[test]
fn modulus_one_and_known_zero_products_short_circuit_huge_ranges() {
    let src = r#"
        print(bigint_factorial_mod(0,bigint("1")));
        print(bigint_factorial_mod(9223372036854775807,bigint("9223372036854775807")));
        print(bigint_factorial_mod(50,bigint("72")));
    "#;
    let options = ExecutionOptions {
        limits: ExecutionLimits {
            max_steps: 128,
            ..ExecutionLimits::default()
        },
        ..ExecutionOptions::default()
    };
    assert_eq!(run(src, options), "0\n0\n0\n");
}

#[test]
fn domains_and_work_limits_fail_with_precise_atomic_diagnostics() {
    for (source, fragment) in [
        (
            r#"print("pending"); print(bigint_factorial_mod(-1,bigint("1")));"#,
            "-1",
        ),
        (
            r#"print("pending"); print(bigint_factorial_mod(0,bigint("0")));"#,
            r#"bigint("0")"#,
        ),
        (
            r#"print("pending"); print(bigint_factorial_mod(1,bigint("-99")));"#,
            r#"bigint("-99")"#,
        ),
    ] {
        let error = reject(
            source,
            ExecutionOptions::default(),
            DiagnosticKind::NumericDomain,
        );
        assert_eq!(&source[error.span.start..error.span.end], fragment);
    }
    reject(
        r#"print("pending"); print(bigint_factorial_mod(1000,bigint("65521")));"#,
        ExecutionOptions {
            limits: ExecutionLimits {
                max_steps: 80,
                ..ExecutionLimits::default()
            },
            ..ExecutionOptions::default()
        },
        DiagnosticKind::ExecutionLimit,
    );
}

#[test]
fn wide_factorial_allocates_just_two_reusable_residue_buffers() {
    let source =
        r#"print(bigint_factorial_mod(350,bigint("10000000000000000000000000000000000000087")));"#;
    let options = ExecutionOptions {
        max_bigint_digits: 41,
        // One five-limb modulus and two five-limb working buffers,
        // irrespective of the number of factors or modular reductions.
        max_bigint_bytes: 60,
        ..ExecutionOptions::default()
    };
    assert_eq!(
        run(source, options),
        "8268722155890079184122844017140431761167\n"
    );
    reject(
        source,
        ExecutionOptions {
            max_bigint_bytes: 59,
            ..options
        },
        DiagnosticKind::BigIntLimit,
    );
}

#[test]
fn oversized_modulus_does_not_force_oversized_scratch_for_small_factorial() {
    let modulus = format!("1{}7", "0".repeat(160));
    let source = format!("print(bigint_factorial_mod(5,bigint(\"{modulus}\")));");
    // Room for the input and the single-limb 120; no room for even one
    // modulus-width working buffer. The factorial bound avoids it.
    assert_eq!(
        run(
            &source,
            ExecutionOptions {
                max_bigint_digits: 162,
                max_bigint_bytes: 76,
                ..ExecutionOptions::default()
            }
        ),
        "120\n"
    );
}
