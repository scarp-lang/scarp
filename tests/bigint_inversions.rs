use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

fn calculate(n: usize) -> Vec<u128> {
    let mut coefficients = vec![1u128];
    for factor in 1..=n {
        let mut next = vec![0; coefficients.len() + factor - 1];
        for (exponent, &coefficient) in coefficients.iter().enumerate() {
            for degree in 0..factor {
                next[exponent + degree] += coefficient;
            }
        }
        coefficients = next;
    }
    coefficients
}

fn exec(program: &str, options: ExecutionOptions) -> Result<String, (RunError, Vec<u8>)> {
    let mut out = Vec::new();
    scarp::run_with_options(program, &mut out, options).map_err(|err| (err, out.clone()))?;
    Ok(String::from_utf8(out).unwrap())
}

#[test]
fn inversion_counts_are_exact_pure_and_symmetric() {
    let mut program = String::from(
        "pure funcra inversion(n:integer,k:integer)->bigint { return bigint_inversion_count(n,k); }",
    );
    let mut expected = Vec::new();
    for n in 0..=11 {
        for (k, count) in calculate(n).into_iter().chain([0]).enumerate() {
            program.push_str(&format!(" print(inversion({n},{k}));"));
            expected.push(count.to_string());
        }
    }
    assert_eq!(
        exec(&program, ExecutionOptions::default())
            .unwrap()
            .lines()
            .collect::<Vec<_>>(),
        expected,
    );
}

#[test]
fn complementary_and_tight_digit_limits_need_no_wider_transient_coefficient() {
    for (n, k) in [(18, 27), (26, 7), (35, 312)] {
        let distribution = calculate(n);
        let expected = distribution[k].to_string();
        assert_eq!(
            exec(
                &format!("print(bigint_inversion_count({n},{k})); print(bigint_inversion_count({n},{}));",
                         distribution.len()-1-k),
                ExecutionOptions { max_bigint_digits: expected.len(), ..ExecutionOptions::default() },
            ).unwrap(),
            format!("{expected}\n{expected}\n"),
        );
        let (error, output) = exec(
            &format!("print(99); print(bigint_inversion_count({n},{k}));"),
            ExecutionOptions {
                max_bigint_digits: expected.len() - 1,
                ..ExecutionOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(error, RunError::Diagnostic(d) if d.kind == Kind::BigIntLimit));
        assert!(output.is_empty());
    }
}

#[test]
fn negative_arguments_select_their_own_source_sites() {
    for (call, fragment) in [
        ("bigint_inversion_count(-3,1)", "-3"),
        ("bigint_inversion_count(3,-1)", "-1"),
    ] {
        let program = format!("print(99); print({call});");
        let (error, output) = exec(&program, ExecutionOptions::default()).unwrap_err();
        let RunError::Diagnostic(d) = error else {
            panic!("{error:?}")
        };
        assert_eq!(d.kind, Kind::NumericDomain);
        assert_eq!(&program[d.span.start..d.span.end], fragment);
        assert!(output.is_empty());
    }
}

#[test]
fn row_limits_and_shortcuts_are_separate() {
    let mut low_work = ExecutionOptions::default();
    low_work.limits.max_steps = 100;
    for (source, options, kind) in [
        (
            "print(bigint_inversion_count(9223372036854775807,2));",
            low_work,
            Kind::ExecutionLimit,
        ),
        (
            "print(bigint_inversion_count(20,5));",
            ExecutionOptions {
                max_vector_bytes: 32,
                ..ExecutionOptions::default()
            },
            Kind::VectorBudget,
        ),
        (
            "print(bigint_inversion_count(20,8));",
            ExecutionOptions {
                max_bigint_bytes: 8,
                ..ExecutionOptions::default()
            },
            Kind::BigIntLimit,
        ),
    ] {
        let (error, output) = exec(source, options).unwrap_err();
        assert!(
            matches!(error, RunError::Diagnostic(d) if d.kind == kind),
            "{source}"
        );
        assert!(output.is_empty());
    }
    assert_eq!(
        exec(
            "print(bigint_inversion_count(9223372036854775807,1)); print(bigint_inversion_count(0,1));",
            ExecutionOptions::default(),
        ).unwrap(),
        "9223372036854775806\n0\n",
    );
}
