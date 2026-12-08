use scarp::{diagnostics::DiagnosticKind as Kind, ExecutionOptions, RunError};

const ODD: &str = "1000000000000000000000000000000000000000000000000000000000000000000000007";
const EVEN: &str = "1000000000000000000000000000000000000000000000000000000000000000000000008";

fn source(a: &str, m: &str) -> String {
    format!("print(\"queued\"); print(bigint_mod_inverse(bigint(\"{a}\"),bigint(\"{m}\")));")
}

fn bounded(a: &str, m: &str, bytes: usize) -> Result<String, Kind> {
    let mut actual = Vec::new();
    let opts = ExecutionOptions {
        max_bigint_digits: 73,
        max_bigint_bytes: bytes,
        ..Default::default()
    };
    let source = source(a, m);
    match scarp::run_with_options(&source, &mut actual, opts) {
        Ok(_) => Ok(String::from_utf8(actual).unwrap()),
        Err(RunError::Diagnostic(error)) => {
            assert_eq!(scarp::check_with_options(&source, opts).unwrap_err(), error);
            assert!(actual.is_empty());
            Err(error.kind)
        }
        Err(other) => panic!("expected a diagnostic, got {other:?}"),
    }
}

#[test]
fn unit_inverse_aliases_its_parsed_limb_at_exact_budget() {
    assert_eq!(bounded("1", ODD, 40), Ok("queued\n1\n".into()));
    assert_eq!(bounded("1", ODD, 39), Err(Kind::BigIntLimit));
}

#[test]
fn gcd_one_needs_no_terminal_quotient_or_zero_row_coefficients() {
    assert_eq!(
        bounded("2", ODD, 188),
        Ok(format!("queued\n5{}4\n", "0".repeat(70)))
    );
    assert_eq!(bounded("2", ODD, 187), Err(Kind::BigIntLimit));
    assert_eq!(
        bounded("-2", ODD, 288),
        Ok(format!("queued\n5{}3\n", "0".repeat(70)))
    );
}

#[test]
fn terminal_nonunit_stays_a_domain_failure_with_atomic_stdout() {
    // The forward quotient divides the modulus, so the old algorithm
    // could spend scratch materializing a coefficient it never returns.
    assert_eq!(bounded("2", EVEN, 150), Err(Kind::NumericDomain));
    assert_eq!(bounded("0", ODD, 36), Err(Kind::NumericDomain));
}
