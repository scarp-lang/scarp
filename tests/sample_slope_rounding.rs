use scarp::diagnostics::DiagnosticKind as Kind;
use scarp::numeric::{self, Builtin};
use scarp::value::{NumericVector, Value};

fn inputs(width: f64, reverse: bool) -> [Value; 2] {
    let direction = if reverse { -1.0 } else { 1.0 };
    let vector = |cells: [f64; 2]| Value::Vector(NumericVector::new(&cells).unwrap());
    [
        vector([0.0, width]),
        vector([
            -1.6914137992718313e308 * direction,
            1.6660561799980657e308 * direction,
        ]),
    ]
}

#[test]
fn separately_divided_ordinates_can_overflow_before_a_finite_secant() {
    let width: f64 = 1.8676546703990409;
    let lower = f64::from_bits(width.to_bits() - 1);
    let higher = f64::from_bits(width.to_bits() + 1);
    for reverse in [false, true] {
        let sign = if reverse { -1.0 } else { 1.0 };
        let run = |w, steps| {
            numeric::evaluate_with_vector_limit(
                Builtin::SampleSlopes,
                &inputs(w, reverse),
                steps,
                8,
            )
        };
        let output = run(width, 20).unwrap();
        assert_eq!(
            output.as_vector().unwrap().as_slice()[0].get(),
            sign * f64::MAX
        );
        assert_eq!(run(width, 19).unwrap_err().kind, Kind::ExecutionLimit);
        assert_eq!(run(lower, 20).unwrap_err().kind, Kind::NonFiniteNumber);
        // The finite divide-first path retains its published rounding and work.
        let ordinary = run(higher, 4).unwrap();
        assert_eq!(
            ordinary.as_vector().unwrap().as_slice()[0].get(),
            sign * f64::MAX
        );
    }
}

#[test]
fn rescued_slope_is_visible_with_the_source_cli_contract() {
    let program = r#"
        bind x = [0.0, 1.8676546703990409];
        bind y = [-1.6914137992718313e308, 1.6660561799980657e308];
        print(sample_slopes(x, y));
    "#;
    let mut output = Vec::new();
    scarp::run(program, &mut output).unwrap();
    assert_eq!(output, b"[1.7976931348623157e308]\n");
}
