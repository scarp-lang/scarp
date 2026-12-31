//! Numerical regression coverage for once-rounded dyadic products.
use scarp::{
    diagnostics::DiagnosticKind,
    numeric::{self, Builtin},
    value::{FiniteFloat, NumericVector, Value},
    ExecutionOptions, RunError,
};

fn vector(values: &[f64]) -> Value {
    Value::Vector(NumericVector::new(values).unwrap())
}

fn quantile(pair: [f64; 2], fraction: f64) -> f64 {
    numeric::evaluate(
        Builtin::Quantile,
        &[
            vector(&pair),
            Value::Float(FiniteFloat::new(fraction).unwrap()),
        ],
        u64::MAX,
    )
    .unwrap()
    .as_float()
    .unwrap()
}

fn sampled(
    function: Builtin,
    coordinates: &[f64],
    readings: &[f64],
) -> Result<Value, scarp::diagnostics::Diagnostic> {
    numeric::evaluate(function, &[vector(coordinates), vector(readings)], u64::MAX)
}

fn area(width: f64, readings: [f64; 2]) -> Result<f64, scarp::diagnostics::Diagnostic> {
    sampled(Builtin::SampleArea, &[0.0, width], &readings).map(|v| v.as_float().unwrap())
}

fn last_prefix(width: f64, readings: [f64; 2]) -> Result<f64, scarp::diagnostics::Diagnostic> {
    sampled(Builtin::SampleCumulativeArea, &[0.0, width], &readings)
        .map(|v| v.as_vector().unwrap().as_slice()[1].get())
}

// Independent small-integer oracle. The mathematical values are integer
// multiples of 2^-1074 divided by a small power of two, so no floating-point
// operation is needed to perform the final nearest-even rounding.
fn rounded_units(numerator: i64, denominator: u64, signed_zero: bool) -> u64 {
    let magnitude = numerator.unsigned_abs();
    let q = magnitude / denominator;
    let r = magnitude % denominator;
    let rounded = q + u64::from(2 * r > denominator || (2 * r == denominator && q % 2 != 0));
    let sign = numerator < 0 && (signed_zero || rounded != 0);
    (u64::from(sign) << 63) | rounded
}

#[test]
fn non_midpoint_subnormal_quantiles_round_once_for_both_signs() {
    let unit = f64::from_bits(1);
    for left in -16..=16_i64 {
        for right in left..=16_i64 {
            for numerator in 1..16_i64 {
                let expected = rounded_units(left * (16 - numerator) + right * numerator, 16, true);
                let pair = [left as f64 * unit, right as f64 * unit];
                let fraction = numerator as f64 / 16.0;
                assert_eq!(
                    quantile(pair, fraction).to_bits(),
                    expected,
                    "[{left},{right}], fraction={numerator}/16"
                );
                assert_eq!(
                    quantile([pair[1], pair[0]], fraction).to_bits(),
                    expected,
                    "input order must not affect the selected ranks"
                );
            }
        }
    }
}

#[test]
fn trapezoid_subnormal_products_match_small_integer_oracle() {
    let unit = f64::from_bits(1);
    for k in 1..=16_i64 {
        for left in -8..=8_i64 {
            for right in -8..=8_i64 {
                let width = k as f64 / 8.0;
                let readings = [left as f64 * unit, right as f64 * unit];
                let expected = rounded_units(k * (left + right), 16, false);
                // The scalar and prefix compensated reductions canonicalize
                // a zero-valued area. Nonzero subnormal signs are retained.
                assert_eq!(
                    area(width, readings).unwrap().to_bits(),
                    expected,
                    "width={k}/8, left={left}, right={right}"
                );
                assert_eq!(
                    last_prefix(width, readings).unwrap().to_bits(),
                    expected,
                    "cumulative area must use identical rounding"
                );
            }
        }
    }
}

#[test]
fn quantile_exact_reference_vectors_cover_cancellation_and_exponent_edges() {
    // Expected bits independently obtained by evaluating the two binary64
    // endpoints and fraction as exact rational numbers, then rounding once.
    // (lower bits, upper bits, fraction bits, expected bits)
    let fixtures = [
        (
            0x8000000000000001,
            0x0000000000000002,
            0x3fd0000000000000,
            0x8000000000000000,
        ),
        (
            0x8000000000000002,
            0x0000000000000001,
            0x3fe8000000000000,
            0x0000000000000000,
        ),
        (
            0xbff0000000000000,
            0x3c90000000000000,
            0x3fefffffffffffff,
            0xbc90000000000000,
        ),
        (
            0xffefffffffffffff,
            0x7fefffffffffffff,
            0x3fd0000000000000,
            0xffdfffffffffffff,
        ),
        (
            0xffefffffffffffff,
            0x7fefffffffffffff,
            0x3fe0000000000001,
            0x7cafffffffffffff,
        ),
        (
            0xffefffffffffffff,
            0x7fefffffffffffff,
            0x3fdfffffffffffff,
            0xfc9fffffffffffff,
        ),
        (
            0xffefffffffffffff,
            0x7fefffffffffffff,
            0x0000000000000001,
            0xffefffffffffffff,
        ),
        (
            0xffefffffffffffff,
            0x0000000000000001,
            0x3fefffffffffffff,
            0xfc9fffffffffffff,
        ),
        (
            0x0000000000000001,
            0x7fefffffffffffff,
            0x0000000000000001,
            0x3ccfffffffffffff,
        ),
        (
            0xbff0000000000000,
            0x3ff0000000000000,
            0x3fe0000000000000,
            0x0000000000000000,
        ),
        (
            0x8000000000000001,
            0x0000000000000000,
            0x3fe8000000000000,
            0x8000000000000000,
        ),
        (
            0x8000000000000002,
            0x0000000000000003,
            0x3fc0000000000000,
            0x8000000000000001,
        ),
        (
            0x000fffffffffffff,
            0x0010000000000001,
            0x3fd0000000000000,
            0x0010000000000000,
        ),
        (
            0x8010000000000001,
            0x000fffffffffffff,
            0x3fe8000000000000,
            0x0007ffffffffffff,
        ),
        (
            0xffefffffffffffff,
            0xffeffffffffffffe,
            0x3fe8000000000000,
            0xffeffffffffffffe,
        ),
        (
            0x0000000000000000,
            0x0000000000000001,
            0x3fe0000000000000,
            0x0000000000000000,
        ),
    ];
    for (left, right, fraction, expected) in fixtures {
        let pair = [f64::from_bits(left), f64::from_bits(right)];
        let result = quantile(pair, f64::from_bits(fraction));
        assert_eq!(
            result.to_bits(),
            expected,
            "lower={left:016x}, upper={right:016x}, fraction={fraction:016x}"
        );
    }
}

#[test]
fn sampled_areas_distinguish_true_overflow_from_double_rounding() {
    // Exact rational evaluations of width*(left+right)/2. In the final
    // two cases, the older rounded-sum algorithm returned the *opposite*
    // finite/overflow classification from the exactly rounded result.
    let fixtures = [
        (
            0x4008000000000000,
            0x3ff0000000000000,
            0x3ca0000000000000,
            0x3ff8000000000001,
        ),
        (
            0x4008000000000000,
            0xbff0000000000000,
            0xbca0000000000000,
            0xbff8000000000001,
        ),
        (
            0x0000000000000001,
            0x3ff0000000000000,
            0x3ca0000000000000,
            0x0000000000000001,
        ),
        (
            0x0000000000000001,
            0xbff0000000000000,
            0xbca0000000000000,
            0x8000000000000001,
        ),
        (
            0x0000000000000003,
            0x7fefffffffffffff,
            0x0000000000000000,
            0x3cd7ffffffffffff,
        ),
        (
            0x3fe8000000000000,
            0x7fefffffffffffff,
            0x7fefffffffffffff,
            0x7fe7ffffffffffff,
        ),
        (
            0x7fe1ccf385ebc8a0,
            0x0000000000000001,
            0x0000000000000002,
            0x3ccab36d48e1acf0,
        ),
        (
            0x7fe1ccf385ebc8a0,
            0xffefffffffffffff,
            0x7fefffffffffffff,
            0x0000000000000000,
        ),
        (
            0x3fe0000000000000,
            0x7fefffffffffffff,
            0x7fefffffffffffff,
            0x7fdfffffffffffff,
        ),
        (
            0x3ff0000000000001,
            0x7fefffffffffffff,
            0xfc90000000000000,
            0x7fe0000000000000,
        ),
        (
            0x3fefffffffffffff,
            0x7fefffffffffffff,
            0x7c90000000000000,
            0x7fdfffffffffffff,
        ),
        (
            0x000fffffffffffff,
            0x3ff0000000000000,
            0x3ca0000000000000,
            0x0008000000000000,
        ),
        (
            0x3fffffffffffffff,
            0x7fefffffffffffff,
            0x7fefffffffffffff,
            0x7ff0000000000000,
        ),
        (
            0x3ffc816a92908746,
            0x7feffffffff953a6,
            0x7fbf61ffd25162e9,
            0x7fefffffffffffff,
        ),
        (
            0x3ff0a20fbef11419,
            0x7feffffffff5d4e8,
            0x7fed906d1951471d,
            0x7ff0000000000000,
        ),
    ];
    for (width, left, right, expected) in fixtures {
        let w = f64::from_bits(width);
        let y = [f64::from_bits(left), f64::from_bits(right)];
        for result in [area(w, y), last_prefix(w, y), area(w, [y[1], y[0]])] {
            if f64::from_bits(expected).is_infinite() {
                assert_eq!(result.unwrap_err().kind, DiagnosticKind::NonFiniteNumber);
            } else {
                assert_eq!(
                    result.unwrap().to_bits(),
                    expected,
                    "width={width:016x}, left={left:016x}, right={right:016x}"
                );
            }
        }
    }
}

#[test]
fn source_numerical_builtins_keep_visible_slices_and_exact_single_round() {
    let source = r#"
bind values = [99.0, -5e-324, 1e-323, 99.0];
print(quantile(window(values,1,2),0.25) == 0.0);
print(quantile(window(values,1,2),0.25) < 0.0);
print(sample_area([0.0,3.0],[1.0,1.1102230246251565e-16]) > 1.5);
print(sample_area([0.0,5e-324],[1.0,1.1102230246251565e-16]) == 5e-324);
print(sum(sample_cumulative_area([0.0,5e-324],[1.0,1.1102230246251565e-16])) == 5e-324);
print(quantile(values,0.0) == -5e-324);
"#;
    scarp::check(source).unwrap();
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "true\nfalse\ntrue\ntrue\ntrue\ntrue\n"
    );
}

#[test]
fn exact_area_overflow_preserves_atomic_source_diagnostic() {
    let source = r#"print("before"); print(sample_area([0.0,1.9999999999999998],[1.7976931348623157e308,1.7976931348623157e308]));"#;
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let error = scarp::run_with_io_and_options(
        source,
        &mut stdout,
        &mut stderr,
        ExecutionOptions::default(),
    )
    .unwrap_err();
    let RunError::Diagnostic(diagnostic) = error else {
        panic!("expected a checked numerical diagnostic");
    };
    assert_eq!(diagnostic.kind, DiagnosticKind::NonFiniteNumber);
    assert!(stdout.is_empty() && stderr.is_empty());
}
