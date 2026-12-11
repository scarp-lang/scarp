use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{avg_pool1d, avg_pool2d, TensorLimits},
    value::{NumericTensor, MAX_VECTOR_LENGTH},
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 10_000_000,
    max_vector_bytes: 1_000_000,
};

fn tensor(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn single(result: NumericTensor) -> u64 {
    assert_eq!(result.len(), 1);
    result.cells()[0].get().to_bits()
}

#[test]
fn finite_maxima_are_not_rejected_and_padding_keeps_the_full_denominator() {
    for maximum in [f64::MAX, -f64::MAX] {
        let input = tensor(&[maximum; 2], &[2]);
        let scalar = avg_pool1d(&input, 2, 1, 0, 0, LIMITS).unwrap();
        assert_eq!(single(scalar), maximum.to_bits());

        let padded = avg_pool1d(&input, 4, 1, 1, 1, LIMITS).unwrap();
        assert_eq!(single(padded), (maximum * 0.5).to_bits());

        let input = tensor(&[maximum; 2], &[1, 2]);
        let padded = avg_pool2d(&input, 2, 2, 1, 1, 1, 0, 0, 0, LIMITS).unwrap();
        assert_eq!(single(padded), (maximum * 0.5).to_bits());
    }
}

#[test]
fn cancelling_wide_terms_preserve_subnormal_ties_and_sticky_remainders() {
    let wide = [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX];
    for negative in [false, true] {
        let sign = if negative { 1_u64 << 63 } else { 0 };
        for numerator in [1, 2, 3, 5, 6, 10, 11] {
            let cells = [
                wide[0],
                wide[1],
                wide[2],
                wide[3],
                f64::from_bits(sign | (numerator * 3)),
                0.0,
            ];
            let input = tensor(&cells, &[2, 3]);
            let result = avg_pool2d(&input, 2, 3, 1, 1, 0, 0, 0, 0, LIMITS).unwrap();
            // Effective exact numerator/2: .5 ties to even.
            let expected = numerator / 2 + u64::from(numerator % 4 == 3);
            assert_eq!(single(result), sign | expected);
        }
    }
}

#[test]
fn mixed_normal_and_subnormal_bits_round_once_after_exact_division() {
    let core = [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX];
    // The remaining inputs produce a normal value with exponent field 54;
    // at this magnitude the least retained bit is 2^53 subnormal units.
    let center = f64::from_bits(54_u64 << 52);
    let ulp = f64::from_bits(2_u64 << 52);
    for (sticky, expected) in [(0, center), (1, center + ulp)] {
        let cells = [
            core[0],
            core[1],
            core[2],
            core[3],
            center * 8.0,
            ulp * 4.0,
            f64::from_bits(sticky),
            0.0,
        ];
        let input = tensor(&cells, &[8]);
        assert_eq!(
            single(avg_pool1d(&input, 8, 1, 0, 0, LIMITS).unwrap()),
            expected.to_bits()
        );
    }
}

#[test]
fn bounded_retry_preserves_ordinary_work_and_meters_the_extra_pass() {
    let input = tensor(&[f64::MAX; 2], &[2]);
    let cheap = tensor(&[2.0, 4.0], &[2]);
    let limits = |max_steps| TensorLimits {
        max_steps,
        max_vector_bytes: 8,
    };
    assert_eq!(
        single(avg_pool1d(&cheap, 2, 1, 0, 0, limits(10)).unwrap()),
        3.0_f64.to_bits()
    );
    let error = avg_pool1d(&input, 2, 1, 0, 0, limits(381)).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::ExecutionLimit);
    assert_eq!(
        single(avg_pool1d(&input, 2, 1, 0, 0, limits(382)).unwrap()),
        f64::MAX.to_bits()
    );
}

#[test]
fn maximum_window_fits_the_bounded_accumulator() {
    let input = tensor(&vec![f64::MAX; MAX_VECTOR_LENGTH], &[256, 256]);
    let result = avg_pool2d(&input, 256, 256, 1, 1, 0, 0, 0, 0, LIMITS).unwrap();
    assert_eq!(single(result), f64::MAX.to_bits());
}
