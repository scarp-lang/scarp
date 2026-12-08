use scarp::{
    diagnostics::DiagnosticKind,
    numeric::tensor::{
        linear::{
            matrix_determinant, matrix_determinant_scaled, matrix_slogdet, matrix_slogdet_backward,
        },
        TensorLimits,
    },
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 1_000_000,
    max_vector_bytes: 1_000_000,
};

fn power(exponent: i32) -> f64 {
    if exponent >= -1022 {
        f64::from_bits(((exponent + 1023) as u64) << 52)
    } else {
        f64::from_bits(1_u64 << (exponent + 1074))
    }
}

#[test]
fn normalized_det_of_many_signed_triangular_matrices_matches_exact_powers() {
    let exponents = [-1074, -1023, -1022, -800, -20, 0, 20, 500, 1023];
    for a in exponents {
        for b in exponents {
            for c in exponents {
                for sign in [1_i64, -1] {
                    let values = [
                        sign as f64 * power(a),
                        power(4),
                        power(10),
                        0.0,
                        power(b),
                        -power(11),
                        0.0,
                        0.0,
                        power(c),
                    ];
                    let matrix = NumericTensor::new(&values, &[3, 3]).unwrap();
                    let exponent = a + b + c;
                    let pair = matrix_slogdet(&matrix, LIMITS).unwrap();
                    let exact_log = f64::from(exponent) * std::f64::consts::LN_2;
                    assert_eq!(
                        matrix_determinant_scaled(&matrix, LIMITS).unwrap(),
                        (sign, 1.0, i64::from(exponent))
                    );
                    assert_eq!(pair, (sign, exact_log));
                    let legacy = matrix_determinant(&matrix, LIMITS);
                    if exponent > 1023 {
                        assert_eq!(legacy.unwrap_err().kind, DiagnosticKind::NonFiniteNumber);
                    } else if exponent >= -1074 {
                        assert_eq!(legacy.unwrap(), sign as f64 * power(exponent));
                    } else {
                        assert_eq!(legacy.unwrap().to_bits(), (sign as f64 * 0.0).to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn odd_swaps_restore_sign_and_exact_range_fallback_restores_scale() {
    let a = f64::MAX;
    let matrix =
        NumericTensor::new(&[0.0, a, 0.0, a, 0.0, 0.0, 0.0, 0.0, power(-1074)], &[3, 3]).unwrap();
    let (sign, mantissa, exponent) = matrix_determinant_scaled(&matrix, LIMITS).unwrap();
    assert_eq!(sign, -1);
    assert_eq!(
        mantissa.to_bits(),
        (a * power(-1023)).powi(2).to_bits() - (1_u64 << 52)
    );
    assert_eq!(exponent, 973);

    let growth = NumericTensor::new(&[a, a, -a, a], &[2, 2]).unwrap();
    assert_eq!(
        matrix_determinant(&growth, LIMITS).unwrap_err().kind,
        DiagnosticKind::NonFiniteNumber
    );
    let (sign, mantissa, exponent) = matrix_determinant_scaled(&growth, LIMITS).unwrap();
    assert_eq!(sign, 1);
    assert_eq!(exponent, 2048);
    assert!((1.0..2.0).contains(&mantissa));
    let expected = (2.0 * a.ln()) + std::f64::consts::LN_2;
    let (sign, log) = matrix_slogdet(&growth, LIMITS).unwrap();
    assert_eq!(sign, 1);
    assert!((log - expected).abs() <= 3.0e-13, "{log} vs {expected}");
}

#[test]
fn near_one_log_does_not_subtract_two_almost_equal_logs() {
    let determinant = f64::from_bits(1.0_f64.to_bits() - 1);
    let matrix = NumericTensor::new(&[determinant], &[1, 1]).unwrap();
    let (sign, log) = matrix_slogdet(&matrix, LIMITS).unwrap();
    assert_eq!(sign, 1);
    assert_eq!(log.to_bits(), determinant.ln().to_bits());
    assert!(log < 0.0);
}

#[test]
fn singular_empty_shape_and_meter_contracts_are_distinct() {
    let matrix = NumericTensor::new(&[1.0, 2.0, 2.0, 4.0], &[2, 2]).unwrap();
    assert_eq!(
        matrix_determinant_scaled(&matrix, LIMITS).unwrap(),
        (0, 0.0, 0)
    );
    assert_eq!(
        matrix_slogdet(&matrix, LIMITS).unwrap_err().kind,
        DiagnosticKind::NumericDomain
    );
    let empty = NumericTensor::new(&[], &[0, 0]).unwrap();
    let limits = |steps, bytes| TensorLimits {
        max_steps: steps,
        max_vector_bytes: bytes,
    };
    assert_eq!(
        matrix_determinant_scaled(&empty, limits(1, 0)).unwrap(),
        (1, 1.0, 0)
    );
    assert_eq!(matrix_slogdet(&empty, limits(9, 0)).unwrap(), (1, 0.0));
    assert!(matrix_determinant_scaled(&empty, limits(0, 0)).is_err());
    assert_eq!(
        matrix_slogdet(&empty, limits(8, 0)).unwrap_err().kind,
        DiagnosticKind::ExecutionLimit
    );
    let rect = NumericTensor::new(&[], &[1, 0]).unwrap();
    assert!(matrix_slogdet(&rect, LIMITS).is_err());
    assert!(matrix_determinant_scaled(&rect, LIMITS).is_err());

    let matrix = NumericTensor::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    assert_eq!(
        matrix_determinant_scaled(&matrix, limits(24, 32)).unwrap(),
        (-1, 1.0, 1)
    );
    assert_eq!(
        matrix_slogdet(&matrix, limits(32, 32)).unwrap(),
        (-1, std::f64::consts::LN_2)
    );
    assert!(matrix_determinant_scaled(&matrix, limits(23, 32)).is_err());
    assert!(matrix_determinant_scaled(&matrix, limits(24, 31)).is_err());
    assert!(matrix_slogdet(&matrix, limits(31, 32)).is_err());
}

#[test]
fn log_magnitude_gradient_solves_scaled_transpose_and_matches_finite_differences() {
    let step = 1.0e-5;
    let scale = -2.0;
    for cells in [
        [2.0, 3.0, 1.0, 4.0],
        [1.0, 5.0, 3.0, 2.0],
        [7.0, 2.0, 3.0, 11.0],
        [3.0, 0.0, 2.0, -5.0],
    ] {
        let as_matrix = |data: &[f64]| NumericTensor::new(data, &[2, 2]).unwrap();
        let derivative = matrix_slogdet_backward(&as_matrix(&cells), scale, LIMITS).unwrap();
        for position in 0..cells.len() {
            let mut plus = cells;
            let mut minus = cells;
            plus[position] += step;
            minus[position] -= step;
            let log = |data: &[f64]| matrix_slogdet(&as_matrix(data), LIMITS).unwrap().1;
            let reference = scale * (log(&plus) - log(&minus)) / (2.0 * step);
            assert!((derivative.cells()[position].get() - reference).abs() < 2.0e-9);
        }
    }
}

#[test]
fn a_finite_scaled_gradient_need_not_materialize_the_overflowing_inverse() {
    let low = power(-1074);
    let matrix = NumericTensor::new(&[low], &[1, 1]).unwrap();
    let old = scarp::numeric::tensor::linear::matrix_inverse(&matrix, LIMITS).unwrap_err();
    assert_eq!(old.kind, DiagnosticKind::NonFiniteNumber);
    let grad = matrix_slogdet_backward(&matrix, low, LIMITS).unwrap();
    assert_eq!(grad.cells()[0].get(), 1.0);

    let singular = NumericTensor::new(&[0.0], &[1, 1]).unwrap();
    assert_eq!(
        matrix_slogdet_backward(&singular, 0.0, LIMITS)
            .unwrap_err()
            .kind,
        DiagnosticKind::NumericDomain
    );
    let empty = NumericTensor::new(&[], &[0, 0]).unwrap();
    assert_eq!(matrix_slogdet_backward(&empty, 1.0, LIMITS).unwrap(), empty);
    assert_eq!(
        matrix_slogdet_backward(&matrix, f64::NAN, LIMITS)
            .unwrap_err()
            .kind,
        DiagnosticKind::NonFiniteNumber
    );
}
