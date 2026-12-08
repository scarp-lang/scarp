use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        linear::{matrix_determinant, matrix_inverse, matrix_solve, matrix_solve_backward},
        TensorLimits,
    },
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 10_000_000,
    max_vector_bytes: 4_000_000,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 5e-9 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

fn matmul(a: &NumericTensor, b: &NumericTensor) -> Vec<f64> {
    let n = a.shape()[0];
    let columns = if b.rank() == 1 { 1 } else { b.shape()[1] };
    let mut output = vec![0.0; n * columns];
    for row in 0..n {
        for column in 0..columns {
            output[row * columns + column] = (0..n)
                .map(|k| {
                    a.cells()[row * n + k].get()
                        * if b.rank() == 1 {
                            b.cells()[k].get()
                        } else {
                            b.cells()[k * columns + column].get()
                        }
                })
                .sum();
        }
    }
    output
}

fn dot(a: &NumericTensor, b: &NumericTensor) -> f64 {
    a.cells()
        .iter()
        .zip(b.cells())
        .map(|(x, y)| x.get() * y.get())
        .sum()
}

#[test]
fn solve_known_two_by_two_system() {
    let a = t(&[3.0, 1.0, 1.0, 2.0], &[2, 2]);
    let b = t(&[9.0, 8.0], &[2]);
    let x = matrix_solve(&a, &b, LIMITS).unwrap();
    close(x.cells()[0].get(), 2.0);
    close(x.cells()[1].get(), 3.0);
    let reconstructed = matmul(&a, &x);
    close(reconstructed[0], 9.0);
    close(reconstructed[1], 8.0);
}

#[test]
fn solve_uses_partial_pivoting() {
    let a = t(&[0.0, 2.0, 1.0, 3.0], &[2, 2]);
    let b = t(&[4.0, 7.0], &[2]);
    assert_eq!(matrix_solve(&a, &b, LIMITS).unwrap(), t(&[1.0, 2.0], &[2]));
}

#[test]
fn solve_multiple_rhs_columns_in_one_factorization() {
    let a = t(&[4.0, 1.0, 2.0, 3.0], &[2, 2]);
    let b = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let x = matrix_solve(&a, &b, LIMITS).unwrap();
    let reconstructed = matmul(&a, &x);
    for (actual, expected) in reconstructed.iter().zip([1.0, 2.0, 3.0, 4.0]) {
        close(*actual, expected);
    }
}

#[test]
fn solve_back_substitution_cancels_overflowing_products() {
    let large = 1.0e308;
    for sign in [1.0, -1.0] {
        let a = t(&[large, sign * large, 0.0, 1.0], &[2, 2]);
        // Each trailing product is +/- 2e308, but subtracting it from
        // the first RHS entry leaves a finite residual before division.
        let b = t(&[sign * large, -sign * large, 2.0, -2.0], &[2, 2]);
        let expected = t(&[-sign, sign, 2.0, -2.0], &[2, 2]);
        assert_eq!(matrix_solve(&a, &b, LIMITS).unwrap(), expected);
    }
}

#[test]
fn solve_back_substitution_rejects_an_unrepresentable_residual() {
    let large = 1.0e308;
    let a = t(&[1.0, large, 0.0, 1.0], &[2, 2]);
    let b = t(&[-large, 2.0], &[2]);
    assert_eq!(
        matrix_solve(&a, &b, LIMITS).unwrap_err().kind,
        Kind::NonFiniteNumber
    );
}

#[test]
fn singular_matrix_is_rejected() {
    let a = t(&[1.0, 2.0, 2.0, 4.0], &[2, 2]);
    let b = t(&[1.0, 2.0], &[2]);
    assert_eq!(
        matrix_solve(&a, &b, LIMITS).unwrap_err().kind,
        Kind::NumericDomain
    );
    assert_eq!(
        matrix_inverse(&a, LIMITS).unwrap_err().kind,
        Kind::NumericDomain
    );
}

#[test]
fn determinant_matches_closed_forms() {
    assert_eq!(matrix_determinant(&t(&[], &[0, 0]), LIMITS).unwrap(), 1.0);
    assert_eq!(
        matrix_determinant(&t(&[7.0], &[1, 1]), LIMITS).unwrap(),
        7.0
    );
    close(
        matrix_determinant(&t(&[3.0, 1.0, 1.0, 2.0], &[2, 2]), LIMITS).unwrap(),
        5.0,
    );
    close(
        matrix_determinant(
            &t(&[6.0, 1.0, 1.0, 4.0, -2.0, 5.0, 2.0, 8.0, 7.0], &[3, 3]),
            LIMITS,
        )
        .unwrap(),
        -306.0,
    );
}

#[test]
fn determinant_changes_sign_under_row_swap() {
    let a = t(&[2.0, 3.0, 5.0, 7.0], &[2, 2]);
    let b = t(&[5.0, 7.0, 2.0, 3.0], &[2, 2]);
    close(matrix_determinant(&a, LIMITS).unwrap(), -1.0);
    close(matrix_determinant(&b, LIMITS).unwrap(), 1.0);
}

#[test]
fn inverse_multiplies_back_to_identity() {
    let a = t(&[4.0, 7.0, 2.0, 6.0], &[2, 2]);
    let inverse = matrix_inverse(&a, LIMITS).unwrap();
    let product = matmul(&a, &inverse);
    for (actual, expected) in product.iter().zip([1.0, 0.0, 0.0, 1.0]) {
        close(*actual, expected);
    }
    close(inverse.cells()[0].get(), 0.6);
    close(inverse.cells()[1].get(), -0.7);
    close(inverse.cells()[2].get(), -0.2);
    close(inverse.cells()[3].get(), 0.4);
}

#[test]
fn empty_inverse_preserves_zero_by_zero_shape() {
    assert_eq!(
        matrix_inverse(&t(&[], &[0, 0]), LIMITS).unwrap(),
        t(&[], &[0, 0])
    );
}

#[test]
fn solve_backward_recovers_cancellation_across_rhs_columns() {
    let large = f64::MAX;
    let identity = t(&[1.0], &[1, 1]);
    let rhs = t(&[large, -large, 1.0], &[1, 3]);
    let upstream = t(&[2.0, 2.0, 1.0], &[1, 3]);
    let (matrix_gradient, rhs_gradient) =
        matrix_solve_backward(&identity, &rhs, &upstream, LIMITS).unwrap();
    assert_eq!(matrix_gradient, t(&[-1.0], &[1, 1]));
    assert_eq!(rhs_gradient, upstream);
}

#[test]
fn solve_backward_recovers_overflow_of_a_partial_sum_only() {
    let large = f64::MAX;
    let identity = t(&[1.0], &[1, 1]);
    let rhs = t(&[large, large, -large], &[1, 3]);
    let upstream = t(&[1.0, 1.0, 1.0], &[1, 3]);
    let (matrix_gradient, _) = matrix_solve_backward(&identity, &rhs, &upstream, LIMITS).unwrap();
    assert_eq!(matrix_gradient, t(&[-large], &[1, 1]));
}

#[test]
fn solve_backward_exact_replay_still_rejects_final_overflow() {
    let identity = t(&[1.0], &[1, 1]);
    let rhs = t(&[f64::MAX], &[1]);
    let upstream = t(&[2.0], &[1]);
    assert_eq!(
        matrix_solve_backward(&identity, &rhs, &upstream, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
}

#[test]
fn solve_backward_matches_finite_differences_for_matrix_and_rhs() {
    let matrix_values = [3.0, 0.5, -0.25, 2.0];
    let rhs_values = [1.0, -2.0];
    let a = t(&matrix_values, &[2, 2]);
    let b = t(&rhs_values, &[2]);
    let upstream = t(&[0.75, -1.25], &[2]);
    let (ga, gb) = matrix_solve_backward(&a, &b, &upstream, LIMITS).unwrap();
    let h = 1e-6;
    let objective = |a_values: &[f64], b_values: &[f64]| {
        dot(
            &matrix_solve(&t(a_values, &[2, 2]), &t(b_values, &[2]), LIMITS).unwrap(),
            &upstream,
        )
    };
    for index in 0..4 {
        let mut plus = matrix_values;
        let mut minus = matrix_values;
        plus[index] += h;
        minus[index] -= h;
        let expected = (objective(&plus, &rhs_values) - objective(&minus, &rhs_values)) / (2.0 * h);
        close(ga.cells()[index].get(), expected);
    }
    for index in 0..2 {
        let mut plus = rhs_values;
        let mut minus = rhs_values;
        plus[index] += h;
        minus[index] -= h;
        let expected =
            (objective(&matrix_values, &plus) - objective(&matrix_values, &minus)) / (2.0 * h);
        close(gb.cells()[index].get(), expected);
    }
}

#[test]
fn solve_backward_supports_multiple_rhs_columns() {
    let a = t(&[4.0, 1.0, 2.0, 3.0], &[2, 2]);
    let b = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let upstream = t(&[0.5, -1.0, 2.0, 0.25], &[2, 2]);
    let (ga, gb) = matrix_solve_backward(&a, &b, &upstream, LIMITS).unwrap();
    assert_eq!(ga.shape(), &[2, 2]);
    assert_eq!(gb.shape(), &[2, 2]);
    assert!(ga.cells().iter().all(|v| v.get().is_finite()));
    assert!(gb.cells().iter().all(|v| v.get().is_finite()));
}

#[test]
fn backward_rejects_upstream_shape_mismatch_before_work() {
    let a = t(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    let b = t(&[1.0, 2.0], &[2]);
    let wrong = t(&[1.0, 2.0], &[1, 2]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        matrix_solve_backward(&a, &b, &wrong, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn invalid_matrix_and_rhs_shapes_precede_budget() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let vector = t(&[1.0, 2.0], &[2]);
    assert_eq!(
        matrix_solve(&vector, &vector, zero).unwrap_err().kind,
        Kind::VectorLength
    );
    let nonsquare = t(&[1.0; 6], &[2, 3]);
    assert_eq!(
        matrix_inverse(&nonsquare, zero).unwrap_err().kind,
        Kind::VectorLength
    );
    let a = t(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    assert_eq!(
        matrix_solve(&a, &t(&[1.0; 3], &[3]), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn exact_identity_system_preserves_rhs_bits() {
    let identity = t(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    let rhs = t(&[-0.0, f64::MAX], &[2]);
    let solution = matrix_solve(&identity, &rhs, LIMITS).unwrap();
    assert_eq!(solution.cells()[0].get().to_bits(), (-0.0_f64).to_bits());
    assert_eq!(solution.cells()[1].get(), f64::MAX);
}

#[test]
fn generated_diagonally_dominant_systems_reconstruct_rhs() {
    for n in 1..=7 {
        let mut a = vec![0.0; n * n];
        for row in 0..n {
            for column in 0..n {
                a[row * n + column] = if row == column {
                    5.0 + row as f64
                } else {
                    ((row + column) % 3) as f64 / 10.0 - 0.1
                };
            }
        }
        let b: Vec<f64> = (0..n).map(|i| i as f64 - 2.0).collect();
        let matrix = t(&a, &[n, n]);
        let rhs = t(&b, &[n]);
        let x = matrix_solve(&matrix, &rhs, LIMITS).unwrap();
        let reconstructed = matmul(&matrix, &x);
        for (actual, expected) in reconstructed.iter().zip(b) {
            close(*actual, expected);
        }
    }
}

#[test]
fn inverse_of_generated_diagonally_dominant_matrices_is_stable() {
    for n in 1..=6 {
        let mut a = vec![0.0; n * n];
        for row in 0..n {
            for column in 0..n {
                a[row * n + column] = if row == column {
                    3.0 + n as f64
                } else {
                    (row + column + 1) as f64 / 100.0
                };
            }
        }
        let matrix = t(&a, &[n, n]);
        let inverse = matrix_inverse(&matrix, LIMITS).unwrap();
        let product = matmul(&matrix, &inverse);
        for row in 0..n {
            for column in 0..n {
                close(
                    product[row * n + column],
                    if row == column { 1.0 } else { 0.0 },
                );
            }
        }
    }
}

#[test]
fn resource_limits_cover_scratch_and_final_output() {
    let a = t(&[2.0, 0.0, 0.0, 2.0], &[2, 2]);
    let b = t(&[2.0, 4.0], &[2]);
    assert_eq!(
        matrix_solve(
            &a,
            &b,
            TensorLimits {
                max_steps: 0,
                max_vector_bytes: 1_000_000,
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        matrix_solve(
            &a,
            &b,
            TensorLimits {
                max_steps: 1_000_000,
                max_vector_bytes: 0,
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

fn diagonal_matrix(diagonal: &[f64]) -> NumericTensor {
    let n = diagonal.len();
    let mut cells = vec![0.0; n * n];
    for (index, value) in diagonal.iter().enumerate() {
        cells[index * n + index] = *value;
    }
    t(&cells, &[n, n])
}

#[test]
fn determinant_retains_finite_output_after_overflowing_or_underflowing_prefixes() {
    let high = 2.0_f64.powi(800);
    let low = 2.0_f64.powi(-800);
    for order in [
        [high, high, low, low],
        [low, low, high, high],
        [high, low, high, low],
        [low, high, low, high],
    ] {
        assert_eq!(
            matrix_determinant(&diagonal_matrix(&order), LIMITS).unwrap(),
            1.0
        );
        let mut negative = order;
        negative[0] = -negative[0];
        assert_eq!(
            matrix_determinant(&diagonal_matrix(&negative), LIMITS).unwrap(),
            -1.0
        );
    }
}

#[test]
fn determinant_rounds_the_final_subnormal_and_preserves_a_genuine_zero() {
    let minimum = f64::from_bits(1);
    let a = 2.0_f64.powi(800);
    let b = 2.0_f64.powi(-800);
    for (diagonal, expected) in [
        ([a, a, b, b, minimum, 1.0], minimum),
        ([a, a, b, b, minimum, 0.5], 0.0),
        ([a, a, b, b, minimum, 0.75], minimum),
        ([a, a, b, b, minimum, 1.5], f64::from_bits(2)),
        ([a, a, b, b, -minimum, 1.5], -f64::from_bits(2)),
        ([a, a, 0.0, b, b, minimum], 0.0),
    ] {
        let actual = matrix_determinant(&diagonal_matrix(&diagonal), LIMITS).unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
fn determinant_tracks_swap_sign_and_still_rejects_true_final_overflow() {
    let large = 2.0_f64.powi(800);
    let small = 2.0_f64.powi(-800);
    let a = t(
        &[
            0.0, large, 0.0, 0.0, large, 0.0, 0.0, 0.0, 0.0, 0.0, small, 0.0, 0.0, 0.0, 0.0, small,
        ],
        &[4, 4],
    );
    assert_eq!(matrix_determinant(&a, LIMITS).unwrap(), -1.0);
    assert_eq!(
        matrix_determinant(&diagonal_matrix(&[1.0, 1.0, f64::MAX, 2.0]), LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
}

#[test]
fn solve_and_inverse_recover_finite_outputs_after_elimination_growth() {
    let m = f64::MAX;
    let a = t(&[m, m, -m, m], &[2, 2]);
    let rhs = t(&[0.0, m, m, 0.0], &[2, 2]);
    assert_eq!(
        matrix_solve(&a, &rhs, LIMITS).unwrap(),
        t(&[-0.5, 0.5, 0.5, 0.5], &[2, 2]),
    );
    assert_eq!(
        matrix_solve(&a, &t(&[0.0, m], &[2]), LIMITS).unwrap(),
        t(&[-0.5, 0.5], &[2]),
    );
    let half_reciprocal = 0.5 / m;
    assert!(half_reciprocal.is_subnormal());
    assert_eq!(
        matrix_inverse(&a, LIMITS).unwrap(),
        t(
            &[
                half_reciprocal,
                -half_reciprocal,
                half_reciprocal,
                half_reciprocal
            ],
            &[2, 2]
        ),
    );
}

#[test]
fn solve_range_retry_reuses_scratch_and_diagnoses_actual_limits() {
    let m = f64::MAX;
    let a = t(&[m, m, -m, m], &[2, 2]);
    let b = t(&[0.0, m], &[2]);
    let initial_only = TensorLimits {
        max_steps: 38,
        max_vector_bytes: 64,
    };
    assert_eq!(
        matrix_solve(&a, &b, initial_only).unwrap_err().kind,
        Kind::ExecutionLimit,
    );
    assert_eq!(
        matrix_solve(
            &a,
            &b,
            TensorLimits {
                max_vector_bytes: 64,
                ..LIMITS
            }
        )
        .unwrap(),
        t(&[-0.5, 0.5], &[2]),
    );
    // Never erase a small cell to make an exceptional solve appear valid.
    let b = t(&[f64::from_bits(1), m], &[2]);
    assert_eq!(
        matrix_solve(&a, &b, LIMITS).unwrap_err().kind,
        Kind::NonFiniteNumber,
    );
}

#[test]
fn determinant_recovers_growth_with_an_exact_independent_tiny_pivot() {
    let large = 2.0_f64.powi(1023);
    let tiny = f64::from_bits(1);
    let a = t(
        &[large, large, 0.0, -large, large, 0.0, 0.0, 0.0, tiny],
        &[3, 3],
    );
    let reference = 2.0_f64.powi(973);
    assert_eq!(matrix_determinant(&a, LIMITS).unwrap(), reference);
    let swapped = t(
        &[0.0, 0.0, tiny, -large, large, 0.0, large, large, 0.0],
        &[3, 3],
    );
    assert_eq!(matrix_determinant(&swapped, LIMITS).unwrap(), -reference);
    assert_eq!(
        matrix_determinant(
            &a,
            TensorLimits {
                max_vector_bytes: 72,
                ..LIMITS
            }
        )
        .unwrap(),
        reference,
    );
    assert_eq!(
        matrix_determinant(
            &a,
            TensorLimits {
                max_steps: 63,
                max_vector_bytes: 72
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit,
    );
}

#[test]
fn determinant_growth_replay_does_not_discard_a_small_cell_in_a_large_row() {
    let large = 2.0_f64.powi(1023);
    let tiny = f64::from_bits(1);
    let a = t(
        &[large, large, tiny, -large, large, 0.0, 0.0, 0.0, tiny],
        &[3, 3],
    );
    assert_eq!(
        matrix_determinant(&a, LIMITS).unwrap_err().kind,
        Kind::NonFiniteNumber
    );
}
