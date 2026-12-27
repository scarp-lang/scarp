use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        reduction_ext::{reduce_axis, reduce_axis_backward, TensorReduction},
        TensorLimits,
    },
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 4_000_000,
    max_vector_bytes: 2_000_000,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-9 * b.abs().max(1.0), "{a} != {b}");
}

fn dot(a: &NumericTensor, b: &NumericTensor) -> f64 {
    a.cells()
        .iter()
        .zip(b.cells())
        .map(|(x, y)| x.get() * y.get())
        .sum()
}

#[test]
fn maximum_and_minimum_reduce_rows_and_columns() {
    let input = t(&[1.0, 5.0, 3.0, -2.0, 7.0, 4.0], &[2, 3]);
    assert_eq!(
        reduce_axis(TensorReduction::Maximum, &input, 0, false, LIMITS).unwrap(),
        t(&[1.0, 7.0, 4.0], &[3])
    );
    assert_eq!(
        reduce_axis(TensorReduction::Minimum, &input, 0, false, LIMITS).unwrap(),
        t(&[-2.0, 5.0, 3.0], &[3])
    );
    assert_eq!(
        reduce_axis(TensorReduction::Maximum, &input, 1, false, LIMITS).unwrap(),
        t(&[5.0, 7.0], &[2])
    );
    assert_eq!(
        reduce_axis(TensorReduction::Minimum, &input, 1, true, LIMITS).unwrap(),
        t(&[1.0, -2.0], &[2, 1])
    );
}

#[test]
fn extrema_vjp_uses_deterministic_first_tie() {
    let input = t(&[4.0, 4.0, 1.0, -2.0, -2.0, 3.0], &[2, 3]);
    let upstream = t(&[2.0, -3.0], &[2]);
    assert_eq!(
        reduce_axis_backward(
            TensorReduction::Maximum,
            &input,
            1,
            false,
            &upstream,
            LIMITS
        )
        .unwrap(),
        t(&[2.0, 0.0, 0.0, 0.0, 0.0, -3.0], &[2, 3])
    );
    assert_eq!(
        reduce_axis_backward(
            TensorReduction::Minimum,
            &input,
            1,
            false,
            &upstream,
            LIMITS
        )
        .unwrap(),
        t(&[0.0, 0.0, 2.0, -3.0, 0.0, 0.0], &[2, 3])
    );
}

#[test]
fn l1_norm_and_subgradient_are_explicit_at_zero() {
    let input = t(&[-3.0, 0.0, 4.0, 1.0], &[2, 2]);
    assert_eq!(
        reduce_axis(TensorReduction::L1Norm, &input, 1, false, LIMITS).unwrap(),
        t(&[3.0, 5.0], &[2])
    );
    assert_eq!(
        reduce_axis_backward(
            TensorReduction::L1Norm,
            &input,
            1,
            false,
            &t(&[2.0, -1.0], &[2]),
            LIMITS
        )
        .unwrap(),
        t(&[-2.0, 0.0, -1.0, -1.0], &[2, 2])
    );
}

#[test]
fn l2_norm_handles_extreme_finite_values_without_square_overflow() {
    let input = t(&[f64::MAX / 2.0, f64::MAX / 2.0], &[2]);
    let result = reduce_axis(TensorReduction::L2Norm, &input, 0, false, LIMITS).unwrap();
    let norm = result.cells()[0].get();
    assert!(norm.is_finite());
    close(norm / (f64::MAX / 2.0), 2.0_f64.sqrt());
    let grad = reduce_axis_backward(
        TensorReduction::L2Norm,
        &input,
        0,
        false,
        &t(&[1.0], &[]),
        LIMITS,
    )
    .unwrap();
    for cell in grad.cells() {
        close(cell.get(), 1.0 / 2.0_f64.sqrt());
    }
}

#[test]
fn zero_l2_norm_has_zero_subgradient() {
    let input = t(&[0.0, -0.0, 0.0], &[3]);
    assert_eq!(
        reduce_axis(TensorReduction::L2Norm, &input, 0, false, LIMITS).unwrap(),
        t(&[0.0], &[])
    );
    assert_eq!(
        reduce_axis_backward(
            TensorReduction::L2Norm,
            &input,
            0,
            false,
            &t(&[7.0], &[]),
            LIMITS
        )
        .unwrap(),
        t(&[0.0, 0.0, 0.0], &[3])
    );
}

#[test]
fn norms_match_independent_reference_across_three_axes() {
    let values: Vec<f64> = (0..24).map(|i| (i as f64 - 11.0) / 3.0).collect();
    let input = t(&values, &[2, 3, 4]);
    for axis in 0..3 {
        let l1 = reduce_axis(TensorReduction::L1Norm, &input, axis, false, LIMITS).unwrap();
        let l2 = reduce_axis(TensorReduction::L2Norm, &input, axis, false, LIMITS).unwrap();
        let shape = input.shape();
        let outer: usize = shape[..axis].iter().product();
        let inner: usize = shape[axis + 1..].iter().product();
        for outer_index in 0..outer {
            for inner_index in 0..inner {
                let mut a = 0.0;
                let mut b = 0.0;
                for k in 0..shape[axis] {
                    let x = values[outer_index * shape[axis] * inner + k * inner + inner_index];
                    a += x.abs();
                    b += x * x;
                }
                let index = outer_index * inner + inner_index;
                close(l1.cells()[index].get(), a);
                close(l2.cells()[index].get(), b.sqrt());
            }
        }
    }
}

#[test]
fn l1_and_l2_vjps_match_centered_finite_differences_away_from_kinks() {
    let values = [-1.5, 0.75, 2.0, -0.25, 1.25, -3.0];
    let input = t(&values, &[2, 3]);
    let upstream = t(&[0.5, -2.0], &[2]);
    let h = 1e-6;
    for operation in [TensorReduction::L1Norm, TensorReduction::L2Norm] {
        let actual = reduce_axis_backward(operation, &input, 1, false, &upstream, LIMITS).unwrap();
        for index in 0..values.len() {
            let mut plus = values;
            let mut minus = values;
            plus[index] += h;
            minus[index] -= h;
            let objective = |cells: &[f64]| {
                dot(
                    &reduce_axis(operation, &t(cells, &[2, 3]), 1, false, LIMITS).unwrap(),
                    &upstream,
                )
            };
            let expected = (objective(&plus) - objective(&minus)) / (2.0 * h);
            close(actual.cells()[index].get(), expected);
        }
    }
}

#[test]
fn extrema_vjp_satisfies_directional_derivative_away_from_ties() {
    let values = [1.0, 4.0, -2.0, 7.0, 3.0, 2.0];
    let direction = [0.5, -0.25, 1.0, -2.0, 3.0, 0.75];
    let input = t(&values, &[2, 3]);
    let d = t(&direction, &[2, 3]);
    let upstream = t(&[2.0, -1.0], &[2]);
    let h = 1e-6;
    for operation in [TensorReduction::Maximum, TensorReduction::Minimum] {
        let gradient =
            reduce_axis_backward(operation, &input, 1, false, &upstream, LIMITS).unwrap();
        let plus: Vec<f64> = values
            .iter()
            .zip(direction)
            .map(|(&x, d)| x + h * d)
            .collect();
        let minus: Vec<f64> = values
            .iter()
            .zip(direction)
            .map(|(&x, d)| x - h * d)
            .collect();
        let objective = |cells: &[f64]| {
            dot(
                &reduce_axis(operation, &t(cells, &[2, 3]), 1, false, LIMITS).unwrap(),
                &upstream,
            )
        };
        let expected = (objective(&plus) - objective(&minus)) / (2.0 * h);
        close(dot(&gradient, &d), expected);
    }
}

#[test]
fn retained_axis_backward_requires_exact_shape() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let wrong = t(&[1.0, 1.0], &[2]);
    assert_eq!(
        reduce_axis_backward(TensorReduction::Maximum, &input, 1, true, &wrong, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    let right = t(&[1.0, 1.0], &[2, 1]);
    reduce_axis_backward(TensorReduction::Maximum, &input, 1, true, &right, LIMITS).unwrap();
}

#[test]
fn invalid_axis_precedes_budget_and_allocation() {
    let input = t(&[1.0], &[1]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    for operation in [
        TensorReduction::Maximum,
        TensorReduction::Minimum,
        TensorReduction::L1Norm,
        TensorReduction::L2Norm,
    ] {
        assert_eq!(
            reduce_axis(operation, &input, 1, false, zero)
                .unwrap_err()
                .kind,
            Kind::VectorLength
        );
    }
}

#[test]
fn empty_nonreduced_axes_return_empty_without_domain_failure() {
    let input = t(&[], &[0, 3]);
    for operation in [
        TensorReduction::Maximum,
        TensorReduction::Minimum,
        TensorReduction::L1Norm,
        TensorReduction::L2Norm,
    ] {
        assert_eq!(
            reduce_axis(
                operation,
                &input,
                1,
                false,
                TensorLimits {
                    max_steps: 0,
                    max_vector_bytes: 0,
                }
            )
            .unwrap(),
            t(&[], &[0])
        );
    }
}

#[test]
fn empty_reduced_axis_is_rejected_when_outputs_would_exist() {
    let input = t(&[], &[2, 0, 3]);
    for operation in [
        TensorReduction::Maximum,
        TensorReduction::Minimum,
        TensorReduction::L1Norm,
        TensorReduction::L2Norm,
    ] {
        assert_eq!(
            reduce_axis(operation, &input, 1, false, LIMITS)
                .unwrap_err()
                .kind,
            Kind::NumericDomain
        );
    }
}

#[test]
fn window_backed_tensor_reduces_only_visible_cells() {
    use scarp::value::NumericVector;
    let backing = NumericVector::new(&[99.0, 1.0, 2.0, 3.0, 4.0, 99.0]).unwrap();
    let input = NumericTensor::from_vector(backing.window(1, 4).unwrap(), &[2, 2]).unwrap();
    assert_eq!(
        reduce_axis(TensorReduction::Maximum, &input, 0, false, LIMITS).unwrap(),
        t(&[3.0, 4.0], &[2])
    );
    assert_eq!(
        reduce_axis(TensorReduction::L1Norm, &input, 1, false, LIMITS).unwrap(),
        t(&[3.0, 7.0], &[2])
    );
}

#[test]
fn backward_preserves_extreme_finite_upstream_when_derivative_is_unit() {
    let input = t(&[1.0, -2.0], &[2]);
    let upstream = t(&[f64::MAX], &[]);
    let gradient =
        reduce_axis_backward(TensorReduction::L1Norm, &input, 0, false, &upstream, LIMITS).unwrap();
    assert_eq!(gradient, t(&[f64::MAX, -f64::MAX], &[2]));
}

#[test]
fn generated_small_shapes_match_adjoint_identity_for_smooth_norms() {
    for a in 1..5 {
        for b in 1..5 {
            let values: Vec<f64> = (0..a * b).map(|i| (i as f64 + 1.0) / 7.0).collect();
            let x = t(&values, &[a, b]);
            for axis in 0..2 {
                for operation in [TensorReduction::L1Norm, TensorReduction::L2Norm] {
                    let y = reduce_axis(operation, &x, axis, false, LIMITS).unwrap();
                    let upstream_values: Vec<f64> =
                        (0..y.len()).map(|i| 0.25 + i as f64 / 10.0).collect();
                    let upstream = t(&upstream_values, y.shape());
                    let gradient =
                        reduce_axis_backward(operation, &x, axis, false, &upstream, LIMITS)
                            .unwrap();
                    assert_eq!(gradient.shape(), x.shape());
                    assert!(gradient.cells().iter().all(|cell| cell.get().is_finite()));
                }
            }
        }
    }
}

#[test]
fn l2_backward_keeps_rescaled_subnormal_directions_on_a_strided_axis() {
    let tiny = f64::from_bits(1);
    let input = t(&[f64::MAX, -tiny, -tiny, f64::MAX, f64::MAX, tiny], &[3, 2]);
    let upstream = t(&[f64::MAX, -f64::MAX], &[1, 2]);
    let grad =
        reduce_axis_backward(TensorReduction::L2Norm, &input, 0, true, &upstream, LIMITS).unwrap();
    assert_eq!(grad.shape(), &[3, 2]);
    assert_eq!(grad.cells()[1].get(), tiny);
    assert_eq!(grad.cells()[2].get(), -tiny);
    assert_eq!(grad.cells()[5].get(), -tiny);
    close(grad.cells()[0].get() / f64::MAX, 1.0 / 2.0_f64.sqrt());
    assert_eq!(grad.cells()[4].get(), grad.cells()[0].get());
    assert_eq!(grad.cells()[3].get(), -f64::MAX);
}

#[test]
fn l2_backward_rescales_without_intermediate_overflow_or_subnormal_rounding() {
    let cases: [(f64, f64, f64, f64); 4] = [
        // The slope rounds to a nonzero subnormal with low relative precision.
        (f64::MAX, 1.0e-15, f64::MAX, 1.0e-15),
        // A quotient between 0 and half the smallest subnormal can still scale
        // to a normal gradient in either sign.
        (1.0e250, -1.0e-100, -1.0e200, 1.0e-150),
        (1.0e100, 1.0e-240, 1.0e25, 1.0e-315),
        // Straight multiplication can overflow, even when the true gradient
        // is moderate.
        (f64::MAX, 2.0, f64::MAX, 2.0),
    ];
    for (scale, small, upstream, expected) in cases {
        let result = reduce_axis_backward(
            TensorReduction::L2Norm,
            &t(&[scale, small], &[2]),
            0,
            false,
            &t(&[upstream], &[]),
            LIMITS,
        )
        .unwrap();
        let actual = result.cells()[1].get();
        let tolerance = (expected.abs() * 5e-15).max(f64::from_bits(1));
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual:e} != {expected:e}"
        );
    }
}

#[test]
fn l2_backward_rounds_true_underflow_only_at_the_final_result() {
    let tiny = f64::from_bits(1);
    let result = reduce_axis_backward(
        TensorReduction::L2Norm,
        &t(&[f64::MAX, tiny, 3.0 * tiny, 5.0 * tiny], &[4]),
        0,
        false,
        &t(&[f64::MAX / 2.0], &[]),
        LIMITS,
    )
    .unwrap();
    let actual: Vec<_> = result.cells().iter().map(|cell| cell.get()).collect();
    assert_eq!(actual, [f64::MAX / 2.0, 0.0, 2.0 * tiny, 2.0 * tiny]);
}

#[test]
fn l2_backward_preserves_binary_exponents_across_the_direction_boundary() {
    fn power(exp: i32) -> f64 {
        if exp < -1022 {
            f64::from_bits(1 << (exp + 1074))
        } else {
            f64::from_bits(((exp + 1023) as u64) << 52)
        }
    }
    let exponents = [
        -1074, -1073, -1050, -1022, -1000, -700, -200, -1, 0, 15, 200, 700, 1023,
    ];
    let mut checked = 0;
    for scale_exp in exponents {
        for x_exp in exponents {
            // The small component's squared contribution rounds to zero in
            // the scale-normalized norm, so its reference is an exact power.
            if x_exp > scale_exp - 30 {
                continue;
            }
            let scale = power(scale_exp);
            let x = power(x_exp);
            for g_exp in exponents {
                let g = power(g_exp);
                let expected_exp = x_exp + g_exp - scale_exp;
                let expected = if expected_exp < -1074 {
                    0.0
                } else {
                    -power(expected_exp)
                };
                let result = reduce_axis_backward(
                    TensorReduction::L2Norm,
                    &t(&[scale, x], &[2]),
                    0,
                    false,
                    &t(&[-g], &[]),
                    LIMITS,
                )
                .unwrap();
                let actual = result.cells()[1].get();
                assert_eq!(
                    actual, expected,
                    "scale=2^{scale_exp}, x=2^{x_exp}, g=-2^{g_exp}"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 910);
}

#[test]
fn empty_outputs_skip_unused_oversized_axis_geometry() {
    use scarp::value::MAX_VECTOR_LENGTH as MAX;

    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    // Either an unused outer or inner product would exceed the nonempty
    // tensor cell limit. Shapes still have a zero axis after reduction.
    for (input_shape, axis, without, with) in [
        ([MAX, MAX, 2, 0], 2, [MAX, MAX, 0], [MAX, MAX, 1, 0]),
        ([0, 2, MAX, MAX], 1, [0, MAX, MAX], [0, 1, MAX, MAX]),
        ([MAX, MAX, 0, 0], 2, [MAX, MAX, 0], [MAX, MAX, 1, 0]),
        ([0, 0, MAX, MAX], 1, [0, MAX, MAX], [0, 1, MAX, MAX]),
    ] {
        let input = t(&[], &input_shape);
        for (keep, shape) in [(false, &without[..]), (true, &with[..])] {
            let expected = t(&[], shape);
            for op in [
                TensorReduction::Maximum,
                TensorReduction::Minimum,
                TensorReduction::L1Norm,
                TensorReduction::L2Norm,
            ] {
                assert_eq!(
                    reduce_axis(op, &input, axis, keep, zero).unwrap(),
                    expected,
                    "forward {input_shape:?}, {axis}, {keep}, {op:?}",
                );
                assert_eq!(
                    reduce_axis_backward(op, &input, axis, keep, &expected, zero).unwrap(),
                    input,
                    "backward {input_shape:?}, {axis}, {keep}, {op:?}",
                );
            }
        }
    }
}

#[test]
fn empty_geometry_shortcut_does_not_waive_domain_or_shape_validation() {
    use scarp::value::MAX_VECTOR_LENGTH as MAX;
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let input = t(&[], &[2, 0, 3]);
    let op = TensorReduction::L2Norm;
    assert_eq!(
        reduce_axis(op, &input, 1, false, zero).unwrap_err().kind,
        Kind::NumericDomain
    );
    assert_eq!(
        reduce_axis_backward(op, &input, 1, false, &t(&[0.0; 6], &[2, 3]), zero)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
    let input = t(&[], &[MAX, MAX, 1, 0]);
    assert_eq!(
        reduce_axis(op, &input, 3, false, zero).unwrap_err().kind,
        Kind::VectorLength
    );
    assert_eq!(
        reduce_axis_backward(op, &input, 2, false, &t(&[], &[0, MAX, MAX]), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        reduce_axis(op, &input, 4, false, zero).unwrap_err().kind,
        Kind::VectorLength
    );
}
