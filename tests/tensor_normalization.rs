use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        normalization::{batch_norm, batch_norm_backward, layer_norm, layer_norm_backward},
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
        (actual - expected).abs() <= 2e-7 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

fn dot(a: &NumericTensor, b: &NumericTensor) -> f64 {
    a.cells()
        .iter()
        .zip(b.cells())
        .map(|(x, y)| x.get() * y.get())
        .sum()
}

#[test]
fn batch_norm_standardizes_each_feature() {
    let x = t(&[1.0, 10.0, 3.0, 14.0, 5.0, 18.0], &[3, 2]);
    let scale = t(&[1.0, 1.0], &[2]);
    let bias = t(&[0.0, 0.0], &[2]);
    let y = batch_norm(&x, &scale, &bias, 1e-12, LIMITS).unwrap();
    for feature in 0..2 {
        let values: Vec<f64> = (0..3)
            .map(|row| y.cells()[row * 2 + feature].get())
            .collect();
        close(values.iter().sum::<f64>() / 3.0, 0.0);
        close(values.iter().map(|x| x * x).sum::<f64>() / 3.0, 1.0);
    }
}

#[test]
fn batch_norm_applies_feature_scale_and_bias() {
    let x = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let unit = batch_norm(
        &x,
        &t(&[1.0, 1.0], &[2]),
        &t(&[0.0, 0.0], &[2]),
        1e-8,
        LIMITS,
    )
    .unwrap();
    let transformed = batch_norm(
        &x,
        &t(&[2.0, -3.0], &[2]),
        &t(&[5.0, 7.0], &[2]),
        1e-8,
        LIMITS,
    )
    .unwrap();
    for row in 0..2 {
        close(
            transformed.cells()[row * 2].get(),
            2.0 * unit.cells()[row * 2].get() + 5.0,
        );
        close(
            transformed.cells()[row * 2 + 1].get(),
            -3.0 * unit.cells()[row * 2 + 1].get() + 7.0,
        );
    }
}

#[test]
fn layer_norm_standardizes_each_row() {
    let x = t(&[1.0, 2.0, 3.0, 10.0, 14.0, 18.0], &[2, 3]);
    let y = layer_norm(&x, &t(&[1.0; 3], &[3]), &t(&[0.0; 3], &[3]), 1e-12, LIMITS).unwrap();
    for row in 0..2 {
        let values = &y.cells()[row * 3..row * 3 + 3];
        close(values.iter().map(|x| x.get()).sum::<f64>() / 3.0, 0.0);
        close(
            values.iter().map(|x| x.get() * x.get()).sum::<f64>() / 3.0,
            1.0,
        );
    }
}

#[test]
fn constant_groups_use_epsilon_and_remain_finite() {
    let x = t(&[f64::MAX; 6], &[3, 2]);
    let scale = t(&[1.0, 1.0], &[2]);
    let bias = t(&[2.0, -3.0], &[2]);
    assert_eq!(
        batch_norm(&x, &scale, &bias, 1e-5, LIMITS).unwrap(),
        t(&[2.0, -3.0, 2.0, -3.0, 2.0, -3.0], &[3, 2])
    );
    assert_eq!(
        layer_norm(&x, &scale, &bias, 1e-5, LIMITS).unwrap(),
        t(&[2.0, -3.0, 2.0, -3.0, 2.0, -3.0], &[3, 2])
    );
}

#[test]
fn extreme_opposite_values_normalize_without_square_overflow() {
    let x = t(&[f64::MAX, -f64::MAX, f64::MAX, -f64::MAX], &[2, 2]);
    let scale = t(&[1.0, 1.0], &[2]);
    let bias = t(&[0.0, 0.0], &[2]);
    let layer = layer_norm(&x, &scale, &bias, 1e-12, LIMITS).unwrap();
    assert_eq!(layer, t(&[1.0, -1.0, 1.0, -1.0], &[2, 2]));
    let batch = batch_norm(&x, &scale, &bias, 1e-12, LIMITS).unwrap();
    // Each feature is constant across rows.
    assert_eq!(batch, t(&[0.0, 0.0, 0.0, 0.0], &[2, 2]));
}

#[test]
fn affine_forward_recovers_opposing_bias_after_product_overflow() {
    let two_to_1023 = f64::from_bits(2046_u64 << 52);
    let two_to_1022 = two_to_1023 / 2.0;
    for sign in [-1.0, 1.0] {
        let values = [0.0, 0.0, 0.0, 0.0, sign * 4.0];
        let scales = [two_to_1023; 5];
        let biases = [-sign * two_to_1022; 5];
        let mut expected = [-sign * two_to_1023; 5];
        expected[4] = sign * (two_to_1023 + two_to_1022);
        let exact = TensorLimits {
            max_steps: 68,
            max_vector_bytes: 40,
        };
        let batch = |limits, bias| {
            batch_norm(
                &t(&values, &[5, 1]),
                &t(&scales[..1], &[1]),
                &t(&[bias], &[1]),
                f64::MIN_POSITIVE,
                limits,
            )
        };
        assert_eq!(batch(exact, biases[0]).unwrap(), t(&expected, &[5, 1]));
        assert_eq!(batch(exact, 0.0).unwrap_err().kind, Kind::NonFiniteNumber);
        assert_eq!(
            batch(
                TensorLimits {
                    max_steps: 67,
                    ..exact
                },
                biases[0]
            )
            .unwrap_err()
            .kind,
            Kind::ExecutionLimit
        );
        assert_eq!(
            batch(
                TensorLimits {
                    max_vector_bytes: 39,
                    ..exact
                },
                biases[0]
            )
            .unwrap_err()
            .kind,
            Kind::VectorBudget
        );
        assert_eq!(
            layer_norm(
                &t(&values, &[1, 5]),
                &t(&scales, &[5]),
                &t(&biases, &[5]),
                f64::MIN_POSITIVE,
                exact,
            )
            .unwrap(),
            t(&expected, &[1, 5])
        );
    }
}

#[test]
fn batch_backward_keeps_range_of_the_final_weighted_gradient() {
    for (scale, epsilon, g, expected) in [
        (
            2.0_f64.powi(1023),
            0.0625,
            2.0_f64.powi(-900),
            2.0_f64.powi(125),
        ),
        (
            2.0_f64.powi(-600),
            2.0_f64.powi(1022),
            2.0_f64.powi(961),
            2.0_f64.powi(-150),
        ),
    ] {
        let x = t(&[1.0, 1.0], &[2, 1]);
        let bias = t(&[0.0], &[1]);
        let upstream = t(&[g, -g], &[2, 1]);
        let limits = TensorLimits {
            max_steps: 72,
            max_vector_bytes: 32,
        };
        for sign in [-1.0, 1.0] {
            let scale = t(&[sign * scale], &[1]);
            let (dx, dscale, dbias) =
                batch_norm_backward(&x, &scale, &bias, epsilon, &upstream, limits).unwrap();
            assert_eq!(dx, t(&[sign * expected, -sign * expected], &[2, 1]));
            assert_eq!(dscale, bias);
            assert_eq!(dbias, bias);
        }
    }
    let x = t(&[0.0, 0.0], &[2, 1]);
    let scale = t(&[2.0_f64.powi(1023)], &[1]);
    let bias = t(&[0.0], &[1]);
    let equal = t(&[1.0, 1.0], &[2, 1]);
    let opposite = t(&[1.0, -1.0], &[2, 1]);
    assert_eq!(
        batch_norm_backward(&x, &scale, &bias, 0.0625, &equal, LIMITS)
            .unwrap()
            .0,
        x
    );
    assert_eq!(
        batch_norm_backward(&x, &scale, &bias, 0.0625, &opposite, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
}

#[test]
fn batch_norm_backward_matches_centered_finite_differences() {
    let x_values = [1.0, -2.0, 3.5, 4.0, -1.0, 0.5];
    let scale_values = [1.25, -0.75];
    let bias_values = [0.1, -0.2];
    let upstream = t(&[0.5, -1.0, 2.0, 0.25, -0.75, 1.5], &[3, 2]);
    let x = t(&x_values, &[3, 2]);
    let scale = t(&scale_values, &[2]);
    let bias = t(&bias_values, &[2]);
    let (dx, dscale, dbias) =
        batch_norm_backward(&x, &scale, &bias, 1e-4, &upstream, LIMITS).unwrap();
    let h = 1e-6;
    let objective = |xv: &[f64], sv: &[f64], bv: &[f64]| {
        dot(
            &batch_norm(&t(xv, &[3, 2]), &t(sv, &[2]), &t(bv, &[2]), 1e-4, LIMITS).unwrap(),
            &upstream,
        )
    };
    for index in 0..x_values.len() {
        let mut plus = x_values;
        let mut minus = x_values;
        plus[index] += h;
        minus[index] -= h;
        close(
            dx.cells()[index].get(),
            (objective(&plus, &scale_values, &bias_values)
                - objective(&minus, &scale_values, &bias_values))
                / (2.0 * h),
        );
    }
    for index in 0..2 {
        let mut plus = scale_values;
        let mut minus = scale_values;
        plus[index] += h;
        minus[index] -= h;
        close(
            dscale.cells()[index].get(),
            (objective(&x_values, &plus, &bias_values)
                - objective(&x_values, &minus, &bias_values))
                / (2.0 * h),
        );
        let mut plus = bias_values;
        let mut minus = bias_values;
        plus[index] += h;
        minus[index] -= h;
        close(
            dbias.cells()[index].get(),
            (objective(&x_values, &scale_values, &plus)
                - objective(&x_values, &scale_values, &minus))
                / (2.0 * h),
        );
    }
}

#[test]
fn layer_norm_backward_matches_centered_finite_differences() {
    let x_values = [1.0, -2.0, 3.5, 4.0, -1.0, 0.5];
    let scale_values = [1.25, -0.75, 0.5];
    let bias_values = [0.1, -0.2, 0.3];
    let upstream = t(&[0.5, -1.0, 2.0, 0.25, -0.75, 1.5], &[2, 3]);
    let x = t(&x_values, &[2, 3]);
    let scale = t(&scale_values, &[3]);
    let bias = t(&bias_values, &[3]);
    let (dx, dscale, dbias) =
        layer_norm_backward(&x, &scale, &bias, 1e-4, &upstream, LIMITS).unwrap();
    let h = 1e-6;
    let objective = |xv: &[f64], sv: &[f64], bv: &[f64]| {
        dot(
            &layer_norm(&t(xv, &[2, 3]), &t(sv, &[3]), &t(bv, &[3]), 1e-4, LIMITS).unwrap(),
            &upstream,
        )
    };
    for index in 0..x_values.len() {
        let mut plus = x_values;
        let mut minus = x_values;
        plus[index] += h;
        minus[index] -= h;
        close(
            dx.cells()[index].get(),
            (objective(&plus, &scale_values, &bias_values)
                - objective(&minus, &scale_values, &bias_values))
                / (2.0 * h),
        );
    }
    for index in 0..3 {
        let mut plus = scale_values;
        let mut minus = scale_values;
        plus[index] += h;
        minus[index] -= h;
        close(
            dscale.cells()[index].get(),
            (objective(&x_values, &plus, &bias_values)
                - objective(&x_values, &minus, &bias_values))
                / (2.0 * h),
        );
        let mut plus = bias_values;
        let mut minus = bias_values;
        plus[index] += h;
        minus[index] -= h;
        close(
            dbias.cells()[index].get(),
            (objective(&x_values, &scale_values, &plus)
                - objective(&x_values, &scale_values, &minus))
                / (2.0 * h),
        );
    }
}

#[test]
fn affine_gradients_match_closed_forms() {
    let x = t(&[1.0, 2.0, 4.0, 8.0], &[2, 2]);
    let scale = t(&[1.0, 1.0], &[2]);
    let bias = t(&[0.0, 0.0], &[2]);
    let upstream = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let normalized = batch_norm(&x, &scale, &bias, 1e-8, LIMITS).unwrap();
    let (_, dscale, dbias) =
        batch_norm_backward(&x, &scale, &bias, 1e-8, &upstream, LIMITS).unwrap();
    close(dbias.cells()[0].get(), 4.0);
    close(dbias.cells()[1].get(), 6.0);
    close(
        dscale.cells()[0].get(),
        normalized.cells()[0].get() + 3.0 * normalized.cells()[2].get(),
    );
    close(
        dscale.cells()[1].get(),
        2.0 * normalized.cells()[1].get() + 4.0 * normalized.cells()[3].get(),
    );
}

#[test]
fn invalid_affine_shapes_and_epsilon_precede_budget() {
    let x = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    for epsilon in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            layer_norm(&x, &t(&[1.0; 2], &[2]), &t(&[0.0; 2], &[2]), epsilon, zero)
                .unwrap_err()
                .kind,
            Kind::NumericDomain
        );
    }
    assert_eq!(
        batch_norm(&x, &t(&[1.0], &[1]), &t(&[0.0; 2], &[2]), 1e-5, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn batch_norm_rejects_empty_batch_but_accepts_zero_features() {
    let empty_batch = t(&[], &[0, 2]);
    assert_eq!(
        batch_norm(
            &empty_batch,
            &t(&[1.0; 2], &[2]),
            &t(&[0.0; 2], &[2]),
            1e-5,
            LIMITS
        )
        .unwrap_err()
        .kind,
        Kind::NumericDomain
    );
    let zero_features = t(&[], &[3, 0]);
    assert_eq!(
        batch_norm(&zero_features, &t(&[], &[0]), &t(&[], &[0]), 1e-5, LIMITS).unwrap(),
        zero_features
    );
}

#[test]
fn layer_norm_accepts_empty_batch_but_rejects_zero_features_with_rows() {
    let empty_batch = t(&[], &[0, 3]);
    assert_eq!(
        layer_norm(
            &empty_batch,
            &t(&[1.0; 3], &[3]),
            &t(&[0.0; 3], &[3]),
            1e-5,
            LIMITS
        )
        .unwrap(),
        empty_batch
    );
    assert_eq!(
        layer_norm(&t(&[], &[2, 0]), &t(&[], &[0]), &t(&[], &[0]), 1e-5, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
}

#[test]
fn backward_requires_upstream_exact_shape() {
    let x = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let scale = t(&[1.0; 2], &[2]);
    let bias = t(&[0.0; 2], &[2]);
    let wrong = t(&[1.0; 4], &[4]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        batch_norm_backward(&x, &scale, &bias, 1e-5, &wrong, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        layer_norm_backward(&x, &scale, &bias, 1e-5, &wrong, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn backward_outputs_preserve_shapes() {
    let x = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
    let scale = t(&[1.0; 2], &[2]);
    let bias = t(&[0.0; 2], &[2]);
    let upstream = t(&[1.0; 6], &[3, 2]);
    for result in [
        batch_norm_backward(&x, &scale, &bias, 1e-5, &upstream, LIMITS).unwrap(),
        layer_norm_backward(&x, &scale, &bias, 1e-5, &upstream, LIMITS).unwrap(),
    ] {
        assert_eq!(result.0.shape(), x.shape());
        assert_eq!(result.1.shape(), scale.shape());
        assert_eq!(result.2.shape(), bias.shape());
    }
}

#[test]
fn generated_dense_cases_remain_finite_and_centered() {
    for rows in 1..6 {
        for features in 1..6 {
            let values: Vec<f64> = (0..rows * features)
                .map(|i| (i % 11) as f64 - 5.0 + i as f64 / 100.0)
                .collect();
            let x = t(&values, &[rows, features]);
            let scale = t(&vec![1.0; features], &[features]);
            let bias = t(&vec![0.0; features], &[features]);
            let batch = batch_norm(&x, &scale, &bias, 1e-5, LIMITS).unwrap();
            let layer = layer_norm(&x, &scale, &bias, 1e-5, LIMITS).unwrap();
            assert!(batch.cells().iter().all(|v| v.get().is_finite()));
            assert!(layer.cells().iter().all(|v| v.get().is_finite()));
        }
    }
}

#[test]
fn batch_adjoint_recovers_wide_cancellation_and_preserves_the_bias_remainder() {
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    let input = t(&[3.0; 5], &[5, 1]);
    let upstream = t(&[m, m, -m, -m, tiny], &[5, 1]);
    let scale = t(&[0.25], &[1]);
    let bias = t(&[0.0], &[1]);
    let (dx, dscale, dbias) =
        batch_norm_backward(&input, &scale, &bias, 1.0, &upstream, LIMITS).unwrap();
    assert_eq!(dx, t(&[m / 4.0, m / 4.0, -m / 4.0, -m / 4.0, 0.0], &[5, 1]));
    assert_eq!(dscale, bias);
    assert_eq!(dbias, t(&[tiny], &[1]));
}

#[test]
fn batch_adjoint_fuses_opposite_centering_terms_before_gamma_scaling() {
    let m = f64::MAX;
    let input = t(&[2.0; 3], &[3, 1]);
    let upstream = t(&[m, -m, -m], &[3, 1]);
    let scale = t(&[0.5], &[1]);
    let bias = t(&[0.0], &[1]);
    let (dx, dscale, dbias) =
        batch_norm_backward(&input, &scale, &bias, 1.0, &upstream, LIMITS).unwrap();
    let expected = [m / 2.0 + m / 6.0, -m / 3.0, -m / 3.0];
    for (actual, expected) in dx.cells().iter().zip(expected) {
        assert!(actual.get().to_bits().abs_diff(expected.to_bits()) <= 2);
    }
    assert_eq!(dscale, bias);
    assert_eq!(dbias, t(&[-m], &[1]));
}

#[test]
fn batch_adjoint_does_not_hide_true_bias_overflow_behind_zero_gamma() {
    let m = f64::MAX;
    let input = t(&[0.0; 2], &[2, 1]);
    let upstream = t(&[m, m], &[2, 1]);
    let zero = t(&[0.0], &[1]);
    assert_eq!(
        batch_norm_backward(&input, &zero, &zero, 1.0, &upstream, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
}

#[test]
fn layer_affine_adjoint_recovers_finite_strided_cancellation() {
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    let input = t(&[m, -m, m, -m, m, -m, m, -m, m, -m], &[5, 2]);
    let upstream = t(&[m, 2.0, m, 3.0, -m, -4.0, -m, 5.0, tiny, -6.0], &[5, 2]);
    let zero = t(&[0.0, 0.0], &[2]);
    let (dx, dscale, dbias) =
        layer_norm_backward(&input, &zero, &zero, tiny, &upstream, LIMITS).unwrap();
    assert_eq!(dx, t(&[0.0; 10], &[5, 2]));
    assert_eq!(dscale, t(&[tiny, 0.0], &[2]));
    assert_eq!(dbias, t(&[tiny, 0.0], &[2]));
}

#[test]
fn layer_affine_adjoint_reports_a_true_unrepresentable_scale_gradient() {
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    let input = t(&[m, -m, -m, m], &[2, 2]);
    let upstream = t(&[m, 1.0, -m, 1.0], &[2, 2]);
    let zero = t(&[0.0, 0.0], &[2]);
    assert_eq!(
        layer_norm_backward(&input, &zero, &zero, tiny, &upstream, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
}

#[test]
fn layer_affine_replay_charges_temporary_payload_and_extra_work() {
    let m = f64::MAX;
    let tiny = f64::from_bits(1);
    let input = t(&[m, -m, m, -m, m, -m], &[3, 2]);
    let upstream = t(&[m, 2.0, m, 3.0, -m, -4.0], &[3, 2]);
    let zero = t(&[0.0, 0.0], &[2]);
    for (limits, expected) in [
        (
            TensorLimits {
                max_steps: 216,
                max_vector_bytes: 128,
            },
            Kind::ExecutionLimit,
        ),
        (
            TensorLimits {
                max_vector_bytes: 80,
                ..LIMITS
            },
            Kind::VectorBudget,
        ),
    ] {
        assert_eq!(
            layer_norm_backward(&input, &zero, &zero, tiny, &upstream, limits)
                .unwrap_err()
                .kind,
            expected,
        );
    }
    let (dx, dscale, dbias) =
        layer_norm_backward(&input, &zero, &zero, tiny, &upstream, LIMITS).unwrap();
    assert_eq!(dx, t(&[0.0; 6], &[3, 2]));
    assert_eq!(dscale, t(&[m, -1.0], &[2]));
    assert_eq!(dbias, t(&[m, 1.0], &[2]));
}
