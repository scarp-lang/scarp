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
fn input_adjoints_do_not_require_a_representable_centered_numerator() {
    let seeds = [f64::MAX, -f64::MAX];
    let expected = [f64::MAX / 2.0, -f64::MAX / 2.0];
    let (batch, dscale, dbias) = batch_norm_backward(
        &t(&[0.0, 0.0], &[2, 1]),
        &t(&[1.0], &[1]),
        &t(&[0.0], &[1]),
        4.0,
        &t(&seeds, &[2, 1]),
        LIMITS,
    )
    .unwrap();
    assert_eq!(batch, t(&expected, &[2, 1]));
    assert_eq!(dscale, t(&[0.0], &[1]));
    assert_eq!(dbias, t(&[0.0], &[1]));

    let (layer, dscale, dbias) = layer_norm_backward(
        &t(&[0.0, 0.0], &[1, 2]),
        &t(&[1.0, 1.0], &[2]),
        &t(&[0.0, 0.0], &[2]),
        4.0,
        &t(&seeds, &[1, 2]),
        LIMITS,
    )
    .unwrap();
    assert_eq!(layer, t(&expected, &[1, 2]));
    assert_eq!(dscale, t(&[0.0, 0.0], &[2]));
    assert_eq!(dbias, t(&seeds, &[2]));
}

#[test]
fn wide_centering_defers_both_small_scales_until_the_last_product() {
    let (dx, dscale, dbias) = batch_norm_backward(
        &t(&[0.0, 0.0], &[2, 1]),
        &t(&[1e-300], &[1]),
        &t(&[0.0], &[1]),
        1e300,
        &t(&[1e308, -1e308], &[2, 1]),
        LIMITS,
    )
    .unwrap();
    assert!(dx.cells()[0].get().to_bits().abs_diff(1e-142_f64.to_bits()) <= 3);
    assert!(
        dx.cells()[1]
            .get()
            .to_bits()
            .abs_diff((-1e-142_f64).to_bits())
            <= 3
    );
    assert_eq!(dscale, t(&[0.0], &[1]));
    assert_eq!(dbias, t(&[0.0], &[1]));
}

#[test]
fn true_overflow_still_fails_and_extra_wide_work_is_metered() {
    let input = t(&[0.0, 0.0], &[2, 1]);
    let bias = t(&[0.0], &[1]);
    let seed = t(&[f64::MAX, -f64::MAX], &[2, 1]);
    assert_eq!(
        batch_norm_backward(&input, &t(&[4.0], &[1]), &bias, 1.0, &seed, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber
    );
    let tight = TensorLimits {
        max_steps: 72,
        ..LIMITS
    };
    assert_eq!(
        batch_norm_backward(&input, &t(&[1.0], &[1]), &bias, 4.0, &seed, tight)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    let ordinary = t(&[1.0, -1.0], &[2, 1]);
    assert!(batch_norm_backward(&input, &t(&[1.0], &[1]), &bias, 4.0, &ordinary, tight).is_ok());
}

#[test]
fn nonconstant_three_cell_groups_recover_wide_seed_with_a_projection_term() {
    // x = [-3, 0, 3], variance 6, epsilon 3, so xhat = [-1, 0, 1].
    // The independent closed result is MAX*[2, -3, 1]/9 for gamma=1.
    let input = t(&[-3.0, 0.0, 3.0], &[3, 1]);
    let seed = t(&[f64::MAX, -f64::MAX, 0.0], &[3, 1]);
    let (dx, dscale, dbias) = batch_norm_backward(
        &input,
        &t(&[1.0], &[1]),
        &t(&[0.0], &[1]),
        3.0,
        &seed,
        LIMITS,
    )
    .unwrap();
    // Because xhat*g has a nonzero contraction, the middle derivative
    // cannot be computed by only subtracting the mean of the seeds.
    for (actual, factor) in dx.cells().iter().zip([2.0 / 9.0, -1.0 / 3.0, 1.0 / 9.0]) {
        let expected = f64::MAX * factor;
        assert!(actual.get().to_bits().abs_diff(expected.to_bits()) <= 8);
    }
    assert!((dscale.cells()[0].get() / f64::MAX + 1.0).abs() < 1e-15);
    assert_eq!(dbias, t(&[0.0], &[1]));
}
