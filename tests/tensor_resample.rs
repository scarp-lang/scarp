use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        resample::{
            resize_bilinear, resize_bilinear_backward, resize_linear, resize_linear_backward,
        },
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

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-8 * b.abs().max(1.0), "{a} != {b}");
}

fn dot(a: &NumericTensor, b: &NumericTensor) -> f64 {
    a.cells()
        .iter()
        .zip(b.cells())
        .map(|(x, y)| x.get() * y.get())
        .sum()
}

#[test]
fn linear_align_corners_preserves_endpoints() {
    let x = t(&[0.0, 10.0], &[2]);
    assert_eq!(
        resize_linear(&x, 5, true, LIMITS).unwrap(),
        t(&[0.0, 2.5, 5.0, 7.5, 10.0], &[5])
    );
}

#[test]
fn linear_half_pixel_matches_reference() {
    let x = t(&[0.0, 10.0, 20.0], &[3]);
    let y = resize_linear(&x, 6, false, LIMITS).unwrap();
    let expected = [0.0, 2.5, 7.5, 12.5, 17.5, 20.0];
    for (actual, expected) in y.cells().iter().zip(expected) {
        close(actual.get(), expected);
    }
}

#[test]
fn resize_linear_handles_multiple_leading_planes() {
    let x = t(&[0.0, 10.0, 20.0, 30.0], &[2, 2]);
    assert_eq!(
        resize_linear(&x, 3, true, LIMITS).unwrap(),
        t(&[0.0, 5.0, 10.0, 20.0, 25.0, 30.0], &[2, 3])
    );
}

#[test]
fn resize_to_one_uses_first_source_coordinate() {
    let x = t(&[2.0, 4.0, 8.0], &[3]);
    assert_eq!(resize_linear(&x, 1, true, LIMITS).unwrap(), t(&[2.0], &[1]));
    assert_eq!(
        resize_linear(&x, 1, false, LIMITS).unwrap(),
        t(&[2.0], &[1])
    );
}

#[test]
fn zero_output_extent_is_empty_and_zero_cost_payload() {
    let x = t(&[1.0, 2.0], &[2]);
    assert_eq!(
        resize_linear(
            &x,
            0,
            false,
            TensorLimits {
                max_steps: 0,
                max_vector_bytes: 0
            }
        )
        .unwrap(),
        t(&[], &[0])
    );
}

#[test]
fn nonempty_output_from_empty_source_is_rejected() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        resize_linear(&t(&[], &[0]), 1, false, zero)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
}

#[test]
fn linear_backward_is_adjoint() {
    let x = t(&[1.0, 2.0, 4.0], &[3]);
    for align in [false, true] {
        let y = resize_linear(&x, 7, align, LIMITS).unwrap();
        let g = t(
            &(0..7).map(|i| i as f64 / 3.0 - 1.0).collect::<Vec<_>>(),
            &[7],
        );
        let dx = resize_linear_backward(x.shape(), 7, align, &g, LIMITS).unwrap();
        close(dot(&y, &g), dot(&x, &dx));
    }
}

#[test]
fn linear_backward_matches_finite_differences() {
    let values = [1.0, -2.0, 3.5, 0.25];
    let upstream = t(&[0.5, -1.0, 2.0, 0.25, 1.5, -0.75], &[6]);
    let h = 1e-6;
    for align in [false, true] {
        let dx = resize_linear_backward(&[4], 6, align, &upstream, LIMITS).unwrap();
        for index in 0..values.len() {
            let mut plus = values;
            let mut minus = values;
            plus[index] += h;
            minus[index] -= h;
            let objective = |cells: &[f64]| {
                dot(
                    &resize_linear(&t(cells, &[4]), 6, align, LIMITS).unwrap(),
                    &upstream,
                )
            };
            close(
                dx.cells()[index].get(),
                (objective(&plus) - objective(&minus)) / (2.0 * h),
            );
        }
    }
}

#[test]
fn bilinear_identity_resize_is_exact() {
    let x = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert_eq!(resize_bilinear(&x, 2, 2, true, LIMITS).unwrap(), x);
}

#[test]
fn bilinear_align_corners_interpolates_four_corners() {
    let x = t(&[0.0, 10.0, 20.0, 30.0], &[2, 2]);
    let y = resize_bilinear(&x, 3, 3, true, LIMITS).unwrap();
    assert_eq!(
        y,
        t(
            &[0.0, 5.0, 10.0, 10.0, 15.0, 20.0, 20.0, 25.0, 30.0],
            &[3, 3]
        )
    );
}

#[test]
fn bilinear_preserves_leading_planes() {
    let x = t(
        &[0.0, 10.0, 20.0, 30.0, 100.0, 110.0, 120.0, 130.0],
        &[2, 2, 2],
    );
    let y = resize_bilinear(&x, 3, 3, true, LIMITS).unwrap();
    assert_eq!(y.shape(), &[2, 3, 3]);
    close(y.cells()[4].get(), 15.0);
    close(y.cells()[13].get(), 115.0);
}

#[test]
fn bilinear_backward_is_adjoint_for_both_coordinate_modes() {
    let x = t(&[1.0, 2.0, 3.0, 5.0], &[2, 2]);
    for align in [false, true] {
        let y = resize_bilinear(&x, 4, 3, align, LIMITS).unwrap();
        let g = t(
            &(0..12)
                .map(|i| (i % 7) as f64 / 4.0 - 0.5)
                .collect::<Vec<_>>(),
            &[4, 3],
        );
        let dx = resize_bilinear_backward(x.shape(), 4, 3, align, &g, LIMITS).unwrap();
        close(dot(&y, &g), dot(&x, &dx));
    }
}

#[test]
fn bilinear_backward_matches_finite_differences() {
    let values = [1.0, -2.0, 3.5, 0.25, 4.0, -1.0];
    let upstream = t(
        &(0..20)
            .map(|i| (i % 9) as f64 / 5.0 - 0.8)
            .collect::<Vec<_>>(),
        &[4, 5],
    );
    let h = 1e-6;
    for align in [false, true] {
        let dx = resize_bilinear_backward(&[2, 3], 4, 5, align, &upstream, LIMITS).unwrap();
        for index in 0..values.len() {
            let mut plus = values;
            let mut minus = values;
            plus[index] += h;
            minus[index] -= h;
            let objective = |cells: &[f64]| {
                dot(
                    &resize_bilinear(&t(cells, &[2, 3]), 4, 5, align, LIMITS).unwrap(),
                    &upstream,
                )
            };
            close(
                dx.cells()[index].get(),
                (objective(&plus) - objective(&minus)) / (2.0 * h),
            );
        }
    }
}

#[test]
fn bilinear_empty_spatial_geometry_is_checked() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let x = t(&[], &[2, 0, 3]);
    assert_eq!(
        resize_bilinear(&x, 1, 1, false, zero).unwrap_err().kind,
        Kind::NumericDomain
    );
    assert_eq!(
        resize_bilinear(&x, 0, 4, false, zero).unwrap(),
        t(&[], &[2, 0, 4])
    );
}

#[test]
fn backward_requires_exact_output_shape() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        resize_linear_backward(&[3], 4, false, &t(&[1.0; 3], &[3]), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        resize_bilinear_backward(&[2, 2], 3, 3, false, &t(&[1.0; 8], &[2, 4]), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn resource_limits_cover_work_and_output_storage() {
    let x = t(&[1.0, 2.0], &[2]);
    assert_eq!(
        resize_linear(
            &x,
            4,
            false,
            TensorLimits {
                max_steps: 0,
                max_vector_bytes: 1000
            }
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        resize_linear(
            &x,
            4,
            false,
            TensorLimits {
                max_steps: 1000,
                max_vector_bytes: 0
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn generated_small_linear_resizes_are_finite_and_shape_correct() {
    for length in 1..6 {
        let x = t(
            &(0..length).map(|i| i as f64 - 2.0).collect::<Vec<_>>(),
            &[length],
        );
        for output in 1..8 {
            for align in [false, true] {
                let y = resize_linear(&x, output, align, LIMITS).unwrap();
                assert_eq!(y.shape(), &[output]);
                assert!(y.cells().iter().all(|v| v.get().is_finite()));
            }
        }
    }
}

#[test]
fn generated_small_bilinear_resizes_are_finite_and_shape_correct() {
    for h in 1..4 {
        for w in 1..4 {
            let x = t(
                &(0..h * w).map(|i| i as f64 / 3.0 - 1.0).collect::<Vec<_>>(),
                &[h, w],
            );
            for oh in 1..5 {
                for ow in 1..5 {
                    let y = resize_bilinear(&x, oh, ow, false, LIMITS).unwrap();
                    assert_eq!(y.shape(), &[oh, ow]);
                    assert!(y.cells().iter().all(|v| v.get().is_finite()));
                }
            }
        }
    }
}

#[test]
fn forward_linear_interpolates_opposite_wide_endpoints_without_overflow() {
    let max = f64::MAX;
    for endpoints in [[-max, max], [max, -max]] {
        let input = NumericTensor::new(&endpoints, &[2]).unwrap();
        let result = resize_linear(&input, 5, true, LIMITS).unwrap();
        let expected = [
            endpoints[0],
            endpoints[0] * 0.5,
            0.0,
            endpoints[1] * 0.5,
            endpoints[1],
        ];
        for (cell, value) in result.cells().iter().zip(expected) {
            assert_eq!(cell.get(), value);
        }
        let result = resize_linear(&input, 4, false, LIMITS).unwrap();
        let expected = [
            endpoints[0],
            endpoints[0] * 0.5,
            endpoints[1] * 0.5,
            endpoints[1],
        ];
        for (cell, value) in result.cells().iter().zip(expected) {
            assert_eq!(cell.get(), value);
        }
    }
}

#[test]
fn forward_bilinear_interpolates_wide_corners_in_both_axes() {
    let max = f64::MAX;
    let input = NumericTensor::new(&[-max, max, max, -max], &[2, 2]).unwrap();
    let result = resize_bilinear(&input, 3, 3, true, LIMITS).unwrap();
    let expected = [-max, 0.0, max, 0.0, 0.0, 0.0, max, 0.0, -max];
    assert_eq!(
        result.cells().iter().map(|v| v.get()).collect::<Vec<_>>(),
        expected
    );

    let input = NumericTensor::new(&[-max, max], &[2, 1]).unwrap();
    let result = resize_bilinear(&input, 5, 1, true, LIMITS).unwrap();
    let expected = [-max, -max * 0.5, 0.0, max * 0.5, max];
    assert_eq!(
        result.cells().iter().map(|v| v.get()).collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn empty_forward_resizes_do_not_evaluate_inactive_axes_or_prefix_products() {
    let m = scarp::value::MAX_VECTOR_LENGTH;
    let quota = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let input = NumericTensor::new(&[], &[m, m, 0]).unwrap();
    assert_eq!(
        resize_linear(&input, 0, false, quota).unwrap().shape(),
        &[m, m, 0]
    );
    let input = NumericTensor::new(&[], &[0, 2]).unwrap();
    assert_eq!(
        resize_bilinear(&input, 4, 0, false, quota).unwrap().shape(),
        &[4, 0]
    );
    let input = NumericTensor::new(&[], &[m, m, 0, 2]).unwrap();
    assert_eq!(
        resize_bilinear(&input, 4, 0, false, quota).unwrap().shape(),
        &[m, m, 4, 0]
    );
    let input = NumericTensor::new(&[], &[0, 2]).unwrap();
    assert_eq!(
        resize_bilinear(&input, 4, 2, false, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
}
