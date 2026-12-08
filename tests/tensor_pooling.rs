use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        avg_pool1d, avg_pool1d_backward, avg_pool2d, avg_pool2d_backward, max_pool1d,
        max_pool1d_backward, max_pool2d, max_pool2d_backward, TensorLimits,
    },
    value::{NumericTensor, NumericVector, MAX_VECTOR_LENGTH},
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 32_000_000,
    max_vector_bytes: 4 * 1024 * 1024,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn cells(value: &NumericTensor) -> Vec<f64> {
    value.cells().iter().map(|cell| cell.get()).collect()
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

fn dot(left: &NumericTensor, right: &NumericTensor) -> f64 {
    assert_eq!(left.shape(), right.shape());
    left.cells()
        .iter()
        .zip(right.cells())
        .map(|(a, b)| a.get() * b.get())
        .sum()
}

#[test]
fn average_pool1d_uses_fixed_window_denominator_with_padding() {
    let input = t(&[1.0, 3.0, 5.0, 7.0], &[4]);
    assert_eq!(
        avg_pool1d(&input, 2, 2, 0, 0, LIMITS).unwrap(),
        t(&[2.0, 6.0], &[2])
    );
    assert_eq!(
        avg_pool1d(&input, 3, 1, 1, 1, LIMITS).unwrap(),
        t(&[4.0 / 3.0, 3.0, 5.0, 4.0], &[4])
    );
    assert_eq!(input, t(&[1.0, 3.0, 5.0, 7.0], &[4]));
}

#[test]
fn average_pool1d_preserves_leading_batch_axes() {
    let input = t(
        &[
            1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, -1.0, -2.0, -3.0, -4.0,
        ],
        &[3, 4],
    );
    assert_eq!(
        avg_pool1d(&input, 2, 2, 0, 0, LIMITS).unwrap(),
        t(&[1.5, 3.5, 15.0, 35.0, -1.5, -3.5], &[3, 2])
    );
}

#[test]
fn average_pool1d_backward_matches_hand_computed_overlap() {
    let upstream = t(&[2.0, 4.0, 6.0], &[3]);
    assert_eq!(
        avg_pool1d_backward(&[4], 2, 1, 0, 0, &upstream, LIMITS).unwrap(),
        t(&[1.0, 3.0, 5.0, 3.0], &[4])
    );

    let padded = t(&[3.0, 6.0, 9.0, 12.0], &[4]);
    assert_eq!(
        avg_pool1d_backward(&[4], 3, 1, 1, 1, &padded, LIMITS).unwrap(),
        t(&[3.0, 6.0, 9.0, 7.0], &[4])
    );
}

#[test]
fn average_pool1d_satisfies_transpose_identity() {
    for length in 1..8 {
        for window in 1..=length + 2 {
            for stride in 1..=3 {
                let input_values: Vec<f64> = (0..length).map(|i| (i as f64 - 2.0) * 0.75).collect();
                let input = t(&input_values, &[length]);
                for padding in 0..=2 {
                    let forward = match avg_pool1d(&input, window, stride, padding, padding, LIMITS)
                    {
                        Ok(value) => value,
                        Err(_) => continue,
                    };
                    let upstream_values: Vec<f64> =
                        (0..forward.len()).map(|i| (i as f64 % 5.0) - 2.0).collect();
                    let upstream = t(&upstream_values, forward.shape());
                    let backward = avg_pool1d_backward(
                        input.shape(),
                        window,
                        stride,
                        padding,
                        padding,
                        &upstream,
                        LIMITS,
                    )
                    .unwrap();
                    close(dot(&forward, &upstream), dot(&input, &backward), 1e-12);
                }
            }
        }
    }
}

#[test]
fn average_pool1d_backward_matches_finite_differences() {
    let point = [0.25, -0.5, 1.25, 2.0, -1.0];
    let upstream = t(&[2.0, -1.0, 0.5], &[3]);
    let gradient = avg_pool1d_backward(&[5], 3, 2, 1, 1, &upstream, LIMITS).unwrap();
    let objective = |values: &[f64]| {
        let input = t(values, &[5]);
        dot(&avg_pool1d(&input, 3, 2, 1, 1, LIMITS).unwrap(), &upstream)
    };
    let h = 1e-6;
    for (index, actual) in gradient.cells().iter().enumerate() {
        let mut plus = point;
        let mut minus = point;
        plus[index] += h;
        minus[index] -= h;
        let expected = (objective(&plus) - objective(&minus)) / (2.0 * h);
        close(actual.get(), expected, 2e-9);
    }
}

#[test]
fn max_pool1d_selects_first_equal_maximum() {
    let input = t(&[4.0, 4.0, 1.0, 3.0], &[4]);
    assert_eq!(
        max_pool1d(&input, 2, 1, LIMITS).unwrap(),
        t(&[4.0, 4.0, 3.0], &[3])
    );
    let upstream = t(&[1.0, 2.0, 3.0], &[3]);
    assert_eq!(
        max_pool1d_backward(&input, 2, 1, &upstream, LIMITS).unwrap(),
        t(&[1.0, 2.0, 0.0, 3.0], &[4])
    );
}

#[test]
fn max_pool1d_overlapping_windows_accumulate_gradient() {
    let input = t(&[1.0, 9.0, 2.0], &[3]);
    let forward = max_pool1d(&input, 2, 1, LIMITS).unwrap();
    assert_eq!(forward, t(&[9.0, 9.0], &[2]));
    assert_eq!(
        max_pool1d_backward(&input, 2, 1, &t(&[2.0, -3.0], &[2]), LIMITS).unwrap(),
        t(&[0.0, -1.0, 0.0], &[3])
    );
}

#[test]
fn max_pool1d_gradient_matches_finite_difference_away_from_ties() {
    let point = [-2.0, 1.0, 4.0, -1.0, 3.0];
    let input = t(&point, &[5]);
    let upstream = t(&[0.5, -2.0, 1.5], &[3]);
    let gradient = max_pool1d_backward(&input, 3, 1, &upstream, LIMITS).unwrap();
    let objective = |values: &[f64]| {
        dot(
            &max_pool1d(&t(values, &[5]), 3, 1, LIMITS).unwrap(),
            &upstream,
        )
    };
    let h = 1e-6;
    for (index, actual) in gradient.cells().iter().enumerate() {
        let mut plus = point;
        let mut minus = point;
        plus[index] += h;
        minus[index] -= h;
        close(
            actual.get(),
            (objective(&plus) - objective(&minus)) / (2.0 * h),
            2e-9,
        );
    }
}

#[test]
fn pool1d_rejects_zero_geometry_and_shape_mismatch_before_work() {
    let input = t(&[1.0, 2.0, 3.0], &[3]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    for result in [
        avg_pool1d(&input, 0, 1, 0, 0, zero),
        avg_pool1d(&input, 2, 0, 0, 0, zero),
        max_pool1d(&input, 0, 1, zero),
        max_pool1d(&input, 2, 0, zero),
    ] {
        assert_eq!(result.unwrap_err().kind, Kind::VectorLength);
    }
    assert_eq!(
        avg_pool1d_backward(&[3], 2, 1, 0, 0, &t(&[1.0], &[1]), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        max_pool1d_backward(&input, 2, 1, &t(&[1.0], &[1]), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn pool1d_can_produce_empty_outputs_without_allocating_cells() {
    let input = t(&[1.0, 2.0], &[2]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(avg_pool1d(&input, 4, 1, 0, 0, zero).unwrap(), t(&[], &[0]));
    assert_eq!(max_pool1d(&input, 4, 1, zero).unwrap(), t(&[], &[0]));
}

#[test]
fn average_pool2d_matches_hand_computed_windows() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[3, 3]);
    assert_eq!(
        avg_pool2d(&input, 2, 2, 1, 1, 0, 0, 0, 0, LIMITS).unwrap(),
        t(&[3.0, 4.0, 6.0, 7.0], &[2, 2])
    );
    assert_eq!(
        avg_pool2d(&input, 3, 3, 1, 1, 1, 1, 1, 1, LIMITS).unwrap(),
        t(
            &[
                12.0 / 9.0,
                21.0 / 9.0,
                16.0 / 9.0,
                27.0 / 9.0,
                45.0 / 9.0,
                33.0 / 9.0,
                24.0 / 9.0,
                39.0 / 9.0,
                28.0 / 9.0,
            ],
            &[3, 3],
        )
    );
}

#[test]
fn average_pool2d_preserves_leading_batches() {
    let input = t(&[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0], &[2, 2, 2]);
    assert_eq!(
        avg_pool2d(&input, 2, 2, 1, 1, 0, 0, 0, 0, LIMITS).unwrap(),
        t(&[2.5, 25.0], &[2, 1, 1])
    );
}

#[test]
fn average_pool2d_backward_matches_overlap_pattern() {
    let upstream = t(&[4.0, 8.0, 12.0, 16.0], &[2, 2]);
    assert_eq!(
        avg_pool2d_backward(&[3, 3], 2, 2, 1, 1, 0, 0, 0, 0, &upstream, LIMITS,).unwrap(),
        t(&[1.0, 3.0, 2.0, 4.0, 10.0, 6.0, 3.0, 7.0, 4.0,], &[3, 3],)
    );
}

#[test]
fn average_pool2d_satisfies_transpose_identity() {
    for height in 1..5 {
        for width in 1..5 {
            let values: Vec<f64> = (0..height * width)
                .map(|i| (i as f64 % 7.0) - 3.0)
                .collect();
            let input = t(&values, &[height, width]);
            for (wh, ww) in [(1, 1), (2, 2), (2, 3), (3, 2)] {
                for (sy, sx) in [(1, 1), (2, 1), (1, 2)] {
                    let forward = match avg_pool2d(&input, wh, ww, sy, sx, 1, 1, 1, 1, LIMITS) {
                        Ok(value) => value,
                        Err(_) => continue,
                    };
                    let upstream_values: Vec<f64> =
                        (0..forward.len()).map(|i| (i as f64 % 5.0) - 2.0).collect();
                    let upstream = t(&upstream_values, forward.shape());
                    let backward = avg_pool2d_backward(
                        input.shape(),
                        wh,
                        ww,
                        sy,
                        sx,
                        1,
                        1,
                        1,
                        1,
                        &upstream,
                        LIMITS,
                    )
                    .unwrap();
                    close(dot(&forward, &upstream), dot(&input, &backward), 2e-12);
                }
            }
        }
    }
}

#[test]
fn average_pool2d_backward_matches_finite_differences() {
    let point = [0.2, -0.5, 1.0, 2.0, -1.5, 0.75];
    let upstream = t(&[1.0, -2.0, 0.5, 3.0], &[2, 2]);
    let gradient = avg_pool2d_backward(&[2, 3], 2, 2, 1, 1, 0, 1, 0, 0, &upstream, LIMITS).unwrap();
    let objective = |values: &[f64]| {
        let forward = avg_pool2d(&t(values, &[2, 3]), 2, 2, 1, 1, 0, 1, 0, 0, LIMITS).unwrap();
        dot(&forward, &upstream)
    };
    let h = 1e-6;
    for (index, actual) in gradient.cells().iter().enumerate() {
        let mut plus = point;
        let mut minus = point;
        plus[index] += h;
        minus[index] -= h;
        close(
            actual.get(),
            (objective(&plus) - objective(&minus)) / (2.0 * h),
            2e-9,
        );
    }
}

#[test]
fn max_pool2d_selects_source_order_tie_and_accumulates_overlap() {
    let input = t(&[5.0, 5.0, 1.0, 2.0, 4.0, 8.0, 3.0, 8.0, 8.0], &[3, 3]);
    assert_eq!(
        max_pool2d(&input, 2, 2, 1, 1, LIMITS).unwrap(),
        t(&[5.0, 8.0, 8.0, 8.0], &[2, 2])
    );
    let gradient = max_pool2d_backward(
        &input,
        2,
        2,
        1,
        1,
        &t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]),
        LIMITS,
    )
    .unwrap();
    assert_eq!(
        gradient,
        t(&[1.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 3.0, 0.0,], &[3, 3],)
    );
}

#[test]
fn max_pool2d_backward_matches_finite_difference_away_from_ties() {
    let point = [-3.0, 1.0, 5.0, 2.0, 8.0, -2.0, 0.0, 4.0, 7.0];
    let input = t(&point, &[3, 3]);
    let upstream = t(&[1.0, -2.0, 0.5, 3.0], &[2, 2]);
    let gradient = max_pool2d_backward(&input, 2, 2, 1, 1, &upstream, LIMITS).unwrap();
    let objective = |values: &[f64]| {
        dot(
            &max_pool2d(&t(values, &[3, 3]), 2, 2, 1, 1, LIMITS).unwrap(),
            &upstream,
        )
    };
    let h = 1e-6;
    for (index, actual) in gradient.cells().iter().enumerate() {
        let mut plus = point;
        let mut minus = point;
        plus[index] += h;
        minus[index] -= h;
        close(
            actual.get(),
            (objective(&plus) - objective(&minus)) / (2.0 * h),
            2e-9,
        );
    }
}

#[test]
fn pool2d_rejects_bad_window_stride_rank_and_upstream_shape() {
    let input = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        avg_pool2d(&input, 0, 2, 1, 1, 0, 0, 0, 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        avg_pool2d(&input, 2, 2, 0, 1, 0, 0, 0, 0, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        max_pool2d(&t(&[1.0, 2.0], &[2]), 1, 1, 1, 1, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        avg_pool2d_backward(&[2, 2], 2, 2, 1, 1, 0, 0, 0, 0, &t(&[1.0], &[1]), zero,)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        max_pool2d_backward(&input, 2, 2, 1, 1, &t(&[1.0], &[1]), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn pool_payload_budgets_are_charged_before_materialization() {
    let input1 = t(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let forward1 = avg_pool1d(&input1, 2, 1, 0, 0, LIMITS).unwrap();
    let bytes1 = forward1.len() * std::mem::size_of::<scarp::value::FiniteFloat>();
    assert_eq!(
        avg_pool1d(
            &input1,
            2,
            1,
            0,
            0,
            TensorLimits {
                max_steps: u64::MAX,
                max_vector_bytes: bytes1 - 1,
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );

    let input2 = t(&[1.0; 9], &[3, 3]);
    let forward2 = max_pool2d(&input2, 2, 2, 1, 1, LIMITS).unwrap();
    let bytes2 = forward2.len() * std::mem::size_of::<scarp::value::FiniteFloat>();
    assert_eq!(
        max_pool2d(
            &input2,
            2,
            2,
            1,
            1,
            TensorLimits {
                max_steps: u64::MAX,
                max_vector_bytes: bytes2 - 1,
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn average_pool_handles_extreme_finite_cancellation() {
    let input = t(&[f64::MAX, -f64::MAX, 1.0], &[3]);
    let result = avg_pool1d(&input, 3, 1, 0, 0, LIMITS).unwrap();
    assert_eq!(result, t(&[1.0 / 3.0], &[1]));

    let matrix = t(&[f64::MAX, -f64::MAX, 1.0, 0.0], &[2, 2]);
    let result = avg_pool2d(&matrix, 2, 2, 1, 1, 0, 0, 0, 0, LIMITS).unwrap();
    assert_eq!(result, t(&[0.25], &[1, 1]));
}

#[test]
fn maximum_vector_length_identity_pool_is_bounded() {
    let values = vec![2.0; MAX_VECTOR_LENGTH];
    let input = t(&values, &[MAX_VECTOR_LENGTH]);
    assert_eq!(avg_pool1d(&input, 1, 1, 0, 0, LIMITS).unwrap(), input);
    assert_eq!(max_pool1d(&input, 1, 1, LIMITS).unwrap(), input);
}

#[test]
fn visible_window_storage_does_not_expose_hidden_cells() {
    let storage = NumericVector::new(&[999.0, 1.0, 3.0, 5.0, 7.0, 999.0]).unwrap();
    let input = NumericTensor::from_vector(storage.window(1, 4).unwrap(), &[4]).unwrap();
    assert_eq!(
        avg_pool1d(&input, 2, 2, 0, 0, LIMITS).unwrap(),
        t(&[2.0, 6.0], &[2])
    );
    assert_eq!(
        max_pool1d(&input, 2, 2, LIMITS).unwrap(),
        t(&[3.0, 7.0], &[2])
    );
}

#[test]
fn generated_max_pool1d_matches_independent_reference() {
    for length in 1..10 {
        for window in 1..=length {
            for stride in 1..=3 {
                let values: Vec<f64> = (0..length)
                    .map(|i| ((i * 17 + 3) % 23) as f64 - 11.0)
                    .collect();
                let input = t(&values, &[length]);
                let output = max_pool1d(&input, window, stride, LIMITS).unwrap();
                let expected: Vec<f64> = (0..output.len())
                    .map(|out| {
                        values[out * stride..out * stride + window]
                            .iter()
                            .copied()
                            .fold(f64::NEG_INFINITY, f64::max)
                    })
                    .collect();
                assert_eq!(cells(&output), expected);
            }
        }
    }
}

#[test]
fn generated_average_pool2d_matches_independent_reference_without_padding() {
    for height in 1..6 {
        for width in 1..6 {
            let values: Vec<f64> = (0..height * width)
                .map(|i| (i as f64 % 13.0) - 6.0)
                .collect();
            let input = t(&values, &[height, width]);
            for wh in 1..=height {
                for ww in 1..=width {
                    let output = avg_pool2d(&input, wh, ww, 1, 1, 0, 0, 0, 0, LIMITS).unwrap();
                    let oh = height - wh + 1;
                    let ow = width - ww + 1;
                    assert_eq!(output.shape(), &[oh, ow]);
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let mut sum = 0.0;
                            for ky in 0..wh {
                                for kx in 0..ww {
                                    sum += values[(oy + ky) * width + ox + kx];
                                }
                            }
                            close(
                                output.cells()[oy * ow + ox].get(),
                                sum / (wh * ww) as f64,
                                1e-12,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn average_pool_recovers_finite_means_when_unscaled_sums_overflow() {
    let max = f64::MAX;
    for sign in [1.0, -1.0] {
        let a = t(&[sign * max, sign * max], &[2]);
        assert_eq!(
            avg_pool1d(&a, 2, 1, 0, 0, LIMITS).unwrap(),
            t(&[sign * max], &[1])
        );
        let b = t(&[sign * max, sign * max], &[1, 2]);
        assert_eq!(
            avg_pool2d(&b, 1, 2, 1, 1, 0, 0, 1, 1, LIMITS).unwrap(),
            t(
                &[sign * (max / 2.0), sign * max, sign * (max / 2.0)],
                &[1, 3]
            )
        );
    }
}

#[test]
fn average_pool_overflow_replay_preserves_subnormal_ties_to_even() {
    let max = f64::MAX;
    let least = f64::from_bits(1);
    for (units, rounded) in [(3, 0.0), (9, 2.0 * least)] {
        let cells = [max, max, -max, -max, units as f64 * least, 0.0];
        assert_eq!(
            avg_pool1d(&t(&cells, &[6]), 6, 1, 0, 0, LIMITS).unwrap(),
            t(&[rounded], &[1])
        );
        assert_eq!(
            avg_pool2d(&t(&cells, &[2, 3]), 2, 3, 1, 1, 0, 0, 0, 0, LIMITS).unwrap(),
            t(&[rounded], &[1, 1])
        );
    }
}

#[test]
fn average_pool_exact_replay_is_metered_without_a_second_buffer() {
    let a = t(&[f64::MAX; 2], &[2]);
    let limits = |max_steps| TensorLimits {
        max_steps,
        max_vector_bytes: 8,
    };
    let ordinary = t(&[2.0; 2], &[2]);
    assert_eq!(
        avg_pool1d(&ordinary, 2, 1, 0, 0, limits(10)).unwrap(),
        t(&[2.0], &[1])
    );
    assert_eq!(
        avg_pool1d(&a, 2, 1, 0, 0, limits(1_099)).unwrap_err().kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        avg_pool1d(&a, 2, 1, 0, 0, limits(1_100)).unwrap(),
        t(&[f64::MAX], &[1])
    );
}

#[test]
fn average_pool_adjoint_accumulates_subnormals_before_dividing() {
    let least = f64::from_bits(1);
    for sign in [1.0, -1.0] {
        let line = t(&[sign * least; 2], &[2]);
        assert_eq!(
            avg_pool1d_backward(&[3], 2, 1, 0, 0, &line, LIMITS).unwrap(),
            t(&[0.0, sign * least, 0.0], &[3])
        );
        let grid = t(&[sign * least; 4], &[2, 2]);
        assert_eq!(
            avg_pool2d_backward(&[3, 3], 2, 2, 1, 1, 0, 0, 0, 0, &grid, LIMITS).unwrap(),
            t(
                &[0.0, 0.0, 0.0, 0.0, sign * least, 0.0, 0.0, 0.0, 0.0],
                &[3, 3]
            )
        );
    }
}

#[test]
fn average_pool_adjoint_rescue_retains_work_and_output_quota_boundaries() {
    let limits = |max_steps| TensorLimits {
        max_steps,
        max_vector_bytes: 24,
    };
    let ordinary = t(&[2.0, 2.0], &[2]);
    assert_eq!(
        avg_pool1d_backward(&[3], 2, 1, 0, 0, &ordinary, limits(30)).unwrap(),
        t(&[1.0, 2.0, 1.0], &[3])
    );
    let least = f64::from_bits(1);
    let tiny = t(&[least; 2], &[2]);
    assert_eq!(
        avg_pool1d_backward(&[3], 2, 1, 0, 0, &tiny, limits(1_119))
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        avg_pool1d_backward(&[3], 2, 1, 0, 0, &tiny, limits(1_120)).unwrap(),
        t(&[0.0, least, 0.0], &[3])
    );

    // Division by one must not trigger the exact retry.
    assert_eq!(
        avg_pool1d_backward(&[2], 1, 1, 0, 0, &tiny, limits(10)).unwrap(),
        tiny
    );
}

#[test]
fn average_pool_adjoint_recovers_finite_results_after_divide_first_overflow() {
    let max = f64::MAX;
    let edge = 2.0 * (max / 3.0);
    let g = t(&[max; 3], &[3]);
    assert_eq!(
        avg_pool1d_backward(&[3], 3, 1, 1, 1, &g, LIMITS).unwrap(),
        t(&[edge, max, edge], &[3])
    );
    let opposite = t(&[max, -max, max], &[3]);
    assert_eq!(
        avg_pool1d_backward(&[3], 3, 1, 1, 1, &opposite, LIMITS).unwrap(),
        t(&[0.0, max / 3.0, 0.0], &[3])
    );
}
