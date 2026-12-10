use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::tensor::{
        attention::{scaled_dot_product_attention, scaled_dot_product_attention_backward},
        TensorLimits,
    },
    value::NumericTensor,
};

const LIMITS: TensorLimits = TensorLimits {
    max_steps: 20_000_000,
    max_vector_bytes: 4_000_000,
};

fn t(values: &[f64], shape: &[usize]) -> NumericTensor {
    NumericTensor::new(values, shape).unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-7 * b.abs().max(1.0), "{a} != {b}");
}

fn dot(a: &NumericTensor, b: &NumericTensor) -> f64 {
    a.cells()
        .iter()
        .zip(b.cells())
        .map(|(x, y)| x.get() * y.get())
        .sum()
}

#[test]
fn uniform_logits_average_value_rows() {
    let q = t(&[0.0, 0.0, 0.0, 0.0], &[2, 2]);
    let k = t(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    let v = t(&[2.0, 4.0, 6.0, 8.0], &[2, 2]);
    assert_eq!(
        scaled_dot_product_attention(&q, &k, &v, false, LIMITS).unwrap(),
        t(&[4.0, 6.0, 4.0, 6.0], &[2, 2])
    );
}

#[test]
fn causal_attention_masks_future_rows() {
    let q = t(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    let k = q.clone();
    let v = t(&[10.0, 1.0, 20.0, 2.0], &[2, 2]);
    let y = scaled_dot_product_attention(&q, &k, &v, true, LIMITS).unwrap();
    assert_eq!(&y.cells()[..2], t(&[10.0, 1.0], &[1, 2]).cells());
    assert!(y.cells()[2].get() > 10.0 && y.cells()[2].get() < 20.0);
}

#[test]
fn stable_softmax_handles_extreme_finite_scores() {
    let q = t(&[f64::MAX / 4.0], &[1, 1]);
    let k = t(&[1.0, -1.0], &[2, 1]);
    let v = t(&[3.0, 7.0], &[2, 1]);
    let y = scaled_dot_product_attention(&q, &k, &v, false, LIMITS).unwrap();
    assert_eq!(y, t(&[3.0], &[1, 1]));
}

#[test]
fn zero_value_depth_preserves_output_shape() {
    let q = t(&[1.0, 2.0], &[1, 2]);
    let k = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let v = t(&[], &[2, 0]);
    assert_eq!(
        scaled_dot_product_attention(&q, &k, &v, false, LIMITS).unwrap(),
        t(&[], &[1, 0])
    );
}

#[test]
fn zero_queries_are_valid_without_keys() {
    let q = t(&[], &[0, 3]);
    let k = t(&[], &[0, 3]);
    let v = t(&[], &[0, 2]);
    assert_eq!(
        scaled_dot_product_attention(&q, &k, &v, false, LIMITS).unwrap(),
        t(&[], &[0, 2])
    );
}

#[test]
fn nonempty_queries_require_keys_and_positive_depth() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        scaled_dot_product_attention(
            &t(&[], &[1, 0]),
            &t(&[], &[0, 0]),
            &t(&[], &[0, 1]),
            false,
            zero
        )
        .unwrap_err()
        .kind,
        Kind::NumericDomain
    );
    assert_eq!(
        scaled_dot_product_attention(
            &t(&[1.0], &[1, 1]),
            &t(&[], &[0, 1]),
            &t(&[], &[0, 1]),
            false,
            zero
        )
        .unwrap_err()
        .kind,
        Kind::NumericDomain
    );
}

#[test]
fn shape_mismatches_are_rejected_before_work() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let q = t(&[1.0, 2.0], &[1, 2]);
    let k = t(&[1.0, 2.0, 3.0], &[1, 3]);
    let v = t(&[1.0], &[1, 1]);
    assert_eq!(
        scaled_dot_product_attention(&q, &k, &v, false, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    let k = t(&[1.0, 2.0], &[1, 2]);
    let bad_v = t(&[1.0, 2.0], &[2, 1]);
    assert_eq!(
        scaled_dot_product_attention(&q, &k, &bad_v, false, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn causal_requires_square_sequence_geometry() {
    let zero = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        scaled_dot_product_attention(
            &t(&[1.0, 2.0], &[1, 2]),
            &t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]),
            &t(&[1.0, 2.0], &[2, 1]),
            true,
            zero
        )
        .unwrap_err()
        .kind,
        Kind::VectorLength
    );
}

#[test]
fn backward_shapes_match_all_three_inputs() {
    let q = t(&[1.0, 0.5, -1.0, 2.0], &[2, 2]);
    let k = t(&[0.25, 1.0, 2.0, -0.5, 1.5, 0.75], &[3, 2]);
    let v = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
    let upstream = t(&[0.5, -1.0, 2.0, 0.25], &[2, 2]);
    let (dq, dk, dv) =
        scaled_dot_product_attention_backward(&q, &k, &v, false, &upstream, LIMITS).unwrap();
    assert_eq!(dq.shape(), q.shape());
    assert_eq!(dk.shape(), k.shape());
    assert_eq!(dv.shape(), v.shape());
}

#[test]
fn backward_matches_finite_differences_for_query_key_and_value() {
    let q_values = [0.5, -1.0, 1.5, 0.25];
    let k_values = [1.0, 0.5, -0.25, 2.0, 0.75, -1.5];
    let v_values = [2.0, -1.0, 0.5, 3.0, -2.0, 1.0];
    let q = t(&q_values, &[2, 2]);
    let k = t(&k_values, &[3, 2]);
    let v = t(&v_values, &[3, 2]);
    let upstream = t(&[0.75, -1.0, 0.5, 2.0], &[2, 2]);
    let (dq, dk, dv) =
        scaled_dot_product_attention_backward(&q, &k, &v, false, &upstream, LIMITS).unwrap();
    let h = 1e-6;
    let objective = |qv: &[f64], kv: &[f64], vv: &[f64]| {
        dot(
            &scaled_dot_product_attention(
                &t(qv, &[2, 2]),
                &t(kv, &[3, 2]),
                &t(vv, &[3, 2]),
                false,
                LIMITS,
            )
            .unwrap(),
            &upstream,
        )
    };
    for index in 0..q_values.len() {
        let mut plus = q_values;
        let mut minus = q_values;
        plus[index] += h;
        minus[index] -= h;
        close(
            dq.cells()[index].get(),
            (objective(&plus, &k_values, &v_values) - objective(&minus, &k_values, &v_values))
                / (2.0 * h),
        );
    }
    for index in 0..k_values.len() {
        let mut plus = k_values;
        let mut minus = k_values;
        plus[index] += h;
        minus[index] -= h;
        close(
            dk.cells()[index].get(),
            (objective(&q_values, &plus, &v_values) - objective(&q_values, &minus, &v_values))
                / (2.0 * h),
        );
    }
    for index in 0..v_values.len() {
        let mut plus = v_values;
        let mut minus = v_values;
        plus[index] += h;
        minus[index] -= h;
        close(
            dv.cells()[index].get(),
            (objective(&q_values, &k_values, &plus) - objective(&q_values, &k_values, &minus))
                / (2.0 * h),
        );
    }
}

#[test]
fn causal_backward_matches_finite_differences() {
    let q_values = [0.5, -1.0, 1.5, 0.25];
    let k_values = [1.0, 0.5, -0.25, 2.0];
    let v_values = [2.0, -1.0, 0.5, 3.0];
    let q = t(&q_values, &[2, 2]);
    let k = t(&k_values, &[2, 2]);
    let v = t(&v_values, &[2, 2]);
    let upstream = t(&[0.75, -1.0, 0.5, 2.0], &[2, 2]);
    let (dq, _, _) =
        scaled_dot_product_attention_backward(&q, &k, &v, true, &upstream, LIMITS).unwrap();
    let h = 1e-6;
    for index in 0..q_values.len() {
        let mut plus = q_values;
        let mut minus = q_values;
        plus[index] += h;
        minus[index] -= h;
        let objective = |qv: &[f64]| {
            dot(
                &scaled_dot_product_attention(&t(qv, &[2, 2]), &k, &v, true, LIMITS).unwrap(),
                &upstream,
            )
        };
        close(
            dq.cells()[index].get(),
            (objective(&plus) - objective(&minus)) / (2.0 * h),
        );
    }
}

#[test]
fn zero_upstream_produces_zero_gradients() {
    let q = t(&[1.0, 2.0], &[1, 2]);
    let k = t(&[2.0, 3.0, 4.0, 5.0], &[2, 2]);
    let v = t(&[1.0, -1.0, 2.0, -2.0], &[2, 2]);
    let upstream = t(&[0.0, 0.0], &[1, 2]);
    let (dq, dk, dv) =
        scaled_dot_product_attention_backward(&q, &k, &v, false, &upstream, LIMITS).unwrap();
    assert_eq!(dq, t(&[0.0, 0.0], &[1, 2]));
    assert_eq!(dk, t(&[0.0; 4], &[2, 2]));
    assert_eq!(dv, t(&[0.0; 4], &[2, 2]));
}

#[test]
fn backward_rejects_upstream_shape_before_budget() {
    let q = t(&[1.0, 2.0], &[1, 2]);
    let k = t(&[1.0, 2.0], &[1, 2]);
    let v = t(&[3.0], &[1, 1]);
    let wrong = t(&[1.0], &[1]);
    assert_eq!(
        scaled_dot_product_attention_backward(
            &q,
            &k,
            &v,
            false,
            &wrong,
            TensorLimits {
                max_steps: 0,
                max_vector_bytes: 0
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorLength
    );
}

#[test]
fn execution_and_payload_limits_are_independent() {
    let q = t(&[1.0, 2.0], &[1, 2]);
    let k = t(&[1.0, 2.0], &[1, 2]);
    let v = t(&[3.0], &[1, 1]);
    assert_eq!(
        scaled_dot_product_attention(
            &q,
            &k,
            &v,
            false,
            TensorLimits {
                max_steps: 0,
                max_vector_bytes: 1_000
            },
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        scaled_dot_product_attention(
            &q,
            &k,
            &v,
            false,
            TensorLimits {
                max_steps: 1_000,
                max_vector_bytes: 0
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn generated_small_attention_cases_are_finite() {
    for queries in 1..5 {
        for keys in 1..5 {
            for depth in 1..4 {
                let q = t(
                    &(0..queries * depth)
                        .map(|i| (i % 7) as f64 / 5.0 - 0.5)
                        .collect::<Vec<_>>(),
                    &[queries, depth],
                );
                let k = t(
                    &(0..keys * depth)
                        .map(|i| (i % 5) as f64 / 4.0 - 0.25)
                        .collect::<Vec<_>>(),
                    &[keys, depth],
                );
                let v = t(
                    &(0..keys * 2)
                        .map(|i| i as f64 / 3.0 - 1.0)
                        .collect::<Vec<_>>(),
                    &[keys, 2],
                );
                let y = scaled_dot_product_attention(&q, &k, &v, false, LIMITS).unwrap();
                assert_eq!(y.shape(), &[queries, 2]);
                assert!(y.cells().iter().all(|value| value.get().is_finite()));
            }
        }
    }
}

#[test]
fn attention_backward_keeps_a_finite_weighted_score_gap() {
    let max = f64::MAX;
    let log_three = 3.0_f64.ln();
    let q = t(&[1.0], &[1, 1]);
    let k = t(&[log_three, 0.0], &[2, 1]);
    let upstream = t(&[1.0], &[1, 1]);
    for sign in [-1.0, 1.0] {
        let values = t(&[sign * max, -sign * max], &[2, 1]);
        let (dq, dk, dv) =
            scaled_dot_product_attention_backward(&q, &k, &values, false, &upstream, LIMITS)
                .unwrap();
        // With scores (ln 3, 0), probabilities are (3/4, 1/4).
        // The analytic score adjoints are (3/8 MAX, -3/8 MAX).
        let expected = sign * (max * 0.375);
        assert!((dq.cells()[0].get() / expected / log_three - 1.0).abs() < 1e-14);
        assert!((dk.cells()[0].get() / expected - 1.0).abs() < 1e-14);
        assert!((dk.cells()[1].get() / -expected - 1.0).abs() < 1e-14);
        close(dv.cells()[0].get(), 0.75);
        close(dv.cells()[1].get(), 0.25);
    }
}

#[test]
fn attention_zero_probability_does_not_turn_wide_gap_into_nan() {
    let q = t(&[1.0], &[1, 1]);
    let k = t(&[850.0, 0.0], &[2, 1]);
    let values = t(&[f64::MAX, -f64::MAX], &[2, 1]);
    let upstream = t(&[1.0], &[1, 1]);
    let (dq, dk, dv) =
        scaled_dot_product_attention_backward(&q, &k, &values, false, &upstream, LIMITS).unwrap();
    assert_eq!(dq, t(&[0.0], &[1, 1]));
    assert_eq!(dk, t(&[0.0, 0.0], &[2, 1]));
    assert_eq!(dv, t(&[1.0, 0.0], &[2, 1]));
}

#[test]
fn attention_rejects_oversized_inferred_output_before_charging_it() {
    let width = scarp::value::MAX_VECTOR_LENGTH / 2 + 1;
    let query = t(&[0.0, 0.0], &[2, 1]);
    let key = t(&[0.0], &[1, 1]);
    let value = t(&vec![0.0; width], &[1, width]);
    assert_eq!(
        scaled_dot_product_attention(
            &query,
            &key,
            &value,
            false,
            TensorLimits {
                max_steps: 0,
                max_vector_bytes: 0
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorLength,
    );
}

#[test]
fn batched_attention_and_gradients_equal_independent_plane_evaluations() {
    let payload = |n, salt| -> Vec<f64> {
        (0..n)
            .map(|i| ((13 * i + salt) % 23) as f64 / 8.0 - 1.0)
            .collect()
    };
    for causal in [false, true] {
        for batches in 1..=4 {
            for queries in 1..=3 {
                for depth in 1..=4 {
                    let keys = if causal { queries } else { queries + 1 };
                    let width = 2;
                    let q = payload(batches * queries * depth, 1);
                    let k = payload(batches * keys * depth, 2);
                    let v = payload(batches * keys * width, 3);
                    let g = payload(batches * queries * width, 4);
                    let qb = t(&q, &[batches, queries, depth]);
                    let kb = t(&k, &[batches, keys, depth]);
                    let vb = t(&v, &[batches, keys, width]);
                    let gb = t(&g, &[batches, queries, width]);
                    let output =
                        scaled_dot_product_attention(&qb, &kb, &vb, causal, LIMITS).unwrap();
                    let batch_grad =
                        scaled_dot_product_attention_backward(&qb, &kb, &vb, causal, &gb, LIMITS)
                            .unwrap();
                    assert_eq!(output.shape(), &[batches, queries, width]);
                    assert_eq!(batch_grad.0.shape(), qb.shape());
                    assert_eq!(batch_grad.1.shape(), kb.shape());
                    assert_eq!(batch_grad.2.shape(), vb.shape());

                    for batch in 0..batches {
                        let plane = |data: &[f64], rows, cols| {
                            let cells = rows * cols;
                            t(&data[batch * cells..(batch + 1) * cells], &[rows, cols])
                        };
                        let q = plane(&q, queries, depth);
                        let k = plane(&k, keys, depth);
                        let v = plane(&v, keys, width);
                        let g = plane(&g, queries, width);
                        let expected =
                            scaled_dot_product_attention(&q, &k, &v, causal, LIMITS).unwrap();
                        assert_eq!(output.slice_first(batch).unwrap(), expected);
                        let (dq, dk, dv) =
                            scaled_dot_product_attention_backward(&q, &k, &v, causal, &g, LIMITS)
                                .unwrap();
                        for (actual, expected) in [
                            (&batch_grad.0, dq),
                            (&batch_grad.1, dk),
                            (&batch_grad.2, dv),
                        ] {
                            assert_eq!(actual.slice_first(batch).unwrap(), expected);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn batched_scratch_is_reused_and_work_constrains_the_number_of_planes() {
    let q = t(&[0.0; 4], &[2, 2, 1]);
    let v = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2, 1]);
    let limit = |steps, bytes| TensorLimits {
        max_steps: steps,
        max_vector_bytes: bytes,
    };
    let f = |limits| scaled_dot_product_attention(&q, &q, &v, false, limits);
    let d = |limits| scaled_dot_product_attention_backward(&q, &q, &v, false, &v, limits);
    assert_eq!(
        f(limit(96, 48)).unwrap(),
        t(&[1.5, 1.5, 3.5, 3.5], &[2, 2, 1])
    );
    assert_eq!(f(limit(95, 48)).unwrap_err().kind, Kind::ExecutionLimit);
    assert_eq!(f(limit(96, 47)).unwrap_err().kind, Kind::VectorBudget);
    assert!(d(limit(208, 128)).is_ok());
    assert_eq!(d(limit(207, 128)).unwrap_err().kind, Kind::ExecutionLimit);
    assert_eq!(d(limit(208, 127)).unwrap_err().kind, Kind::VectorBudget);
}

#[test]
fn zero_batch_preserves_large_inactive_dimensions_and_uses_no_workspace() {
    let max = scarp::value::MAX_VECTOR_LENGTH;
    let q = t(&[], &[0, max, 0]);
    let k = t(&[], &[0, max, 0]);
    let v = t(&[], &[0, max, max]);
    let no_work = TensorLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let output = scaled_dot_product_attention(&q, &k, &v, true, no_work).unwrap();
    assert_eq!(output.shape(), &[0, max, max]);
    let grad = scaled_dot_product_attention_backward(&q, &k, &v, true, &output, no_work).unwrap();
    assert_eq!(grad, (q, k, v));
}

#[test]
fn batched_geometry_rejects_incompatible_planes_and_mixed_ranks() {
    let q = t(&[0.0, 0.0], &[2, 1, 1]);
    let k = t(&[0.0], &[1, 1, 1]);
    let v = t(&[1.0, 2.0], &[2, 1, 1]);
    let wrong_batch = scaled_dot_product_attention(&q, &k, &v, false, LIMITS).unwrap_err();
    assert_eq!(wrong_batch.kind, Kind::VectorLength);
    assert!(wrong_batch.message.contains("equal batch counts"));
    let k = t(&[0.0, 0.0], &[2, 1]);
    assert_eq!(
        scaled_dot_product_attention(&q, &k, &v, false, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}
