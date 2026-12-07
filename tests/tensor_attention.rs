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
fn subnormal_keys_can_change_softmax_after_multiplication() {
    let tiny = f64::from_bits(4);
    let mut q = [0.0; 64];
    q[0] = f64::MAX;
    let mut key = [0.0; 128];
    key[0] = tiny;
    let q = t(&q, &[1, 64]);
    let key = t(&key, &[2, 64]);
    let value = t(&[1.0, 0.0], &[2, 1]);
    let result = scaled_dot_product_attention(&q, &key, &value, false, LIMITS).unwrap();
    let score = (f64::MAX / 8.0) * tiny;
    let expected = 1.0 / (1.0 + (-score).exp());
    assert!(expected > 0.5);
    assert_eq!(result.cells()[0].get(), expected);
}

#[test]
fn subnormal_query_and_key_entries_retain_finite_adjoints() {
    let tiny = f64::from_bits(4);
    let mut q = [0.0; 64];
    q[0] = tiny;
    let mut key = [0.0; 128];
    key[0] = tiny;
    let q = t(&q, &[1, 64]);
    let key = t(&key, &[2, 64]);
    let value = t(&[1.0, -1.0], &[2, 1]);
    let dy = t(&[f64::MAX], &[1, 1]);
    let (dq, dk, dv) =
        scaled_dot_product_attention_backward(&q, &key, &value, false, &dy, LIMITS).unwrap();
    // Both forward logits round to zero. The value dot products are +MAX
    // and -MAX, so the score adjoints are +MAX/2 and -MAX/2.
    let expected = (f64::MAX / 16.0) * tiny;
    assert!(expected > 0.0);
    assert_eq!(dq.cells()[0].get(), expected);
    assert_eq!(dk.cells()[0].get(), expected);
    assert_eq!(dk.cells()[64].get(), -expected);
    assert_eq!(dv, t(&[f64::MAX / 2.0, f64::MAX / 2.0], &[2, 1]));
}

#[test]
fn softmax_adjoint_scales_the_difference_when_only_the_difference_overflows() {
    let q = t(&[0.0], &[1, 1]);
    let key = t(&[-1.0, 0.0, 1.0], &[3, 1]);
    let value = t(&[f64::MAX, f64::MAX, -f64::MAX], &[3, 1]);
    let dy = t(&[1.0], &[1, 1]);
    let (dq, dk, dv) =
        scaled_dot_product_attention_backward(&q, &key, &value, false, &dy, LIMITS).unwrap();
    // Each weight is 1/3, so the weighted value is MAX/3. MAX/3 - (-MAX)
    // won't fit, but scaling by 1/3 first keeps all contributions finite.
    close(dq.cells()[0].get() / f64::MAX, -2.0 / 3.0);
    assert_eq!(dk, t(&[0.0, 0.0, 0.0], &[3, 1]));
    assert_eq!(dv, t(&[1.0 / 3.0; 3], &[3, 1]));
}

#[test]
fn scaled_attention_recovers_a_finite_score_after_individually_overflowing_products() {
    let q = t(&[f64::MAX, f64::MAX, 2.0, 0.0], &[1, 4]);
    let k = t(
        &[f64::MAX, -f64::MAX, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        &[2, 4],
    );
    let simplified_q = t(&[0.0, 0.0, 2.0, 0.0], &[1, 4]);
    let simplified_k = t(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[2, 4]);
    let v = t(&[1.0, 0.0], &[2, 1]);
    let expected = 1.0 / (1.0 + (-1.0_f64).exp());
    let output = scaled_dot_product_attention(&q, &k, &v, false, LIMITS).unwrap();
    assert_eq!(output, t(&[expected], &[1, 1]));
    assert_eq!(
        output,
        scaled_dot_product_attention(&simplified_q, &simplified_k, &v, false, LIMITS).unwrap()
    );
    let upstream = t(&[1.0], &[1, 1]);
    let (dq, dk, dv) =
        scaled_dot_product_attention_backward(&q, &k, &v, false, &upstream, LIMITS).unwrap();
    let (sq, sk, sv) = scaled_dot_product_attention_backward(
        &simplified_q,
        &simplified_k,
        &v,
        false,
        &upstream,
        LIMITS,
    )
    .unwrap();
    assert_eq!(dv, sv);
    assert_eq!(dq.cells()[2], sq.cells()[2]);
    assert_eq!(dk.cells()[2], sk.cells()[2]);
    assert_eq!(dk.cells()[6], sk.cells()[6]);
    assert!(dq.cells()[0].get() > 0.0);
    assert_eq!(dq.cells()[0].get(), -dq.cells()[1].get());
}

#[test]
fn exceptional_attention_score_still_enforces_finite_results_and_exact_work() {
    let q = t(&[f64::MAX, f64::MAX, 2.0, 0.0], &[1, 4]);
    let k = t(
        &[f64::MAX, -f64::MAX, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        &[2, 4],
    );
    let v = t(&[1.0, 0.0], &[2, 1]);
    let run = |steps, bytes| {
        scaled_dot_product_attention(
            &q,
            &k,
            &v,
            false,
            TensorLimits {
                max_steps: steps,
                max_vector_bytes: bytes,
            },
        )
    };
    assert!(run(1556, 24).is_ok());
    assert_eq!(run(1555, 24).unwrap_err().kind, Kind::ExecutionLimit);
    assert_eq!(run(1556, 23).unwrap_err().kind, Kind::VectorBudget);
    let impossible = t(&[f64::MAX, f64::MAX, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[2, 4]);
    assert_eq!(
        scaled_dot_product_attention(&q, &impossible, &v, false, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NonFiniteNumber,
    );
}

fn close_tail(actual: f64, expected: f64) {
    assert!(
        (actual / expected - 1.0).abs() < 8.0e-15,
        "tail {actual:e} != {expected:e}",
    );
}

#[test]
fn underflowing_attention_probability_preserves_forward_and_gradient_products() {
    assert_eq!((-800.0_f64).exp(), 0.0);
    let q = t(&[1.0, 0.0, 0.0, 0.0], &[1, 4]);
    let k = t(&[0.0, 0.0, 0.0, 0.0, -1600.0, f64::MAX, 0.0, 0.0], &[2, 4]);
    let v = t(&[0.0, f64::MAX], &[2, 1]);
    // Decimal reference: p = exp(-800)/(1+exp(-800)).
    let output = scaled_dot_product_attention(&q, &k, &v, false, LIMITS).unwrap();
    let pv = 6.593_712_959_512_199e-40;
    close_tail(output.cells()[0].get(), pv);
    let one = t(&[1.0], &[1, 1]);
    let (dq, dk, dv) =
        scaled_dot_product_attention_backward(&q, &k, &v, false, &one, LIMITS).unwrap();
    close_tail(dq.cells()[0].get(), -5.274_970_367_609_76e-37);
    close_tail(dq.cells()[1].get(), 5.926_736_260_283_881_5e268);
    close_tail(dk.cells()[0].get(), -3.296_856_479_756_099_7e-40);
    close_tail(dk.cells()[4].get(), 3.296_856_479_756_099_7e-40);
    assert_eq!(dv, t(&[1.0, 0.0], &[2, 1]));

    let unit_values = t(&[0.0, -1.0], &[2, 1]);
    let upstream = t(&[f64::MAX], &[1, 1]);
    let (dq, _, dv) =
        scaled_dot_product_attention_backward(&q, &k, &unit_values, false, &upstream, LIMITS)
            .unwrap();
    close_tail(dq.cells()[1].get(), -5.926_736_260_283_881_5e268);
    close_tail(dv.cells()[1].get(), pv);
    assert_eq!(dv.cells()[0].get(), f64::MAX);
}

#[test]
fn attention_tail_recovery_has_a_bounded_work_charge_and_no_extra_vector_storage() {
    let q = t(&[1.0, 0.0, 0.0, 0.0], &[1, 4]);
    let k = t(&[0.0, 0.0, 0.0, 0.0, -1600.0, f64::MAX, 0.0, 0.0], &[2, 4]);
    let v = t(&[0.0, f64::MAX], &[2, 1]);
    let g = t(&[1.0], &[1, 1]);
    let limits = |max_steps, max_vector_bytes| TensorLimits {
        max_steps,
        max_vector_bytes,
    };
    assert!(scaled_dot_product_attention(&q, &k, &v, false, limits(42, 24)).is_ok());
    assert_eq!(
        scaled_dot_product_attention(&q, &k, &v, false, limits(41, 24))
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit,
    );
    assert!(scaled_dot_product_attention_backward(&q, &k, &v, false, &g, limits(248, 144)).is_ok());
    assert_eq!(
        scaled_dot_product_attention_backward(&q, &k, &v, false, &g, limits(247, 144))
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit,
    );
    assert_eq!(
        scaled_dot_product_attention_backward(&q, &k, &v, false, &g, limits(248, 143))
            .unwrap_err()
            .kind,
        Kind::VectorBudget,
    );
}
