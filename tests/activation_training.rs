use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::{self, Builtin},
    value::{NumericVector, Value, MAX_VECTOR_LENGTH},
    RunError,
};

fn v(values: &[f64]) -> Value {
    Value::Vector(NumericVector::new(values).unwrap())
}

fn f(value: f64) -> Value {
    Value::Float(scarp::value::FiniteFloat::new(value).unwrap())
}

fn call(kernel: Builtin, args: &[Value]) -> Value {
    numeric::evaluate(kernel, args, u64::MAX).unwrap()
}

fn elements(value: &Value) -> Vec<f64> {
    value
        .as_vector()
        .unwrap()
        .as_slice()
        .iter()
        .map(|v| v.get())
        .collect()
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

#[test]
fn relu_backward_selects_positive_inputs_and_zero_subgradient() {
    assert_eq!(
        call(
            Builtin::ReluBackward,
            &[v(&[-2.0, -0.0, 0.0, 2.0]), v(&[3.0, 4.0, 5.0, -6.0])]
        ),
        v(&[0.0, 0.0, 0.0, -6.0])
    );
}

#[test]
fn smooth_gradients_at_zero_are_exact() {
    for (kernel, expected) in [
        (Builtin::SigmoidBackward, 0.5),
        (Builtin::TanhBackward, 2.0),
        (Builtin::SoftplusBackward, 1.0),
    ] {
        close(
            elements(&call(kernel, &[v(&[0.0]), v(&[2.0])]))[0],
            expected,
            2e-15,
        );
    }
}

#[test]
fn positive_saturation_preserves_derivative_tails() {
    for kernel in [Builtin::SigmoidBackward, Builtin::TanhBackward] {
        let result = call(kernel, &[v(&[-40.0, 40.0]), v(&[1.0, 1.0])]);
        let values = elements(&result);
        assert!(values[0] > 0.0);
        assert_eq!(values[0], values[1]);
    }
    let result = call(
        Builtin::TanhBackward,
        &[v(&[f64::MAX, -f64::MAX]), v(&[1.0, 1.0])],
    );
    assert_eq!(result, v(&[0.0, 0.0]));
}

#[test]
fn activation_vjps_match_central_finite_differences() {
    let x = [-3.0, -0.5, 0.75, 3.0];
    let g = [2.0, -1.0, 4.0, -3.0];
    let step = 1e-5;
    for (forward, backward) in [
        (Builtin::Relu, Builtin::ReluBackward),
        (Builtin::Sigmoid, Builtin::SigmoidBackward),
        (Builtin::Tanh, Builtin::TanhBackward),
        (Builtin::Softplus, Builtin::SoftplusBackward),
        (Builtin::Softmax, Builtin::SoftmaxBackward),
    ] {
        let actual = elements(&call(backward, &[v(&x), v(&g)]));
        for (i, actual) in actual.into_iter().enumerate() {
            let mut plus = x;
            let mut minus = x;
            plus[i] += step;
            minus[i] -= step;
            let objective = |input: &[f64]| {
                call(Builtin::Dot, &[call(forward, &[v(input)]), v(&g)])
                    .as_float()
                    .unwrap()
            };
            let expected = (objective(&plus) - objective(&minus)) / (2.0 * step);
            close(actual, expected, 2e-8);
        }
    }
}

#[test]
fn softmax_backward_matches_uniform_case_and_annihilates_constants() {
    assert_eq!(
        call(Builtin::SoftmaxBackward, &[v(&[0.0, 0.0]), v(&[1.0, -1.0])]),
        v(&[0.5, -0.5])
    );
    assert_eq!(
        call(
            Builtin::SoftmaxBackward,
            &[v(&[1.0, 2.0, 3.0]), v(&[f64::MAX; 3])]
        ),
        v(&[0.0; 3])
    );
    assert_eq!(
        call(Builtin::SoftmaxBackward, &[v(&[f64::MAX]), v(&[-f64::MAX])]),
        v(&[0.0])
    );
}

#[test]
fn softmax_backward_handles_extreme_logits_and_gradients() {
    assert_eq!(
        call(
            Builtin::SoftmaxBackward,
            &[v(&[-f64::MAX, f64::MAX]), v(&[f64::MAX, -f64::MAX])]
        ),
        v(&[0.0, 0.0])
    );
    let result = call(
        Builtin::SoftmaxBackward,
        &[v(&[0.0; 4]), v(&[f64::MAX, f64::MAX, f64::MAX, -f64::MAX])],
    );
    let values = elements(&result);
    for value in &values[..3] {
        close(*value / f64::MAX, 0.125, 1e-15);
    }
    close(values[3] / f64::MAX, -0.375, 1e-15);
}

#[test]
fn concentrated_softmax_keeps_the_dominant_derivative_and_exact_quotas() {
    let first = [0.0_f64, -40.0, -75.0];
    let second = [1.0_f64, -1.0, 2.0];
    for shift in 0..3 {
        let mut logits = first;
        let mut upstream = second;
        logits.rotate_right(shift);
        upstream.rotate_right(shift);
        let xs = NumericVector::new(&[f64::MAX, logits[0], logits[1], logits[2]]).unwrap();
        let gs = NumericVector::new(&[f64::MAX, upstream[0], upstream[1], upstream[2]]).unwrap();
        let args = [
            Value::Vector(xs.window(1, 3).unwrap()),
            Value::Vector(gs.window(1, 3).unwrap()),
        ];
        let exact =
            numeric::evaluate_with_vector_limit(Builtin::SoftmaxBackward, &args, 36, 24).unwrap();
        let mut result = elements(&exact);
        result.rotate_left(shift);
        assert_eq!(result[0], -result[1] - result[2]);
        assert!(result[0] > 0.0);
        assert!((result[0] / 8.496708510583176e-18_f64 - 1.0).abs() < 6.0e-16);
        assert_eq!(
            numeric::evaluate_with_vector_limit(Builtin::SoftmaxBackward, &args, 35, 24)
                .unwrap_err()
                .kind,
            Kind::ExecutionLimit
        );
        assert_eq!(
            numeric::evaluate_with_vector_limit(Builtin::SoftmaxBackward, &args, 36, 23)
                .unwrap_err()
                .kind,
            Kind::VectorBudget
        );
    }
}

#[test]
fn concentrated_softmax_conserves_extreme_gradient_tails() {
    let out = call(
        Builtin::SoftmaxBackward,
        &[
            v(&[-f64::MAX, -40.0, 0.0]),
            v(&[f64::MAX, f64::MAX, -f64::MAX]),
        ],
    );
    let grad = elements(&out);
    assert_eq!(grad[0], 0.0);
    assert!(grad[1].is_finite() && grad[1] > 0.0);
    assert_eq!(grad[2], -grad[1]);
    assert!((grad[1] / f64::MAX / (2.0 * (-40.0_f64).exp()) - 1.0).abs() < 5e-16);
}

#[test]
fn sgd_step_matches_composed_kernels_and_preserves_inputs() {
    let weights = v(&[2.0, -4.0]);
    let gradients = v(&[1.0, -2.0]);
    let before = weights.clone();
    let rate = f(0.125);
    let result = call(
        Builtin::SgdStep,
        &[weights.clone(), gradients.clone(), rate.clone()],
    );
    let delta = call(Builtin::Scale, &[gradients.clone(), rate]);
    assert_eq!(result, call(Builtin::VectorSub, &[weights.clone(), delta]));
    assert_eq!(result, v(&[1.875, -3.75]));
    assert_eq!(weights, before);
    assert_eq!(
        call(Builtin::SgdStep, &[weights.clone(), gradients, f(0.0)]),
        weights
    );
}

#[test]
fn invalid_shapes_domains_and_argument_types_precede_work() {
    for kernel in [
        Builtin::ReluBackward,
        Builtin::SigmoidBackward,
        Builtin::TanhBackward,
        Builtin::SoftplusBackward,
        Builtin::SoftmaxBackward,
    ] {
        assert_eq!(
            numeric::evaluate(kernel, &[v(&[1.0]), v(&[])], 0)
                .unwrap_err()
                .kind,
            Kind::VectorLength
        );
        assert_eq!(
            numeric::evaluate(kernel, &[v(&[]), f(0.0)], 0)
                .unwrap_err()
                .kind,
            Kind::TypeMismatch
        );
    }
    assert_eq!(
        numeric::evaluate(Builtin::SoftmaxBackward, &[v(&[]), v(&[])], 0)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
    assert_eq!(
        numeric::evaluate(Builtin::SgdStep, &[v(&[]), v(&[]), f(-1.0)], 0)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
    assert_eq!(
        numeric::evaluate(Builtin::SgdStep, &[v(&[1.0]), v(&[]), f(0.5)], 0)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn work_and_payload_boundaries_are_exact_for_all_primitives() {
    let a = v(&[1.0, -2.0]);
    let b = v(&[3.0, 4.0]);
    for (kernel, args, work) in [
        (Builtin::ReluBackward, vec![a.clone(), b.clone()], 2),
        (Builtin::SigmoidBackward, vec![a.clone(), b.clone()], 12),
        (Builtin::TanhBackward, vec![a.clone(), b.clone()], 12),
        (Builtin::SoftplusBackward, vec![a.clone(), b.clone()], 12),
        (Builtin::SoftmaxBackward, vec![a.clone(), b.clone()], 24),
        (Builtin::SgdStep, vec![a, b, f(0.5)], 4),
    ] {
        let before = args.clone();
        numeric::evaluate_with_vector_limit(kernel, &args, work, 16).unwrap();
        assert_eq!(
            numeric::evaluate_with_vector_limit(kernel, &args, work - 1, 16)
                .unwrap_err()
                .kind,
            Kind::ExecutionLimit
        );
        assert_eq!(
            numeric::evaluate_with_vector_limit(kernel, &args, work, 15)
                .unwrap_err()
                .kind,
            Kind::VectorBudget
        );
        assert_eq!(args, before);
    }
}

#[test]
fn empty_elementwise_gradients_charge_one_step_and_no_payload() {
    for kernel in [
        Builtin::ReluBackward,
        Builtin::SigmoidBackward,
        Builtin::TanhBackward,
        Builtin::SoftplusBackward,
        Builtin::SgdStep,
    ] {
        let mut args = vec![v(&[]), v(&[])];
        if kernel == Builtin::SgdStep {
            args.push(f(1.0));
        }
        assert_eq!(
            numeric::evaluate_with_vector_limit(kernel, &args, 1, 0).unwrap(),
            v(&[])
        );
        assert_eq!(
            numeric::evaluate(kernel, &args, 0).unwrap_err().kind,
            Kind::ExecutionLimit
        );
    }
}

#[test]
fn windows_and_maximum_length_remain_bounded() {
    let a = NumericVector::new(&[999.0, -1.0, 2.0, 999.0]).unwrap();
    let b = NumericVector::new(&[999.0, 3.0, 4.0, 999.0]).unwrap();
    assert_eq!(
        call(
            Builtin::ReluBackward,
            &[
                Value::Vector(a.window(1, 2).unwrap()),
                Value::Vector(b.window(1, 2).unwrap())
            ]
        ),
        v(&[0.0, 4.0])
    );
    let a = v(&vec![1.0; MAX_VECTOR_LENGTH]);
    let b = v(&vec![2.0; MAX_VECTOR_LENGTH]);
    assert_eq!(
        call(Builtin::SgdStep, &[a, b, f(0.5)]),
        v(&vec![0.0; MAX_VECTOR_LENGTH])
    );
}

#[test]
fn nonfinite_sgd_update_discards_pending_source_output() {
    for source in [
        "print(1); print(sgd_step([0.0], [1e308], 2.0));",
        "print(1); print(sgd_step([-1e308], [1e308], 1.0));",
    ] {
        let expected = scarp::check(source).unwrap_err();
        assert_eq!(expected.kind, Kind::NonFiniteNumber);
        let mut out = Vec::new();
        let RunError::Diagnostic(actual) = scarp::run(source, &mut out).unwrap_err() else {
            panic!("expected diagnostic");
        };
        assert_eq!(expected, actual);
        assert!(out.is_empty());
    }
}

#[test]
fn source_signatures_and_training_example_execute() {
    let source = include_str!("../examples/two_layer_training.srp");
    let expected = include_str!("../examples/two_layer_training.stdout");
    let mut out = Vec::new();
    scarp::check(source).unwrap();
    scarp::run(source, &mut out).unwrap();
    assert_eq!(String::from_utf8(out).unwrap(), expected);
}

#[test]
fn confident_softmax_keeps_both_tail_gradients() {
    // Independent two-class Jacobian: p0*p1*(g0-g1), with opposite sign
    // for the other output. Computing p0 as 1.0 is harmless in this oracle,
    // but subtracting the rounded weighted mean from g0 is not.
    for gap in [40.0_f64, 100.0, 700.0, 740.0] {
        let tail = (-gap).exp();
        let result = elements(&call(
            Builtin::SoftmaxBackward,
            &[v(&[gap, 0.0]), v(&[1.0, 0.0])],
        ));
        assert!(result[0] > 0.0, "vanishing dominant gradient at {gap}");
        assert_eq!(result, [tail, -tail]);
        let permuted = elements(&call(
            Builtin::SoftmaxBackward,
            &[v(&[0.0, gap]), v(&[0.0, 1.0])],
        ));
        assert_eq!(permuted, [-tail, tail]);
        let translated = elements(&call(
            Builtin::SoftmaxBackward,
            &[v(&[gap, 0.0]), v(&[10.0, 9.0])],
        ));
        assert_eq!(translated, result);
    }
}

#[test]
fn softmax_backward_preserves_adjacent_upstream_values() {
    let anchor = 2.0_f64.powi(900);
    let next = f64::from_bits(anchor.to_bits() + 1);
    let delta = next - anchor;
    for gap in [0.0_f64, 1.0, 20.0, 40.0] {
        let tail = (-gap).exp();
        let p = 1.0 / (1.0 + tail);
        let q = tail / (1.0 + tail);
        let expected = p * q * delta;
        let result = elements(&call(
            Builtin::SoftmaxBackward,
            &[v(&[gap, 0.0]), v(&[next, anchor])],
        ));
        for (actual, expected) in result.into_iter().zip([expected, -expected]) {
            assert!((actual / expected - 1.0).abs() <= 4e-15);
        }
    }
}

#[test]
fn softmax_backward_extreme_center_uses_absolute_fallback() {
    // The chosen anchor is MAX and its weighted centered difference is
    // -1.5*MAX (unrepresentable), but the VJP is finite in every position.
    let result = elements(&call(
        Builtin::SoftmaxBackward,
        &[
            v(&[0.0; 4]),
            v(&[f64::MAX, -f64::MAX, -f64::MAX, -f64::MAX]),
        ],
    ));
    for (actual, expected) in result.into_iter().zip([0.375, -0.125, -0.125, -0.125]) {
        assert!((actual / f64::MAX - expected).abs() <= 4e-15);
    }
}

#[test]
fn source_softmax_backward_keeps_the_dominant_tail() {
    // Verify compilation, checking and the ordinary source execution entry
    // point; a host-only kernel test would not detect dispatch regressions.
    let source = "print(softmax_backward([40.0,0.0],[1.0,0.0]));";
    scarp::compile(source).unwrap();
    scarp::check(source).unwrap();
    let mut output = Vec::new();
    scarp::run(source, &mut output).unwrap();
    let printed = String::from_utf8(output).unwrap();
    let values: Vec<f64> = printed
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    assert_eq!(values.len(), 2);
    assert!(values[0] > 0.0);
    assert_eq!(values[0], -values[1]);
}

#[test]
fn softmax_backward_retains_small_values_when_huge_gradients_cancel() {
    // Uniform softmax, exact mean = 1/4. Shifting every gradient by MAX
    // rounds the two small gradients to the same value; the absolute
    // coordinate frame is essential for these components.
    let result = elements(&call(
        Builtin::SoftmaxBackward,
        &[v(&[0.0; 4]), v(&[f64::MAX, 0.0, 1.0, -f64::MAX])],
    ));
    assert_eq!(result, [f64::MAX * 0.25, -0.0625, 0.1875, -f64::MAX * 0.25]);
}

#[test]
fn softmax_backward_multi_class_matches_independent_pairwise_jacobian() {
    // Direct O(n^2) oracle evaluates sum_{j!=i} p_i*p_j*(g_i-g_j).
    // It does not construct either of the two weighted centers.
    for n in 2..=12 {
        for pivot in 0..n {
            let logits: Vec<f64> = (0..n)
                .map(|i| {
                    if i == pivot {
                        45.0
                    } else {
                        -((i * 7 % 13) as f64)
                    }
                })
                .collect();
            let gradients: Vec<f64> = (0..n).map(|i| 1e12 + ((i * 17 % 19) as f64)).collect();
            let weights: Vec<f64> = logits.iter().map(|x| (x - 45.0).exp()).collect();
            let total: f64 = weights.iter().sum();
            let result = elements(&call(
                Builtin::SoftmaxBackward,
                &[v(&logits), v(&gradients)],
            ));
            for i in 0..n {
                let expected: f64 = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| {
                        (weights[i] / total) * (weights[j] / total) * (gradients[i] - gradients[j])
                    })
                    .sum();
                // Compare relative to the sum of absolute pairwise terms,
                // not to 1 or to the large translated upstream gradient.
                let contribution_scale: f64 = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| {
                        (weights[i] / total)
                            * (weights[j] / total)
                            * (gradients[i] - gradients[j]).abs()
                    })
                    .sum();
                assert!(
                    (result[i] - expected).abs() <= 1e-14 * contribution_scale,
                    "n={n}, pivot={pivot}, i={i}: {} != {expected}",
                    result[i]
                );
            }
        }
    }
}
