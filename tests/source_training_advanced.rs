use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::autodiff::{Graph, GraphLimits, Unary},
    ExecutionOptions,
};

fn output(source: &str) -> Vec<f64> {
    scarp::check(source).unwrap();
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    String::from_utf8(out)
        .unwrap()
        .split_whitespace()
        .map(|value| value.parse().unwrap())
        .collect()
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= 1e-11 * (1.0 + expected.abs()),
            "{actual} != {expected}"
        );
    }
}

fn reject(source: &str, kind: Kind) {
    let checked = scarp::check(source).unwrap_err();
    assert_eq!(checked.kind, kind);
    let mut stdout = Vec::new();
    assert!(scarp::run(source, &mut stdout).is_err());
    assert!(stdout.is_empty());
}

#[test]
fn multiple_parameters_share_one_reverse_tape() {
    close(
        &output("bind x = 2.0; bind y = 3.0; bind r = value_grad_many(x,y,x*x + x*y + y*y); print(r[0],r[1][0],r[1][1]);"),
        &[19.0, 7.0, 8.0],
    );
}

#[test]
fn multiple_gradients_preserve_parameter_order() {
    close(
        &output("bind x = 2.0; bind y = 3.0; bind r = value_grad_many(y,x,x*x + x*y); print(r[0],r[1][0],r[1][1]);"),
        &[10.0, 2.0, 7.0],
    );
}

#[test]
fn disconnected_bindings_receive_zero_gradients() {
    close(
        &output("bind x = 2.0; bind y = 3.0; bind z = 4.0; bind r = value_grad_many(y,z,x,x*x); print(r[0],r[1][0],r[1][1],r[1][2]);"),
        &[4.0, 0.0, 0.0, 4.0],
    );
}

#[test]
fn unlisted_constants_are_inputs_but_not_returned_gradients() {
    close(
        &output("bind x = 2.0; bind y = 3.0; bind r = value_grad_many(x,x*y); print(r[0],r[1][0],len(r[1]));"),
        &[6.0, 3.0, 1.0],
    );
}

#[test]
fn repeated_inner_paths_accumulate_gradients() {
    close(
        &output("bind x = 2.0; bind y = 5.0; bind r = value_grad_many(x,y,(x*y)*(x*y)); print(r[0],r[1][0],r[1][1]);"),
        &[100.0, 100.0, 40.0],
    );
}

#[test]
fn multiple_gradients_are_recomputed_after_mutation() {
    close(
        &output("var x = 2.0; var y = 3.0; repeat 3 as i { bind r = value_grad_many(x,y,x*y); print(r[0],r[1][0],r[1][1]); x = x+1.0; y=y+2.0; }"),
        &[6.0, 3.0, 2.0, 15.0, 5.0, 3.0, 28.0, 7.0, 4.0],
    );
}

#[test]
fn gradient_result_does_not_alias_mutable_bindings() {
    close(
        &output("var x = 2.0; var y = 3.0; bind r = value_grad_many(x,y,x*y); x=100.0; y=50.0; print(r[0],r[1][0],r[1][1]);"),
        &[6.0, 3.0, 2.0],
    );
}

#[test]
fn constant_expression_has_zero_partial_derivatives() {
    close(
        &output("bind x = 8.0; bind y = 9.0; bind r = value_grad_many(x,y,7.0); print(r[0],r[1][0],r[1][1]);"),
        &[7.0, 0.0, 0.0],
    );
}

#[test]
fn original_single_gradient_result_is_unchanged() {
    close(
        &output("bind x=3.0; bind r=value_grad(x,x*x); print(r[0],r[1]);"),
        &[9.0, 6.0],
    );
}

#[test]
fn repeated_parameter_is_rejected() {
    reject(
        "bind x=1.0; print(value_grad_many(x,x,x*x));",
        Kind::AutoDiffExpression,
    );
}

#[test]
fn arbitrary_expression_is_not_a_gradient_parameter() {
    reject(
        "bind x=1.0; print(value_grad_many(x+x,x*x));",
        Kind::AutoDiffExpression,
    );
}

#[test]
fn integer_parameter_is_rejected() {
    reject(
        "bind x=1; print(value_grad_many(x,1.0));",
        Kind::TypeMismatch,
    );
}

#[test]
fn integer_output_is_rejected() {
    reject(
        "bind x=1.0; print(value_grad_many(x,1));",
        Kind::TypeMismatch,
    );
}

#[test]
fn missing_parameters_are_rejected() {
    reject("print(value_grad_many(1.0));", Kind::CallArguments);
}

#[test]
fn named_arguments_are_rejected() {
    reject(
        "bind x=1.0; print(value_grad_many(x: x,x*x));",
        Kind::CallArguments,
    );
}

#[test]
fn sixty_four_gradient_parameters_are_supported() {
    let names: Vec<_> = (0..64).map(|i| format!("x{i}")).collect();
    let declarations = names
        .iter()
        .map(|name| format!("bind {name}=1.0;"))
        .collect::<String>();
    let source = format!(
        "{declarations} bind r=value_grad_many({},{}); print(r[0],len(r[1]),r[1][0],r[1][63]);",
        names.join(","),
        names.join("+")
    );
    close(&output(&source), &[64.0, 64.0, 1.0, 1.0]);
}

#[test]
fn excessive_gradient_parameter_count_is_bounded() {
    let names: Vec<_> = (0..65).map(|i| format!("x{i}")).collect();
    let declarations = names
        .iter()
        .map(|name| format!("bind {name}=1.0;"))
        .collect::<String>();
    let source = format!(
        "{declarations} print(value_grad_many({},1.0));",
        names.join(",")
    );
    reject(&source, Kind::CallArguments);
}

#[test]
fn requested_gradient_vector_charges_budget() {
    let source = "bind x=1.0; bind y=2.0; print(value_grad_many(x,y,x*y));";
    // A tiny budget must fail before any result escapes.
    let options = ExecutionOptions {
        max_vector_bytes: 16,
        ..ExecutionOptions::default()
    };
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err().kind,
        Kind::VectorBudget
    );
}

const LIMITS: GraphLimits = GraphLimits {
    max_steps: 10_000,
    max_vector_bytes: 10_000,
};

fn evaluate(op: Unary, input: f64, seed: f64) -> (f64, f64) {
    let mut graph = Graph::new(2).unwrap();
    let x = graph.input().unwrap();
    let y = graph.unary(op, &x).unwrap();
    let result = graph.evaluate(&y, &[input], seed, LIMITS).unwrap();
    (result.output(), result.gradient(&x).unwrap())
}

macro_rules! differential {
    ($test:ident, $operation:expr, $x:expr) => {
        #[test]
        fn $test() {
            let h = 1e-5;
            let position = $x;
            let (value, derivative) = evaluate($operation, position, 1.0);
            let forward = evaluate($operation, position + h, 0.0).0;
            let backward = evaluate($operation, position - h, 0.0).0;
            let numeric = (forward - backward) / (2.0 * h);
            assert!(value.is_finite());
            assert!((derivative - numeric).abs() < 1e-8);
        }
    };
}
differential!(abs_positive_fd, Unary::Abs, 1.25);
differential!(abs_negative_fd, Unary::Abs, -1.25);
differential!(sqrt_fd, Unary::Sqrt, 2.5);
differential!(log1p_negative_fd, Unary::Log1p, -0.3);
differential!(expm1_fd, Unary::Expm1, 0.23);
differential!(softplus_fd, Unary::Softplus, -1.25);
differential!(softsign_positive_fd, Unary::Softsign, 1.25);
differential!(softsign_negative_fd, Unary::Softsign, -1.25);
differential!(sin_fd, Unary::Sin, 0.71);
differential!(cos_fd, Unary::Cos, -0.71);

#[test]
fn absolute_value_uses_zero_subgradient_at_origin() {
    assert_eq!(evaluate(Unary::Abs, -0.0, -5.0), (0.0, 0.0));
}

#[test]
fn softplus_handles_extreme_inputs() {
    assert_eq!(evaluate(Unary::Softplus, 1000.0, 1.0), (1000.0, 1.0));
    assert_eq!(evaluate(Unary::Softplus, -1000.0, 1.0), (0.0, 0.0));
}

#[test]
fn near_zero_log1p_and_expm1_keep_information() {
    let x = 1e-20;
    assert_eq!(evaluate(Unary::Log1p, x, 1.0).0, x.ln_1p());
    assert_eq!(evaluate(Unary::Expm1, x, 1.0).0, x.exp_m1());
    assert_ne!(evaluate(Unary::Expm1, x, 1.0).0, 0.0);
}

#[test]
fn softsign_large_input_and_seed_avoid_squaring_denominator() {
    let (_, derivative) = evaluate(Unary::Softsign, f64::MAX, f64::MAX);
    assert!(derivative > 0.0 && derivative.is_finite());
}

#[test]
fn source_scalar_functions_share_the_reverse_rules() {
    close(
        &output("bind x=4.0; bind r=value_grad_many(x,scalar_sqrt(x)+scalar_abs(x)); print(r[0],r[1][0]);"),
        &[6.0, 1.25],
    );
}

#[test]
fn composed_source_trigonometric_derivative_matches_identity() {
    close(
        &output("bind x=0.4; bind r=value_grad_many(x,scalar_square(scalar_sin(x))+scalar_square(scalar_cos(x))); print(r[0],r[1][0]);"),
        &[1.0, 0.0],
    );
}

#[test]
fn zero_cotangent_skips_singular_sqrt_derivative() {
    assert_eq!(evaluate(Unary::Sqrt, 0.0, 0.0), (0.0, 0.0));
    reject(
        "bind x=0.0; print(value_grad(x,scalar_sqrt(x)));",
        Kind::NumericDomain,
    );
}

#[test]
fn sqrt_and_log1p_domains_fail_atomically() {
    reject("print(7); print(scalar_sqrt(-1.0));", Kind::NumericDomain);
    reject("print(7); print(scalar_log1p(-1.0));", Kind::NumericDomain);
}

#[test]
fn scalar_functions_require_float_arguments() {
    reject("print(scalar_softplus(1));", Kind::TypeMismatch);
    reject("print(scalar_expm1(1.0,2.0));", Kind::CallArguments);
}

macro_rules! schedule_case {
    ($test:ident,$expr:literal,$expected:expr) => {
        #[test]
        fn $test() {
            close(&output(concat!("print(", $expr, ");")), &[$expected]);
        }
    };
}
schedule_case!(
    constant_at_large_step,
    "lr_constant(0.125,9223372036854775807)",
    0.125
);
schedule_case!(
    linear_warmup_interior,
    "lr_linear_warmup(0.0,0.2,10,5)",
    0.1
);
schedule_case!(
    linear_warmup_clamped,
    "lr_linear_warmup(0.0,0.2,10,11)",
    0.2
);
schedule_case!(exponential_decay, "lr_exponential(0.5,0.5,3)", 0.0625);
schedule_case!(zero_gamma_at_origin, "lr_exponential(0.5,0.0,0)", 0.5);
schedule_case!(inverse_time_decay, "lr_inverse_time(0.5,0.5,2)", 0.25);
schedule_case!(
    step_decay_before_boundary,
    "lr_step_decay(0.5,0.1,5,4)",
    0.5
);
schedule_case!(step_decay_at_boundary, "lr_step_decay(0.5,0.1,5,5)", 0.05);
schedule_case!(cosine_midpoint, "lr_cosine(0.5,0.1,10,5)", 0.3);
schedule_case!(cosine_clamps, "lr_cosine(0.5,0.1,10,100)", 0.1);
schedule_case!(polynomial_midpoint, "lr_polynomial(1.0,0.0,10,2.0,5)", 0.25);
schedule_case!(
    restart_cycle_reset,
    "lr_cosine_restarts(1.0,0.0,4,2,4)",
    1.0
);
schedule_case!(
    restart_cycle_midpoint,
    "lr_cosine_restarts(1.0,0.0,4,2,8)",
    0.5
);
schedule_case!(
    warmup_cosine_peak,
    "lr_warmup_cosine(0.0,1.0,0.0,5,15,5)",
    1.0
);
schedule_case!(
    warmup_cosine_decay_midpoint,
    "lr_warmup_cosine(0.0,1.0,0.0,5,15,10)",
    0.5
);

#[test]
fn schedule_negative_step_and_invalid_intervals_fail() {
    for expression in [
        "lr_constant(1.0,-1)",
        "lr_step_decay(1.0,0.5,0,1)",
        "lr_cosine(1.0,0.0,0,1)",
        "lr_cosine_restarts(1.0,0.0,3,0,1)",
        "lr_cosine_restarts(1.0,0.0,3,4294967296,1)",
        "lr_warmup_cosine(0.0,1.0,0.0,5,5,1)",
    ] {
        reject(
            &format!("print(7); print({expression});"),
            Kind::NumericDomain,
        );
    }
}

#[test]
fn schedule_static_type_arity_and_named_arguments() {
    reject("print(lr_cosine(1.0,0.0,10.0,1));", Kind::TypeMismatch);
    reject("print(lr_exponential(1.0,0.5));", Kind::CallArguments);
    reject(
        "print(lr_constant(rate: 1.0,step: 0));",
        Kind::CallArguments,
    );
}

#[test]
fn schedule_domain_errors_from_host_are_not_swallowed() {
    for expression in [
        "lr_constant(-1.0,0)",
        "lr_exponential(1.0,1.1,0)",
        "lr_inverse_time(1.0,-0.1,0)",
        "lr_polynomial(1.0,0.0,10,0.0,1)",
        "lr_cosine(0.1,1.0,10,1)",
    ] {
        reject(&format!("print({expression});"), Kind::NumericDomain);
    }
}

#[test]
fn scheduled_training_converges_using_both_partial_derivatives() {
    close(
        &output(include_str!("../examples/scalar_scheduled_training.srp")),
        &[1.0, 1.0],
    );
}
#[test]
fn large_cotangent_recovers_underflowed_exponential_derivative() {
    for operation in [Unary::Exp, Unary::Expm1, Unary::Sigmoid, Unary::Softplus] {
        let (_, derivative) = evaluate(operation, -800.0, f64::MAX);
        let reference = (f64::MAX.ln() - 800.0).exp();
        assert!(derivative > 0.0);
        assert!((derivative / reference - 1.0).abs() < 1e-12);
    }
}

#[test]
fn large_cotangent_recovers_underflowed_tanh_derivative() {
    let (_, derivative) = evaluate(Unary::Tanh, 400.0, f64::MAX);
    let reference = (f64::MAX.ln() - 800.0 + 4.0_f64.ln()).exp();
    assert!(derivative > 0.0);
    assert!((derivative / reference - 1.0).abs() < 1e-12);
}

#[test]
fn inverse_time_rate_survives_denominator_product_overflow() {
    use scarp::numeric::optimizer::{schedule::LearningRateSchedule, OptimizerLimits};
    let limits = OptimizerLimits {
        max_steps: 10,
        max_vector_bytes: 0,
    };
    let schedule = LearningRateSchedule::InverseTime {
        initial: f64::MAX,
        decay: f64::MAX,
    };
    assert_eq!(schedule.at(2, limits).unwrap(), 0.5);
}

#[test]
fn exponential_rate_survives_underflowed_unscaled_factor() {
    use scarp::numeric::optimizer::{schedule::LearningRateSchedule, OptimizerLimits};
    let limits = OptimizerLimits {
        max_steps: 10,
        max_vector_bytes: 0,
    };
    let expected = (f64::MAX.ln() + 1200.0 * 0.5_f64.ln()).exp();
    for schedule in [
        LearningRateSchedule::Exponential {
            initial: f64::MAX,
            gamma: 0.5,
        },
        LearningRateSchedule::StepDecay {
            initial: f64::MAX,
            gamma: 0.5,
            interval: 1,
        },
    ] {
        let result = schedule.at(1200, limits).unwrap();
        assert!(result > 0.0);
        assert!((result / expected - 1.0).abs() < 1e-12);
    }
}
#[test]
fn stop_gradient_keeps_value_but_detaches_reverse_path() {
    assert_eq!(evaluate(Unary::StopGradient, -5.0, f64::MAX), (-5.0, 0.0));
    close(
        &output("bind x=2.0; bind y=3.0; bind r=value_grad_many(x,y,x*scalar_stop_gradient(y)+scalar_stop_gradient(x)*y); print(r[0],r[1][0],r[1][1]);"),
        &[12.0,3.0,2.0],
    );
}

#[test]
fn repeated_division_edge_does_not_overflow_canceling_derivatives() {
    use scarp::numeric::autodiff::Binary;
    let mut graph = Graph::new(2).unwrap();
    let x = graph.input().unwrap();
    let y = graph.binary(Binary::Divide, &x, &x).unwrap();
    let result = graph
        .evaluate(&y, &[f64::from_bits(1)], 1.0, LIMITS)
        .unwrap();
    assert_eq!(result.output(), 1.0);
    assert_eq!(result.gradient(&x), Some(0.0));
}

#[test]
fn repeated_subtraction_edge_combines_zero_before_accumulating() {
    use scarp::numeric::autodiff::Binary;
    let mut graph = Graph::new(4).unwrap();
    let x = graph.input().unwrap();
    let zero = graph.binary(Binary::Subtract, &x, &x).unwrap();
    let output = graph.binary(Binary::Add, &zero, &x).unwrap();
    let result = graph.evaluate(&output, &[1.0], f64::MAX, LIMITS).unwrap();
    assert_eq!(result.gradient(&x), Some(f64::MAX));
}
