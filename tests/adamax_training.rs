use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::optimizer::{AdamConfig, AdamaxState, OptimizerLimits},
    value::{NumericVector, MAX_VECTOR_LENGTH},
    ExecutionOptions,
};

const LIMITS: OptimizerLimits = OptimizerLimits {
    max_steps: 1_000_000,
    max_vector_bytes: 1_000_000,
};

const CONFIG: AdamConfig = AdamConfig {
    beta1: 0.5,
    beta2: 0.75,
    epsilon: 0.01,
};

fn vector(values: &[f64]) -> NumericVector {
    NumericVector::new(values).unwrap()
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-12 * (1.0 + expected.abs()));
}

#[test]
fn host_adamax_matches_independent_multistep_recurrence() {
    let mut state = AdamaxState::new(3, CONFIG, LIMITS).unwrap();
    let mut weights = vector(&[3.0, -2.0, 0.5]);
    let mut expected = [3.0, -2.0, 0.5];
    let mut m = [0.0_f64; 3];
    let mut u = [0.0_f64; 3];
    let gradients = [[4.0, -8.0, 0.0], [1.0, 2.0, -3.0], [-3.0, 0.0, 4.0]];
    for (step, gradient) in gradients.into_iter().enumerate() {
        let previous_state = state.clone();
        let previous_weights = weights.clone();
        let update = state
            .step(&weights, &vector(&gradient), 0.1, LIMITS)
            .unwrap();
        for i in 0..3 {
            m[i] = CONFIG.beta1 * m[i] + (1.0 - CONFIG.beta1) * gradient[i];
            u[i] = (CONFIG.beta2 * u[i]).max(gradient[i].abs());
            expected[i] -=
                0.1 * m[i] / (1.0 - CONFIG.beta1.powi(step as i32 + 1)) / (u[i] + CONFIG.epsilon);
            close(update.weights.as_slice()[i].get(), expected[i]);
            close(update.state.momentum().as_slice()[i].get(), m[i]);
            close(update.state.infinity_norm().as_slice()[i].get(), u[i]);
        }
        assert_eq!(state, previous_state);
        assert_eq!(weights, previous_weights);
        assert_eq!(update.state.step_count(), step as u64 + 1);
        state = update.state;
        weights = update.weights;
    }
}

#[test]
fn extreme_gradient_does_not_need_finite_square() {
    let state = AdamaxState::new(1, CONFIG, LIMITS).unwrap();
    let result = state
        .step(&vector(&[1.0]), &vector(&[f64::MAX]), 0.125, LIMITS)
        .unwrap();
    assert_eq!(result.state.infinity_norm().as_slice()[0].get(), f64::MAX);
    close(result.weights.as_slice()[0].get(), 0.875);
}

#[test]
fn denominator_sum_overflow_is_scaled_before_division() {
    let config = AdamConfig {
        epsilon: f64::MAX,
        ..CONFIG
    };
    let result = AdamaxState::new(1, config, LIMITS)
        .unwrap()
        .step(&vector(&[1.0]), &vector(&[f64::MAX]), 0.25, LIMITS)
        .unwrap();
    close(result.weights.as_slice()[0].get(), 0.875);
}

#[test]
fn zero_rate_advances_moments_and_keeps_weights() {
    let weights = vector(&[3.0, 4.0]);
    let state = AdamaxState::new(2, CONFIG, LIMITS).unwrap();
    let result = state
        .step(&weights, &vector(&[2.0, -4.0]), 0.0, LIMITS)
        .unwrap();
    assert_eq!(result.weights, weights);
    assert_eq!(result.state.step_count(), 1);
    assert_eq!(result.state.momentum(), &vector(&[1.0, -2.0]));
    assert_eq!(result.state.infinity_norm(), &vector(&[2.0, 4.0]));
}

#[test]
fn checkpoint_roundtrip_replays_exactly() {
    let update = AdamaxState::new(1, CONFIG, LIMITS)
        .unwrap()
        .step(&vector(&[3.0]), &vector(&[2.0]), 0.2, LIMITS)
        .unwrap();
    let restored = AdamaxState::restore(
        update.state.config(),
        update.state.step_count(),
        update.state.momentum().clone(),
        update.state.infinity_norm().clone(),
        LIMITS,
    )
    .unwrap();
    let gradient = vector(&[-1.0]);
    assert_eq!(
        restored
            .step(&update.weights, &gradient, 0.1, LIMITS)
            .unwrap(),
        update
            .state
            .step(&update.weights, &gradient, 0.1, LIMITS)
            .unwrap(),
    );
}

#[test]
fn direct_adamax_shape_mismatch_is_rejected() {
    let state = AdamaxState::new(2, CONFIG, LIMITS).unwrap();
    assert_eq!(
        state
            .step(&vector(&[1.0]), &vector(&[1.0]), 1.0, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn invalid_adamax_config_and_restore_are_rejected() {
    for config in [
        AdamConfig {
            beta1: 1.0,
            ..CONFIG
        },
        AdamConfig {
            beta2: -1.0,
            ..CONFIG
        },
        AdamConfig {
            epsilon: 0.0,
            ..CONFIG
        },
        AdamConfig {
            epsilon: f64::INFINITY,
            ..CONFIG
        },
    ] {
        assert_eq!(
            AdamaxState::new(1, config, LIMITS).unwrap_err().kind,
            Kind::NumericDomain
        );
    }
    assert_eq!(
        AdamaxState::restore(CONFIG, 1, vector(&[1.0]), vector(&[-1.0]), LIMITS)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
    assert_eq!(
        AdamaxState::restore(CONFIG, 0, vector(&[1.0]), vector(&[0.0]), LIMITS)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
    assert_eq!(
        AdamaxState::restore(CONFIG, 1, vector(&[]), vector(&[0.0]), LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn exhausted_step_and_negative_rate_are_rejected_without_mutation() {
    let state =
        AdamaxState::restore(CONFIG, u64::MAX, vector(&[0.0]), vector(&[0.0]), LIMITS).unwrap();
    let weights = vector(&[1.0]);
    assert_eq!(
        state
            .step(&weights, &weights, 1.0, LIMITS)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        state
            .step(&weights, &weights, -1.0, LIMITS)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
    assert_eq!(state.step_count(), u64::MAX);
}

#[test]
fn exact_adamax_allocation_and_work_boundary() {
    let initial = OptimizerLimits {
        max_steps: 2,
        max_vector_bytes: 16,
    };
    let state = AdamaxState::new(2, CONFIG, initial).unwrap();
    assert_eq!(
        AdamaxState::new(
            2,
            CONFIG,
            OptimizerLimits {
                max_vector_bytes: 15,
                ..initial
            }
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
    let weights = vector(&[1.0, 2.0]);
    let step = OptimizerLimits {
        max_steps: 48,
        max_vector_bytes: 48,
    };
    state.step(&weights, &weights, 0.1, step).unwrap();
    assert_eq!(
        state
            .step(
                &weights,
                &weights,
                0.1,
                OptimizerLimits {
                    max_steps: 47,
                    ..step
                }
            )
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        state
            .step(
                &weights,
                &weights,
                0.1,
                OptimizerLimits {
                    max_vector_bytes: 47,
                    ..step
                }
            )
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
}

#[test]
fn max_length_initialization_is_bounded() {
    let state = AdamaxState::new(MAX_VECTOR_LENGTH, CONFIG, LIMITS).unwrap();
    assert_eq!(state.momentum().len(), MAX_VECTOR_LENGTH);
    assert_eq!(
        AdamaxState::new(MAX_VECTOR_LENGTH + 1, CONFIG, LIMITS)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

fn source_output(source: &str) -> Vec<f64> {
    scarp::check(source).unwrap();
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    String::from_utf8(out)
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect()
}

#[test]
fn source_adamax_matches_host_and_independent_reference() {
    let source = r#"
        var w: tensor<float, 2> = [2.0, -3.0];
        bind g: tensor<float, 2> = [4.0, -8.0];
        var state = tensor_adamax_init(w,0.5,0.75,0.01);
        repeat 4 as step {
            bind next = tensor_adamax(w,g,state,0.05);
            w = next[0];
            state = next[1];
            print(w[0],w[1],state[0][0],state[1][1],state[2]);
        }
    "#;
    let actual = source_output(source);
    let mut weights = [2.0, -3.0];
    let mut m = [0.0, 0.0];
    let mut u = [0.0_f64, 0.0];
    for step in 1..=4 {
        for (i, g) in [4.0_f64, -8.0].into_iter().enumerate() {
            m[i] = 0.5 * m[i] + 0.5 * g;
            u[i] = (0.75 * u[i]).max(g.abs());
            weights[i] -= 0.05 * m[i] / (1.0 - 0.5_f64.powi(step)) / (u[i] + 0.01);
        }
        for (&observed, expected) in actual[(step as usize - 1) * 5..step as usize * 5]
            .iter()
            .zip([weights[0], weights[1], m[0], u[1], f64::from(step)])
        {
            close(observed, expected);
        }
    }
}

#[test]
fn source_adamax_state_shape_and_invalid_checkpoint_domains() {
    let setup = "bind w: tensor<float,2> = [1.0,2.0]; bind g: tensor<float,2> = [2.0,3.0];";
    for expression in [
        "tensor_adamax_init(w,1.0,0.5,0.01)",
        "tensor_adamax(w,g,(w,w,0,0.5,0.5,0.01),0.1)",
        "tensor_adamax(w,g,(w,w,9223372036854775807,0.5,0.5,0.01),0.1)",
    ] {
        let source = format!("{setup} print(7); print({expression});");
        assert_eq!(scarp::check(&source).unwrap_err().kind, Kind::NumericDomain);
        let mut out = Vec::new();
        assert!(scarp::run(&source, &mut out).is_err());
        assert!(out.is_empty());
    }
    assert_eq!(
        scarp::compile(&format!("{setup} bind state=tensor_adamax_init(w,0.5,0.5,0.01); bind other: tensor<float,1>=[1.0]; print(tensor_adamax(w,other,state,0.1));")).unwrap_err().kind,
        Kind::TypeMismatch,
    );
}

#[test]
fn source_adamax_uses_cumulative_vector_budget() {
    let source = r#"
        bind w: tensor<float,2> = [1.0,2.0];
        bind g: tensor<float,2> = [2.0,3.0];
        bind state = tensor_adamax_init(w,0.5,0.5,0.01);
        bind next = tensor_adamax(w,g,state,0.1);
        print(next[1][2]);
    "#;
    let mut options = ExecutionOptions {
        max_vector_bytes: 96,
        ..ExecutionOptions::default()
    };
    scarp::check_with_options(source, options).unwrap();
    options.max_vector_bytes -= 1;
    assert_eq!(
        scarp::check_with_options(source, options).unwrap_err().kind,
        Kind::VectorBudget
    );
}

#[test]
fn adamax_training_example_decreases_quadratic_objective() {
    assert_eq!(
        source_output(include_str!("../examples/adamax_training.srp")),
        [1.0]
    );
}
