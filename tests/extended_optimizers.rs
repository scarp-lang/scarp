use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::optimizer::{
        clip_value, AdagradConfig, AdagradState, LionConfig, LionState, MomentumConfig,
        MomentumState, OptimizerLimits, RmsPropConfig, RmsPropState,
    },
    value::{NumericVector, MAX_VECTOR_LENGTH},
};

const LIMITS: OptimizerLimits = OptimizerLimits {
    max_steps: 8_000_000,
    max_vector_bytes: 4_000_000,
};

fn v(values: &[f64]) -> NumericVector {
    NumericVector::new(values).unwrap()
}

fn cells(value: &NumericVector) -> Vec<f64> {
    value.as_slice().iter().map(|cell| cell.get()).collect()
}

fn close(actual: f64, expected: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= 2e-12 * scale,
        "{actual} != {expected}"
    );
}

fn close_slice(actual: &NumericVector, expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.as_slice().iter().zip(expected) {
        close(actual.get(), *expected);
    }
}

fn momentum_config() -> MomentumConfig {
    MomentumConfig {
        momentum: 0.75,
        dampening: 0.25,
        nesterov: false,
    }
}

fn adagrad_config() -> AdagradConfig {
    AdagradConfig { epsilon: 0.125 }
}

fn rmsprop_config() -> RmsPropConfig {
    RmsPropConfig {
        alpha: 0.75,
        epsilon: 0.125,
    }
}

fn lion_config() -> LionConfig {
    LionConfig {
        beta1: 0.75,
        beta2: 0.5,
    }
}

#[test]
fn momentum_matches_independent_multistep_reference() {
    let mut state = MomentumState::new(2, momentum_config(), LIMITS).unwrap();
    let mut weights = v(&[2.0, -3.0]);
    let gradients = [[4.0, -8.0], [-2.0, 1.0], [0.5, 3.0], [0.0, -2.0]];
    let mut reference_weights = [2.0, -3.0];
    let mut velocity = [0.0, 0.0];
    for gradient in gradients {
        let update = state.step(&weights, &v(&gradient), 0.05, LIMITS).unwrap();
        for i in 0..2 {
            velocity[i] = 0.75 * velocity[i] + 0.75 * gradient[i];
            reference_weights[i] -= 0.05 * velocity[i];
        }
        close_slice(&update.weights, &reference_weights);
        close_slice(update.state.velocity(), &velocity);
        weights = update.weights;
        state = update.state;
    }
}

#[test]
fn momentum_dampening_one_retains_only_old_velocity() {
    let config = MomentumConfig {
        momentum: 0.5,
        dampening: 1.0,
        nesterov: false,
    };
    let restored = MomentumState::restore(config, v(&[2.0, -4.0]), LIMITS).unwrap();
    let update = restored
        .step(&v(&[10.0, 20.0]), &v(&[999.0, -999.0]), 0.25, LIMITS)
        .unwrap();
    assert_eq!(update.state.velocity(), &v(&[1.0, -2.0]));
    assert_eq!(update.weights, v(&[9.75, 20.5]));
}

#[test]
fn nesterov_uses_updated_velocity_and_preserves_previous_state() {
    let config = MomentumConfig {
        momentum: 0.5,
        dampening: 0.0,
        nesterov: true,
    };
    let state = MomentumState::restore(config, v(&[2.0]), LIMITS).unwrap();
    let before = state.clone();
    let update = state
        .step(&v(&[10.0]), &v(&[4.0]), 0.25, LIMITS)
        .unwrap();
    // v' = .5*2 + 4 = 5; direction = 4 + .5*5 = 6.5.
    assert_eq!(update.state.velocity(), &v(&[5.0]));
    assert_eq!(update.weights, v(&[8.375]));
    assert_eq!(state, before);
}

#[test]
fn invalid_momentum_configurations_precede_budget() {
    let zero = OptimizerLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    for momentum in [-0.1, 1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(
            MomentumState::new(
                1,
                MomentumConfig {
                    momentum,
                    ..MomentumConfig::default()
                },
                zero,
            )
            .unwrap_err()
            .kind,
            Kind::NumericDomain
        );
    }
    for dampening in [-0.1, 1.1, f64::INFINITY, f64::NAN] {
        assert_eq!(
            MomentumState::new(
                1,
                MomentumConfig {
                    dampening,
                    ..MomentumConfig::default()
                },
                zero,
            )
            .unwrap_err()
            .kind,
            Kind::NumericDomain
        );
    }
    for config in [
        MomentumConfig {
            momentum: 0.0,
            dampening: 0.0,
            nesterov: true,
        },
        MomentumConfig {
            momentum: 0.5,
            dampening: 0.25,
            nesterov: true,
        },
    ] {
        assert_eq!(
            MomentumState::new(1, config, zero).unwrap_err().kind,
            Kind::NumericDomain
        );
    }
}

#[test]
fn momentum_restore_shares_checkpoint_storage() {
    let velocity = v(&[1.0, 2.0, 3.0]);
    let state = MomentumState::restore(
        momentum_config(),
        velocity.clone(),
        OptimizerLimits {
            max_steps: 3,
            max_vector_bytes: 0,
        },
    )
    .unwrap();
    assert!(std::ptr::eq(
        velocity.as_slice().as_ptr(),
        state.velocity().as_slice().as_ptr()
    ));
}

#[test]
fn momentum_exact_resource_boundaries() {
    let state = MomentumState::new(2, momentum_config(), LIMITS).unwrap();
    let weights = v(&[1.0, 2.0]);
    let gradients = v(&[3.0, 4.0]);
    let exact = OptimizerLimits {
        max_steps: 36,
        max_vector_bytes: 32,
    };
    state.step(&weights, &gradients, 0.1, exact).unwrap();
    assert_eq!(
        state
            .step(
                &weights,
                &gradients,
                0.1,
                OptimizerLimits {
                    max_steps: 35,
                    ..exact
                },
            )
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        state
            .step(
                &weights,
                &gradients,
                0.1,
                OptimizerLimits {
                    max_vector_bytes: 31,
                    ..exact
                },
            )
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
}

#[test]
fn adagrad_matches_independent_multistep_reference() {
    let mut state = AdagradState::new(2, adagrad_config(), LIMITS).unwrap();
    let mut weights = v(&[2.0, -3.0]);
    let mut reference = [2.0, -3.0];
    let mut sum = [0.0, 0.0];
    let gradients = [[4.0, -8.0], [-2.0, 1.0], [0.5, 3.0], [0.0, -2.0]];
    for (step, gradient) in gradients.into_iter().enumerate() {
        let update = state.step(&weights, &v(&gradient), 0.2, LIMITS).unwrap();
        for i in 0..2 {
            sum[i] += gradient[i] * gradient[i];
            reference[i] -= 0.2 * gradient[i] / (sum[i].sqrt() + 0.125);
        }
        assert_eq!(update.state.step_count(), (step + 1) as u64);
        close_slice(update.state.sum_squares(), &sum);
        close_slice(&update.weights, &reference);
        weights = update.weights;
        state = update.state;
    }
}

#[test]
fn adagrad_restore_validation_and_counter_exhaustion() {
    for (step, value) in [(0, 1.0), (1, -1.0)] {
        assert_eq!(
            AdagradState::restore(adagrad_config(), step, v(&[value]), LIMITS)
                .unwrap_err()
                .kind,
            Kind::NumericDomain
        );
    }
    let exhausted =
        AdagradState::restore(adagrad_config(), u64::MAX, v(&[0.0]), LIMITS).unwrap();
    assert_eq!(
        exhausted
            .step(&v(&[1.0]), &v(&[1.0]), 0.1, LIMITS)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn adagrad_invalid_epsilon_and_rate_precede_work() {
    let zero = OptimizerLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    for epsilon in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            AdagradState::new(1, AdagradConfig { epsilon }, zero)
                .unwrap_err()
                .kind,
            Kind::NumericDomain
        );
    }
    let state = AdagradState::new(1, adagrad_config(), LIMITS).unwrap();
    for rate in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            state
                .step(&v(&[1.0]), &v(&[1.0]), rate, zero)
                .unwrap_err()
                .kind,
            Kind::NumericDomain
        );
    }
}

#[test]
fn adagrad_shape_mismatch_is_reported_before_budget() {
    let state = AdagradState::new(2, adagrad_config(), LIMITS).unwrap();
    let zero = OptimizerLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        state
            .step(&v(&[1.0, 2.0]), &v(&[1.0]), 0.1, zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn adagrad_zero_rate_updates_accumulator_but_not_weights() {
    let state = AdagradState::new(1, adagrad_config(), LIMITS).unwrap();
    let weights = v(&[f64::MAX]);
    let update = state.step(&weights, &v(&[2.0]), 0.0, LIMITS).unwrap();
    assert_eq!(update.weights, weights);
    assert_eq!(update.state.sum_squares(), &v(&[4.0]));
    assert_eq!(update.state.step_count(), 1);
}

#[test]
fn adagrad_exact_resource_boundaries() {
    let state = AdagradState::new(2, adagrad_config(), LIMITS).unwrap();
    let weights = v(&[1.0, 2.0]);
    let gradients = v(&[3.0, 4.0]);
    let exact = OptimizerLimits {
        max_steps: 40,
        max_vector_bytes: 32,
    };
    state.step(&weights, &gradients, 0.1, exact).unwrap();
    assert_eq!(
        state
            .step(
                &weights,
                &gradients,
                0.1,
                OptimizerLimits {
                    max_steps: 39,
                    ..exact
                },
            )
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        state
            .step(
                &weights,
                &gradients,
                0.1,
                OptimizerLimits {
                    max_vector_bytes: 31,
                    ..exact
                },
            )
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
}

#[test]
fn rmsprop_matches_independent_multistep_reference() {
    let mut state = RmsPropState::new(2, rmsprop_config(), LIMITS).unwrap();
    let mut weights = v(&[2.0, -3.0]);
    let mut reference = [2.0, -3.0];
    let mut average = [0.0, 0.0];
    let gradients = [[4.0, -8.0], [-2.0, 1.0], [0.5, 3.0], [0.0, -2.0]];
    for (step, gradient) in gradients.into_iter().enumerate() {
        let update = state.step(&weights, &v(&gradient), 0.1, LIMITS).unwrap();
        for i in 0..2 {
            average[i] = 0.75 * average[i] + 0.25 * gradient[i] * gradient[i];
            reference[i] -= 0.1 * gradient[i] / (average[i].sqrt() + 0.125);
        }
        assert_eq!(update.state.step_count(), (step + 1) as u64);
        close_slice(update.state.square_average(), &average);
        close_slice(&update.weights, &reference);
        weights = update.weights;
        state = update.state;
    }
}

#[test]
fn rmsprop_weighted_square_avoids_unnecessary_overflow() {
    let config = RmsPropConfig {
        alpha: 0.99,
        epsilon: 1.0,
    };
    let state = RmsPropState::new(1, config, LIMITS).unwrap();
    let update = state
        .step(&v(&[0.0]), &v(&[1e155]), 0.0, LIMITS)
        .unwrap();
    assert!(update.state.square_average().as_slice()[0].get().is_finite());
    assert_eq!(update.weights, v(&[0.0]));
}

#[test]
fn rmsprop_restore_validation_and_counter_exhaustion() {
    for (step, value) in [(0, 1.0), (1, -1.0)] {
        assert_eq!(
            RmsPropState::restore(rmsprop_config(), step, v(&[value]), LIMITS)
                .unwrap_err()
                .kind,
            Kind::NumericDomain
        );
    }
    let exhausted =
        RmsPropState::restore(rmsprop_config(), u64::MAX, v(&[0.0]), LIMITS).unwrap();
    assert_eq!(
        exhausted
            .step(&v(&[1.0]), &v(&[1.0]), 0.1, LIMITS)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn invalid_rmsprop_configuration_precedes_budget() {
    let zero = OptimizerLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    for alpha in [-0.1, 1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            RmsPropState::new(
                1,
                RmsPropConfig {
                    alpha,
                    ..rmsprop_config()
                },
                zero,
            )
            .unwrap_err()
            .kind,
            Kind::NumericDomain
        );
    }
    for epsilon in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            RmsPropState::new(
                1,
                RmsPropConfig {
                    epsilon,
                    ..rmsprop_config()
                },
                zero,
            )
            .unwrap_err()
            .kind,
            Kind::NumericDomain
        );
    }
}

#[test]
fn rmsprop_exact_resource_boundaries() {
    let state = RmsPropState::new(2, rmsprop_config(), LIMITS).unwrap();
    let weights = v(&[1.0, 2.0]);
    let gradients = v(&[3.0, 4.0]);
    let exact = OptimizerLimits {
        max_steps: 44,
        max_vector_bytes: 32,
    };
    state.step(&weights, &gradients, 0.1, exact).unwrap();
    assert_eq!(
        state
            .step(
                &weights,
                &gradients,
                0.1,
                OptimizerLimits {
                    max_steps: 43,
                    ..exact
                },
            )
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        state
            .step(
                &weights,
                &gradients,
                0.1,
                OptimizerLimits {
                    max_vector_bytes: 31,
                    ..exact
                },
            )
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
}

#[test]
fn lion_matches_independent_multistep_reference() {
    let mut state = LionState::new(2, lion_config(), LIMITS).unwrap();
    let mut weights = v(&[2.0, -3.0]);
    let mut reference = [2.0, -3.0];
    let mut momentum = [0.0, 0.0];
    let gradients = [[4.0, -8.0], [-2.0, 1.0], [0.5, 3.0], [0.0, -2.0]];
    for (step, gradient) in gradients.into_iter().enumerate() {
        let update = state.step(&weights, &v(&gradient), 0.1, LIMITS).unwrap();
        for i in 0..2 {
            let direction = 0.75 * momentum[i] + 0.25 * gradient[i];
            let sign = if direction > 0.0 {
                1.0
            } else if direction < 0.0 {
                -1.0
            } else {
                0.0
            };
            reference[i] -= 0.1 * sign;
            momentum[i] = 0.5 * momentum[i] + 0.5 * gradient[i];
        }
        assert_eq!(update.state.step_count(), (step + 1) as u64);
        close_slice(update.state.momentum(), &momentum);
        close_slice(&update.weights, &reference);
        weights = update.weights;
        state = update.state;
    }
}

#[test]
fn lion_zero_direction_does_not_move_weights() {
    let state = LionState::new(3, lion_config(), LIMITS).unwrap();
    let weights = v(&[1.0, -2.0, 3.0]);
    let update = state
        .step(&weights, &v(&[0.0, -0.0, 0.0]), 1.0, LIMITS)
        .unwrap();
    assert_eq!(update.weights, weights);
    assert_eq!(update.state.momentum(), &v(&[0.0, 0.0, 0.0]));
}

#[test]
fn lion_restore_validation_and_counter_exhaustion() {
    assert_eq!(
        LionState::restore(lion_config(), 0, v(&[1.0]), LIMITS)
            .unwrap_err()
            .kind,
        Kind::NumericDomain
    );
    let exhausted = LionState::restore(lion_config(), u64::MAX, v(&[0.0]), LIMITS).unwrap();
    assert_eq!(
        exhausted
            .step(&v(&[1.0]), &v(&[1.0]), 0.1, LIMITS)
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn invalid_lion_configuration_precedes_budget() {
    let zero = OptimizerLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    for beta in [-0.1, 1.0, f64::NAN, f64::INFINITY] {
        for config in [
            LionConfig {
                beta1: beta,
                ..lion_config()
            },
            LionConfig {
                beta2: beta,
                ..lion_config()
            },
        ] {
            assert_eq!(
                LionState::new(1, config, zero).unwrap_err().kind,
                Kind::NumericDomain
            );
        }
    }
}

#[test]
fn lion_exact_resource_boundaries() {
    let state = LionState::new(2, lion_config(), LIMITS).unwrap();
    let weights = v(&[1.0, 2.0]);
    let gradients = v(&[3.0, 4.0]);
    let exact = OptimizerLimits {
        max_steps: 40,
        max_vector_bytes: 32,
    };
    state.step(&weights, &gradients, 0.1, exact).unwrap();
    assert_eq!(
        state
            .step(
                &weights,
                &gradients,
                0.1,
                OptimizerLimits {
                    max_steps: 39,
                    ..exact
                },
            )
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(
        state
            .step(
                &weights,
                &gradients,
                0.1,
                OptimizerLimits {
                    max_vector_bytes: 31,
                    ..exact
                },
            )
            .unwrap_err()
            .kind,
        Kind::VectorBudget
    );
}

#[test]
fn clip_value_shares_unchanged_storage() {
    let gradient = v(&[-1.0, 0.25, 1.0]);
    let clipped = clip_value(
        &gradient,
        1.0,
        OptimizerLimits {
            max_steps: 9,
            max_vector_bytes: 0,
        },
    )
    .unwrap();
    assert!(std::ptr::eq(
        gradient.as_slice().as_ptr(),
        clipped.as_slice().as_ptr()
    ));
}

#[test]
fn clip_value_materializes_only_when_needed() {
    let gradient = v(&[-4.0, -0.5, 2.0, 8.0]);
    let clipped = clip_value(&gradient, 2.0, LIMITS).unwrap();
    assert_eq!(clipped, v(&[-2.0, -0.5, 2.0, 2.0]));
    assert_eq!(gradient, v(&[-4.0, -0.5, 2.0, 8.0]));
}

#[test]
fn clip_value_rejects_invalid_bound_before_budget() {
    let zero = OptimizerLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    for maximum in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            clip_value(&v(&[1.0]), maximum, zero).unwrap_err().kind,
            Kind::NumericDomain
        );
    }
}

#[test]
fn clip_value_exact_resource_boundaries() {
    let gradient = v(&[-4.0, 0.5]);
    let unchanged = OptimizerLimits {
        max_steps: 6,
        max_vector_bytes: 0,
    };
    clip_value(&gradient, 5.0, unchanged).unwrap();
    assert_eq!(
        clip_value(
            &gradient,
            5.0,
            OptimizerLimits {
                max_steps: 5,
                ..unchanged
            },
        )
        .unwrap_err()
        .kind,
        Kind::ExecutionLimit
    );
    let materialized = OptimizerLimits {
        max_steps: 6,
        max_vector_bytes: 16,
    };
    clip_value(&gradient, 1.0, materialized).unwrap();
    assert_eq!(
        clip_value(
            &gradient,
            1.0,
            OptimizerLimits {
                max_vector_bytes: 15,
                ..materialized
            },
        )
        .unwrap_err()
        .kind,
        Kind::VectorBudget
    );
}

#[test]
fn all_optimizers_keep_inputs_immutable_on_success() {
    let weights = v(&[1.0, -2.0]);
    let gradient = v(&[3.0, -4.0]);
    let weights_before = weights.clone();
    let gradient_before = gradient.clone();
    MomentumState::new(2, momentum_config(), LIMITS)
        .unwrap()
        .step(&weights, &gradient, 0.1, LIMITS)
        .unwrap();
    AdagradState::new(2, adagrad_config(), LIMITS)
        .unwrap()
        .step(&weights, &gradient, 0.1, LIMITS)
        .unwrap();
    RmsPropState::new(2, rmsprop_config(), LIMITS)
        .unwrap()
        .step(&weights, &gradient, 0.1, LIMITS)
        .unwrap();
    LionState::new(2, lion_config(), LIMITS)
        .unwrap()
        .step(&weights, &gradient, 0.1, LIMITS)
        .unwrap();
    assert_eq!(weights, weights_before);
    assert_eq!(gradient, gradient_before);
}

#[test]
fn failed_updates_keep_inputs_and_states_immutable() {
    let weights = v(&[f64::MAX]);
    let gradient = v(&[f64::MAX]);

    let momentum = MomentumState::new(1, momentum_config(), LIMITS).unwrap();
    let before = momentum.clone();
    assert!(momentum.step(&weights, &gradient, 1.0, LIMITS).is_err());
    assert_eq!(momentum, before);

    let adagrad = AdagradState::new(1, adagrad_config(), LIMITS).unwrap();
    let before = adagrad.clone();
    assert!(adagrad.step(&weights, &gradient, 1.0, LIMITS).is_err());
    assert_eq!(adagrad, before);

    let rmsprop = RmsPropState::new(1, rmsprop_config(), LIMITS).unwrap();
    let before = rmsprop.clone();
    assert!(rmsprop.step(&weights, &gradient, 1.0, LIMITS).is_err());
    assert_eq!(rmsprop, before);

    let lion = LionState::new(1, lion_config(), LIMITS).unwrap();
    let before = lion.clone();
    assert!(lion.step(&weights, &gradient, f64::MAX, LIMITS).is_err());
    assert_eq!(lion, before);

    assert_eq!(weights, v(&[f64::MAX]));
    assert_eq!(gradient, v(&[f64::MAX]));
}

#[test]
fn empty_states_are_supported_with_zero_payload() {
    let init_limits = OptimizerLimits {
        max_steps: 1,
        max_vector_bytes: 0,
    };
    let step_limits = OptimizerLimits {
        max_steps: 4,
        max_vector_bytes: 0,
    };
    let weights = v(&[]);
    let gradient = v(&[]);

    let momentum = MomentumState::new(0, momentum_config(), init_limits).unwrap();
    assert!(momentum
        .step(&weights, &gradient, 0.1, step_limits)
        .unwrap()
        .weights
        .is_empty());

    let adagrad = AdagradState::new(0, adagrad_config(), init_limits).unwrap();
    assert!(adagrad
        .step(&weights, &gradient, 0.1, step_limits)
        .unwrap()
        .weights
        .is_empty());

    let rmsprop = RmsPropState::new(0, rmsprop_config(), init_limits).unwrap();
    assert!(rmsprop
        .step(&weights, &gradient, 0.1, step_limits)
        .unwrap()
        .weights
        .is_empty());

    let lion = LionState::new(0, lion_config(), init_limits).unwrap();
    assert!(lion
        .step(&weights, &gradient, 0.1, step_limits)
        .unwrap()
        .weights
        .is_empty());
}

#[test]
fn maximum_length_states_remain_bounded() {
    let init = OptimizerLimits {
        max_steps: MAX_VECTOR_LENGTH as u64,
        max_vector_bytes: MAX_VECTOR_LENGTH * 8,
    };
    let step = OptimizerLimits {
        max_steps: 2_000_000,
        max_vector_bytes: MAX_VECTOR_LENGTH * 16,
    };
    let weights = v(&vec![1.0; MAX_VECTOR_LENGTH]);
    let gradients = v(&vec![0.0; MAX_VECTOR_LENGTH]);

    let momentum = MomentumState::new(MAX_VECTOR_LENGTH, momentum_config(), init).unwrap();
    assert_eq!(
        momentum
            .step(&weights, &gradients, 0.1, step)
            .unwrap()
            .weights
            .len(),
        MAX_VECTOR_LENGTH
    );

    let adagrad = AdagradState::new(MAX_VECTOR_LENGTH, adagrad_config(), init).unwrap();
    assert_eq!(
        adagrad
            .step(&weights, &gradients, 0.1, step)
            .unwrap()
            .weights
            .len(),
        MAX_VECTOR_LENGTH
    );

    let rmsprop = RmsPropState::new(MAX_VECTOR_LENGTH, rmsprop_config(), init).unwrap();
    assert_eq!(
        rmsprop
            .step(&weights, &gradients, 0.1, step)
            .unwrap()
            .weights
            .len(),
        MAX_VECTOR_LENGTH
    );

    let lion = LionState::new(MAX_VECTOR_LENGTH, lion_config(), init).unwrap();
    assert_eq!(
        lion
            .step(&weights, &gradients, 0.1, step)
            .unwrap()
            .weights
            .len(),
        MAX_VECTOR_LENGTH
    );
}

#[test]
fn visible_windows_are_the_only_cells_seen_by_optimizers() {
    let backing = v(&[999.0, 2.0, -3.0, 999.0]);
    let gradient_backing = v(&[999.0, 1.0, -2.0, 999.0]);
    let weights = backing.window(1, 2).unwrap();
    let gradient = gradient_backing.window(1, 2).unwrap();

    let a = MomentumState::new(2, momentum_config(), LIMITS)
        .unwrap()
        .step(&weights, &gradient, 0.1, LIMITS)
        .unwrap();
    let b = MomentumState::new(2, momentum_config(), LIMITS)
        .unwrap()
        .step(&v(&[2.0, -3.0]), &v(&[1.0, -2.0]), 0.1, LIMITS)
        .unwrap();
    assert_eq!(a, b);

    let a = AdagradState::new(2, adagrad_config(), LIMITS)
        .unwrap()
        .step(&weights, &gradient, 0.1, LIMITS)
        .unwrap();
    let b = AdagradState::new(2, adagrad_config(), LIMITS)
        .unwrap()
        .step(&v(&[2.0, -3.0]), &v(&[1.0, -2.0]), 0.1, LIMITS)
        .unwrap();
    assert_eq!(a, b);

    let a = RmsPropState::new(2, rmsprop_config(), LIMITS)
        .unwrap()
        .step(&weights, &gradient, 0.1, LIMITS)
        .unwrap();
    let b = RmsPropState::new(2, rmsprop_config(), LIMITS)
        .unwrap()
        .step(&v(&[2.0, -3.0]), &v(&[1.0, -2.0]), 0.1, LIMITS)
        .unwrap();
    assert_eq!(a, b);

    let a = LionState::new(2, lion_config(), LIMITS)
        .unwrap()
        .step(&weights, &gradient, 0.1, LIMITS)
        .unwrap();
    let b = LionState::new(2, lion_config(), LIMITS)
        .unwrap()
        .step(&v(&[2.0, -3.0]), &v(&[1.0, -2.0]), 0.1, LIMITS)
        .unwrap();
    assert_eq!(a, b);
}

fn quadratic_gradient(weight: f64, target: f64) -> f64 {
    2.0 * (weight - target)
}

#[test]
fn momentum_converges_on_one_dimensional_quadratic() {
    let config = MomentumConfig {
        momentum: 0.8,
        dampening: 0.0,
        nesterov: false,
    };
    let mut state = MomentumState::new(1, config, LIMITS).unwrap();
    let mut weights = v(&[-8.0]);
    for _ in 0..300 {
        let g = quadratic_gradient(weights.as_slice()[0].get(), 3.0);
        let update = state.step(&weights, &v(&[g]), 0.02, LIMITS).unwrap();
        weights = update.weights;
        state = update.state;
    }
    assert!((weights.as_slice()[0].get() - 3.0).abs() < 1e-5);
}

#[test]
fn adagrad_converges_on_one_dimensional_quadratic() {
    let config = AdagradConfig { epsilon: 1e-8 };
    let mut state = AdagradState::new(1, config, LIMITS).unwrap();
    let mut weights = v(&[-8.0]);
    for _ in 0..1200 {
        let g = quadratic_gradient(weights.as_slice()[0].get(), 3.0);
        let update = state.step(&weights, &v(&[g]), 0.5, LIMITS).unwrap();
        weights = update.weights;
        state = update.state;
    }
    assert!((weights.as_slice()[0].get() - 3.0).abs() < 2e-3);
}

#[test]
fn rmsprop_converges_on_one_dimensional_quadratic() {
    let config = RmsPropConfig {
        alpha: 0.9,
        epsilon: 1e-8,
    };
    let mut state = RmsPropState::new(1, config, LIMITS).unwrap();
    let mut weights = v(&[-8.0]);
    for _ in 0..1000 {
        let g = quadratic_gradient(weights.as_slice()[0].get(), 3.0);
        let update = state.step(&weights, &v(&[g]), 0.03, LIMITS).unwrap();
        weights = update.weights;
        state = update.state;
    }
    assert!((weights.as_slice()[0].get() - 3.0).abs() < 0.05);
}

#[test]
fn lion_moves_consistently_toward_quadratic_minimum() {
    let config = LionConfig {
        beta1: 0.9,
        beta2: 0.99,
    };
    let mut state = LionState::new(1, config, LIMITS).unwrap();
    let mut weights = v(&[-8.0]);
    let initial_distance = 11.0;
    for _ in 0..400 {
        let g = quadratic_gradient(weights.as_slice()[0].get(), 3.0);
        let update = state.step(&weights, &v(&[g]), 0.02, LIMITS).unwrap();
        weights = update.weights;
        state = update.state;
    }
    assert!((weights.as_slice()[0].get() - 3.0).abs() < initial_distance / 2.0);
}

#[test]
fn checkpoint_restore_continuation_is_deterministic_for_all_states() {
    let w = v(&[1.0, -2.0]);
    let g1 = v(&[3.0, -4.0]);
    let g2 = v(&[-0.5, 2.0]);

    let first = MomentumState::new(2, momentum_config(), LIMITS)
        .unwrap()
        .step(&w, &g1, 0.1, LIMITS)
        .unwrap();
    let restored = MomentumState::restore(
        first.state.config(),
        first.state.velocity().clone(),
        LIMITS,
    )
    .unwrap();
    assert_eq!(
        restored.step(&first.weights, &g2, 0.1, LIMITS).unwrap(),
        first
            .state
            .step(&first.weights, &g2, 0.1, LIMITS)
            .unwrap()
    );

    let first = AdagradState::new(2, adagrad_config(), LIMITS)
        .unwrap()
        .step(&w, &g1, 0.1, LIMITS)
        .unwrap();
    let restored = AdagradState::restore(
        first.state.config(),
        first.state.step_count(),
        first.state.sum_squares().clone(),
        LIMITS,
    )
    .unwrap();
    assert_eq!(
        restored.step(&first.weights, &g2, 0.1, LIMITS).unwrap(),
        first
            .state
            .step(&first.weights, &g2, 0.1, LIMITS)
            .unwrap()
    );

    let first = RmsPropState::new(2, rmsprop_config(), LIMITS)
        .unwrap()
        .step(&w, &g1, 0.1, LIMITS)
        .unwrap();
    let restored = RmsPropState::restore(
        first.state.config(),
        first.state.step_count(),
        first.state.square_average().clone(),
        LIMITS,
    )
    .unwrap();
    assert_eq!(
        restored.step(&first.weights, &g2, 0.1, LIMITS).unwrap(),
        first
            .state
            .step(&first.weights, &g2, 0.1, LIMITS)
            .unwrap()
    );

    let first = LionState::new(2, lion_config(), LIMITS)
        .unwrap()
        .step(&w, &g1, 0.1, LIMITS)
        .unwrap();
    let restored = LionState::restore(
        first.state.config(),
        first.state.step_count(),
        first.state.momentum().clone(),
        LIMITS,
    )
    .unwrap();
    assert_eq!(
        restored.step(&first.weights, &g2, 0.1, LIMITS).unwrap(),
        first
            .state
            .step(&first.weights, &g2, 0.1, LIMITS)
            .unwrap()
    );
}

#[test]
fn state_initialization_rejects_lengths_over_global_bound() {
    let zero = OptimizerLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    assert_eq!(
        MomentumState::new(MAX_VECTOR_LENGTH + 1, momentum_config(), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        AdagradState::new(MAX_VECTOR_LENGTH + 1, adagrad_config(), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        RmsPropState::new(MAX_VECTOR_LENGTH + 1, rmsprop_config(), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
    assert_eq!(
        LionState::new(MAX_VECTOR_LENGTH + 1, lion_config(), zero)
            .unwrap_err()
            .kind,
        Kind::VectorLength
    );
}

#[test]
fn diagnostic_paths_are_stable_across_repeated_failures() {
    let state = AdagradState::new(1, adagrad_config(), LIMITS).unwrap();
    let weights = v(&[1.0]);
    let gradient = v(&[f64::MAX]);
    let first = state
        .step(&weights, &gradient, 0.1, LIMITS)
        .unwrap_err();
    let second = state
        .step(&weights, &gradient, 0.1, LIMITS)
        .unwrap_err();
    assert_eq!(first.kind, second.kind);
    assert_eq!(first.message, second.message);
    assert_eq!(state.step_count(), 0);
}

#[test]
fn all_zero_gradients_have_predictable_state_transitions() {
    let weights = v(&[1.0, -2.0]);
    let zeros = v(&[0.0, 0.0]);

    let momentum = MomentumState::new(2, momentum_config(), LIMITS)
        .unwrap()
        .step(&weights, &zeros, 0.1, LIMITS)
        .unwrap();
    assert_eq!(momentum.weights, weights);
    assert_eq!(momentum.state.velocity(), &zeros);

    let adagrad = AdagradState::new(2, adagrad_config(), LIMITS)
        .unwrap()
        .step(&weights, &zeros, 0.1, LIMITS)
        .unwrap();
    assert_eq!(adagrad.weights, weights);
    assert_eq!(adagrad.state.sum_squares(), &zeros);
    assert_eq!(adagrad.state.step_count(), 1);

    let rmsprop = RmsPropState::new(2, rmsprop_config(), LIMITS)
        .unwrap()
        .step(&weights, &zeros, 0.1, LIMITS)
        .unwrap();
    assert_eq!(rmsprop.weights, weights);
    assert_eq!(rmsprop.state.square_average(), &zeros);
    assert_eq!(rmsprop.state.step_count(), 1);

    let lion = LionState::new(2, lion_config(), LIMITS)
        .unwrap()
        .step(&weights, &zeros, 0.1, LIMITS)
        .unwrap();
    assert_eq!(lion.weights, weights);
    assert_eq!(lion.state.momentum(), &zeros);
    assert_eq!(lion.state.step_count(), 1);
}

#[test]
fn optimizer_outputs_remain_finite_for_representable_reference_cases() {
    let cases = [
        (v(&[1e-200, -1e-200]), v(&[1e-200, -1e-200])),
        (v(&[1e100, -1e100]), v(&[1e50, -1e50])),
        (v(&[0.0, -0.0]), v(&[0.0, 0.0])),
    ];
    for (weights, gradients) in cases {
        let outputs = [
            MomentumState::new(2, momentum_config(), LIMITS)
                .unwrap()
                .step(&weights, &gradients, 1e-3, LIMITS)
                .unwrap()
                .weights,
            AdagradState::new(2, adagrad_config(), LIMITS)
                .unwrap()
                .step(&weights, &gradients, 1e-3, LIMITS)
                .unwrap()
                .weights,
            RmsPropState::new(2, rmsprop_config(), LIMITS)
                .unwrap()
                .step(&weights, &gradients, 1e-3, LIMITS)
                .unwrap()
                .weights,
            LionState::new(2, lion_config(), LIMITS)
                .unwrap()
                .step(&weights, &gradients, 1e-3, LIMITS)
                .unwrap()
                .weights,
        ];
        for output in outputs {
            assert!(cells(&output).into_iter().all(f64::is_finite));
        }
    }
}
