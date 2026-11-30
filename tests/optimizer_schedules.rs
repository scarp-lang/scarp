use scarp::{
    diagnostics::DiagnosticKind as Kind,
    numeric::optimizer::{
        schedule::{LearningRateSchedule as Schedule, ScheduleState},
        OptimizerLimits,
    },
};

const LIMITS: OptimizerLimits = OptimizerLimits {
    max_steps: 10_000,
    max_vector_bytes: 0,
};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-13 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

#[test]
fn constant_is_step_invariant() {
    let schedule = Schedule::Constant { rate: 0.125 };
    for step in [0, 1, 17, 1_000_000, u64::MAX] {
        assert_eq!(schedule.at(step, LIMITS).unwrap(), 0.125);
    }
}

#[test]
fn linear_warmup_interpolates_and_clamps() {
    let schedule = Schedule::LinearWarmup {
        start: 0.1,
        end: 0.5,
        steps: 8,
    };
    for step in 0..=8 {
        close(
            schedule.at(step, LIMITS).unwrap(),
            0.1 + 0.4 * step as f64 / 8.0,
        );
    }
    assert_eq!(schedule.at(9, LIMITS).unwrap(), 0.5);
    assert_eq!(schedule.at(u64::MAX, LIMITS).unwrap(), 0.5);
}

#[test]
fn exponential_matches_scalar_reference_and_underflows_safely() {
    let schedule = Schedule::Exponential {
        initial: 0.8,
        gamma: 0.9,
    };
    for step in [0, 1, 2, 10, 100, 1000] {
        close(
            schedule.at(step, LIMITS).unwrap(),
            0.8 * 0.9_f64.powf(step as f64),
        );
    }
    assert_eq!(
        Schedule::Exponential {
            initial: 2.0,
            gamma: 0.0,
        }
        .at(0, LIMITS)
        .unwrap(),
        2.0
    );
    assert_eq!(
        Schedule::Exponential {
            initial: 2.0,
            gamma: 0.0,
        }
        .at(1, LIMITS)
        .unwrap(),
        0.0
    );
}

#[test]
fn inverse_time_matches_reference_for_small_and_huge_steps() {
    let schedule = Schedule::InverseTime {
        initial: 2.0,
        decay: 0.25,
    };
    for step in [0, 1, 3, 1000] {
        close(
            schedule.at(step, LIMITS).unwrap(),
            2.0 / (1.0 + 0.25 * step as f64),
        );
    }
    let huge = Schedule::InverseTime {
        initial: 1.0,
        decay: f64::MAX,
    };
    assert_eq!(huge.at(u64::MAX, LIMITS).unwrap(), 0.0);
}

#[test]
fn step_decay_changes_only_at_interval_boundaries() {
    let schedule = Schedule::StepDecay {
        initial: 1.0,
        gamma: 0.1,
        interval: 3,
    };
    let expected = [1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.01, 0.01];
    for (step, expected) in expected.into_iter().enumerate() {
        close(schedule.at(step as u64, LIMITS).unwrap(), expected);
    }
}

#[test]
fn cosine_has_exact_endpoints_and_is_monotone() {
    let schedule = Schedule::Cosine {
        initial: 1.0,
        minimum: 0.2,
        steps: 32,
    };
    assert_eq!(schedule.at(0, LIMITS).unwrap(), 1.0);
    assert_eq!(schedule.at(32, LIMITS).unwrap(), 0.2);
    assert_eq!(schedule.at(100, LIMITS).unwrap(), 0.2);
    let mut previous = f64::INFINITY;
    for step in 0..=32 {
        let value = schedule.at(step, LIMITS).unwrap();
        assert!(value <= previous);
        assert!((0.2..=1.0).contains(&value));
        previous = value;
    }
}

#[test]
fn polynomial_supports_linear_quadratic_and_fractional_decay() {
    for power in [0.5, 1.0, 2.0, 3.5] {
        let schedule = Schedule::Polynomial {
            initial: 2.0,
            end: 0.5,
            steps: 20,
            power,
        };
        for step in [0, 1, 7, 19] {
            let remaining = 1.0 - step as f64 / 20.0;
            let expected = 0.5 + 1.5 * remaining.powf(power);
            close(schedule.at(step, LIMITS).unwrap(), expected);
        }
        assert_eq!(schedule.at(20, LIMITS).unwrap(), 0.5);
        assert_eq!(schedule.at(u64::MAX, LIMITS).unwrap(), 0.5);
    }
}

#[test]
fn cosine_restarts_return_to_the_initial_rate() {
    let schedule = Schedule::CosineRestarts {
        initial: 1.0,
        minimum: 0.0,
        first_period: 2,
        multiplier: 2,
    };
    // periods: [0,2), [2,6), [6,14)
    assert_eq!(schedule.at(0, LIMITS).unwrap(), 1.0);
    assert_eq!(schedule.at(2, LIMITS).unwrap(), 1.0);
    assert_eq!(schedule.at(6, LIMITS).unwrap(), 1.0);
    close(schedule.at(1, LIMITS).unwrap(), 0.5);
    close(schedule.at(4, LIMITS).unwrap(), 0.5);
    close(schedule.at(10, LIMITS).unwrap(), 0.5);
}

#[test]
fn fixed_period_restarts_use_modulo_not_linear_iteration() {
    let schedule = Schedule::CosineRestarts {
        initial: 1.0,
        minimum: 0.0,
        first_period: 10,
        multiplier: 1,
    };
    let small = OptimizerLimits {
        max_steps: 5,
        max_vector_bytes: 0,
    };
    close(
        schedule.at(1_000_003, small).unwrap(),
        schedule.at(3, LIMITS).unwrap(),
    );
}

#[test]
fn growing_restarts_have_bounded_lookup_work() {
    let schedule = Schedule::CosineRestarts {
        initial: 1.0,
        minimum: 0.1,
        first_period: 1,
        multiplier: 2,
    };
    // Base evaluation costs four. Crossing 20 periods costs 20 more.
    schedule
        .at(
            (1_u64 << 20) - 1,
            OptimizerLimits {
                max_steps: 24,
                max_vector_bytes: 0,
            },
        )
        .unwrap();
    assert_eq!(
        schedule
            .at(
                (1_u64 << 20) - 1,
                OptimizerLimits {
                    max_steps: 23,
                    max_vector_bytes: 0,
                },
            )
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn warmup_cosine_joins_continuously_at_peak() {
    let schedule = Schedule::WarmupCosine {
        start: 0.0,
        peak: 1.0,
        minimum: 0.1,
        warmup_steps: 4,
        total_steps: 12,
    };
    assert_eq!(schedule.at(0, LIMITS).unwrap(), 0.0);
    assert_eq!(schedule.at(4, LIMITS).unwrap(), 1.0);
    assert_eq!(schedule.at(12, LIMITS).unwrap(), 0.1);
    assert_eq!(schedule.at(120, LIMITS).unwrap(), 0.1);
    for step in 0..4 {
        assert!(schedule.at(step + 1, LIMITS).unwrap() >= schedule.at(step, LIMITS).unwrap());
    }
    for step in 4..12 {
        assert!(schedule.at(step + 1, LIMITS).unwrap() <= schedule.at(step, LIMITS).unwrap());
    }
}

#[test]
fn invalid_schedule_parameters_fail_before_work_is_charged() {
    let zero = OptimizerLimits {
        max_steps: 0,
        max_vector_bytes: 0,
    };
    let invalid = [
        Schedule::Constant { rate: -1.0 },
        Schedule::Constant { rate: f64::NAN },
        Schedule::LinearWarmup {
            start: 0.0,
            end: 1.0,
            steps: 0,
        },
        Schedule::Exponential {
            initial: 1.0,
            gamma: 1.1,
        },
        Schedule::InverseTime {
            initial: 1.0,
            decay: -0.1,
        },
        Schedule::StepDecay {
            initial: 1.0,
            gamma: 0.5,
            interval: 0,
        },
        Schedule::Cosine {
            initial: 0.1,
            minimum: 0.2,
            steps: 10,
        },
        Schedule::Polynomial {
            initial: 1.0,
            end: 0.0,
            steps: 10,
            power: 0.0,
        },
        Schedule::CosineRestarts {
            initial: 1.0,
            minimum: 0.0,
            first_period: 0,
            multiplier: 2,
        },
        Schedule::CosineRestarts {
            initial: 1.0,
            minimum: 0.0,
            first_period: 2,
            multiplier: 0,
        },
        Schedule::WarmupCosine {
            start: 0.0,
            peak: 1.0,
            minimum: 0.1,
            warmup_steps: 10,
            total_steps: 10,
        },
    ];
    for schedule in invalid {
        assert_eq!(schedule.at(0, zero).unwrap_err().kind, Kind::NumericDomain);
    }
}

#[test]
fn valid_schedule_requires_base_work_budget() {
    let schedule = Schedule::Cosine {
        initial: 1.0,
        minimum: 0.0,
        steps: 10,
    };
    schedule
        .at(
            3,
            OptimizerLimits {
                max_steps: 4,
                max_vector_bytes: 0,
            },
        )
        .unwrap();
    assert_eq!(
        schedule
            .at(
                3,
                OptimizerLimits {
                    max_steps: 3,
                    max_vector_bytes: 0,
                },
            )
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
}

#[test]
fn state_checkpoint_restore_replays_exact_sequence() {
    let schedule = Schedule::Exponential {
        initial: 1.0,
        gamma: 0.95,
    };
    let mut state = ScheduleState::new(schedule).unwrap();
    let mut prefix = Vec::new();
    for _ in 0..17 {
        let advance = state.advance(LIMITS).unwrap();
        prefix.push(advance.rate);
        state = advance.state;
    }
    let restored = ScheduleState::restore(schedule, state.step_count()).unwrap();
    assert_eq!(restored, state);
    for _ in 0..20 {
        let a = state.advance(LIMITS).unwrap();
        let b = restored
            .schedule()
            .at(
                restored.step_count() + (state.step_count() - restored.step_count()),
                LIMITS,
            )
            .unwrap();
        assert_eq!(a.rate, b);
        state = a.state;
    }
    assert_eq!(prefix[0], 1.0);
}

#[test]
fn failed_state_advance_preserves_checkpoint() {
    let state = ScheduleState::new(Schedule::Cosine {
        initial: 1.0,
        minimum: 0.0,
        steps: 100,
    })
    .unwrap();
    let before = state;
    assert_eq!(
        state
            .advance(OptimizerLimits {
                max_steps: 3,
                max_vector_bytes: 0,
            })
            .unwrap_err()
            .kind,
        Kind::ExecutionLimit
    );
    assert_eq!(state, before);
}

#[test]
fn exhausted_state_counter_is_rejected_without_evaluating_schedule() {
    let state = ScheduleState::restore(Schedule::Constant { rate: 0.1 }, u64::MAX).unwrap();
    assert_eq!(
        state.advance(LIMITS).unwrap_err().kind,
        Kind::ExecutionLimit
    );
    assert_eq!(state.step_count(), u64::MAX);
}

#[test]
fn zero_initial_schedules_remain_exact_zero() {
    for schedule in [
        Schedule::Constant { rate: 0.0 },
        Schedule::Exponential {
            initial: 0.0,
            gamma: 0.5,
        },
        Schedule::InverseTime {
            initial: 0.0,
            decay: f64::MAX,
        },
        Schedule::StepDecay {
            initial: 0.0,
            gamma: 0.5,
            interval: 1,
        },
        Schedule::Cosine {
            initial: 0.0,
            minimum: 0.0,
            steps: 2,
        },
        Schedule::Polynomial {
            initial: 0.0,
            end: 0.0,
            steps: 2,
            power: 2.0,
        },
    ] {
        assert_eq!(schedule.at(0, LIMITS).unwrap(), 0.0);
        assert_eq!(schedule.at(u64::MAX, LIMITS).unwrap(), 0.0);
    }
}

#[test]
fn schedules_never_use_vector_payload_budget() {
    let no_payload = OptimizerLimits {
        max_steps: 10_000,
        max_vector_bytes: 0,
    };
    for schedule in [
        Schedule::Constant { rate: 0.1 },
        Schedule::Exponential {
            initial: 0.1,
            gamma: 0.9,
        },
        Schedule::Cosine {
            initial: 0.1,
            minimum: 0.01,
            steps: 10,
        },
    ] {
        schedule.at(5, no_payload).unwrap();
    }
}

#[test]
fn deterministic_dense_sequences_match_direct_formulas() {
    let exponential = Schedule::Exponential {
        initial: 0.7,
        gamma: 0.97,
    };
    let inverse = Schedule::InverseTime {
        initial: 0.7,
        decay: 0.03,
    };
    let polynomial = Schedule::Polynomial {
        initial: 0.7,
        end: 0.05,
        steps: 200,
        power: 2.5,
    };
    for step in 0..200_u64 {
        close(
            exponential.at(step, LIMITS).unwrap(),
            0.7 * 0.97_f64.powf(step as f64),
        );
        close(
            inverse.at(step, LIMITS).unwrap(),
            0.7 / (1.0 + 0.03 * step as f64),
        );
        let remaining = 1.0 - step as f64 / 200.0;
        close(
            polynomial.at(step, LIMITS).unwrap(),
            0.05 + 0.65 * remaining.powf(2.5),
        );
    }
}
