//! Deterministic, allocation-free learning-rate schedules.
//!
//! Schedules are immutable value descriptions. `ScheduleState` advances by
//! returning a new snapshot so a failed update cannot partially consume a
//! training step. All public evaluation paths charge an explicit work budget.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    value::{finite_number, FiniteFloat},
};

use super::OptimizerLimits;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LearningRateSchedule {
    /// Keep one nonnegative finite rate for every step.
    Constant { rate: f64 },
    /// Interpolate from `start` at step zero to `end` at `steps`, then hold.
    LinearWarmup { start: f64, end: f64, steps: u64 },
    /// `initial * gamma^step`, with gamma restricted to [0, 1].
    Exponential { initial: f64, gamma: f64 },
    /// `initial / (1 + decay * step)`.
    InverseTime { initial: f64, decay: f64 },
    /// Multiply by `gamma` after every complete `interval` steps.
    StepDecay {
        initial: f64,
        gamma: f64,
        interval: u64,
    },
    /// Cosine interpolation from `initial` to `minimum`, clamped at `steps`.
    Cosine {
        initial: f64,
        minimum: f64,
        steps: u64,
    },
    /// Polynomial interpolation from `initial` to `end`, clamped at `steps`.
    Polynomial {
        initial: f64,
        end: f64,
        steps: u64,
        power: f64,
    },
    /// Cosine cycles whose integer period grows by `multiplier` after a restart.
    CosineRestarts {
        initial: f64,
        minimum: f64,
        first_period: u64,
        multiplier: u32,
    },
    /// Linear warmup followed by one cosine decay. The peak is reached exactly
    /// at `warmup_steps`; the minimum is reached at `total_steps`.
    WarmupCosine {
        start: f64,
        peak: f64,
        minimum: f64,
        warmup_steps: u64,
        total_steps: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScheduleState {
    schedule: LearningRateSchedule,
    step: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScheduleAdvance {
    pub rate: f64,
    pub state: ScheduleState,
}

fn domain(message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::NumericDomain, Span::default(), message)
}

fn nonnegative(value: f64, message: &str) -> Result<(), Diagnostic> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(domain(message))
    }
}

fn unit_interval(value: f64, message: &str) -> Result<(), Diagnostic> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(domain(message))
    }
}

fn rate(value: f64) -> Result<f64, Diagnostic> {
    finite_number(value, Span::default())
        .map(FiniteFloat::get)
        .and_then(|value| {
            if value >= 0.0 {
                Ok(value)
            } else {
                Err(domain("learning-rate schedule produced a negative rate"))
            }
        })
}

impl LearningRateSchedule {
    pub fn validate(self) -> Result<Self, Diagnostic> {
        match self {
            Self::Constant { rate } => {
                nonnegative(
                    rate,
                    "constant learning rate must be finite and nonnegative",
                )?;
            }
            Self::LinearWarmup { start, end, steps } => {
                nonnegative(start, "warmup start rate must be finite and nonnegative")?;
                nonnegative(end, "warmup end rate must be finite and nonnegative")?;
                if steps == 0 {
                    return Err(domain("linear warmup requires at least one step"));
                }
            }
            Self::Exponential { initial, gamma } => {
                nonnegative(
                    initial,
                    "exponential initial rate must be finite and nonnegative",
                )?;
                unit_interval(gamma, "exponential gamma must be finite and in [0, 1]")?;
            }
            Self::InverseTime { initial, decay } => {
                nonnegative(
                    initial,
                    "inverse-time initial rate must be finite and nonnegative",
                )?;
                nonnegative(decay, "inverse-time decay must be finite and nonnegative")?;
            }
            Self::StepDecay {
                initial,
                gamma,
                interval,
            } => {
                nonnegative(
                    initial,
                    "step-decay initial rate must be finite and nonnegative",
                )?;
                unit_interval(gamma, "step-decay gamma must be finite and in [0, 1]")?;
                if interval == 0 {
                    return Err(domain("step decay interval must be positive"));
                }
            }
            Self::Cosine {
                initial,
                minimum,
                steps,
            } => {
                validate_range(initial, minimum, "cosine")?;
                if steps == 0 {
                    return Err(domain("cosine decay requires at least one step"));
                }
            }
            Self::Polynomial {
                initial,
                end,
                steps,
                power,
            } => {
                validate_range(initial, end, "polynomial")?;
                if steps == 0 {
                    return Err(domain("polynomial decay requires at least one step"));
                }
                if !power.is_finite() || power <= 0.0 {
                    return Err(domain("polynomial decay power must be finite and positive"));
                }
            }
            Self::CosineRestarts {
                initial,
                minimum,
                first_period,
                multiplier,
            } => {
                validate_range(initial, minimum, "cosine restart")?;
                if first_period == 0 {
                    return Err(domain("cosine restart first period must be positive"));
                }
                if multiplier == 0 {
                    return Err(domain("cosine restart multiplier must be positive"));
                }
            }
            Self::WarmupCosine {
                start,
                peak,
                minimum,
                warmup_steps,
                total_steps,
            } => {
                nonnegative(start, "warmup-cosine start must be finite and nonnegative")?;
                nonnegative(peak, "warmup-cosine peak must be finite and nonnegative")?;
                nonnegative(
                    minimum,
                    "warmup-cosine minimum must be finite and nonnegative",
                )?;
                if minimum > peak {
                    return Err(domain("warmup-cosine minimum cannot exceed its peak"));
                }
                if warmup_steps == 0 || total_steps <= warmup_steps {
                    return Err(domain(
                        "warmup-cosine requires positive warmup and a later total step",
                    ));
                }
            }
        }
        Ok(self)
    }

    pub fn at(self, step: u64, limits: OptimizerLimits) -> Result<f64, Diagnostic> {
        let mut budget = limits.budget();
        self.at_with_budget(step, &mut budget)
    }

    pub(crate) fn at_with_budget(self, step: u64, budget: &mut Budget) -> Result<f64, Diagnostic> {
        self.validate()?;
        let span = Span::default();
        // Validation is constant-time. Restart lookup may cross logarithmically
        // many periods; every crossing is charged below.
        budget.charge(4, span)?;
        match self {
            Self::Constant { rate: value } => rate(value),
            Self::LinearWarmup { start, end, steps } => {
                let progress = step.min(steps) as f64 / steps as f64;
                rate(start + (end - start) * progress)
            }
            Self::Exponential { initial, gamma } => {
                if initial == 0.0 || gamma == 0.0 && step != 0 {
                    return Ok(0.0);
                }
                exponential_rate(initial, gamma, step)
            }
            Self::InverseTime { initial, decay } => {
                if initial == 0.0 {
                    return Ok(0.0);
                }
                let scaled = decay * step as f64;
                if scaled.is_infinite() {
                    // The product can overflow even though the rate remains representable.
                    return rate((initial / decay) / (step as f64 + 1.0 / decay));
                }
                rate(initial / (1.0 + scaled))
            }
            Self::StepDecay {
                initial,
                gamma,
                interval,
            } => {
                let exponent = step / interval;
                if initial == 0.0 || gamma == 0.0 && exponent != 0 {
                    return Ok(0.0);
                }
                exponential_rate(initial, gamma, exponent)
            }
            Self::Cosine {
                initial,
                minimum,
                steps,
            } => cosine(initial, minimum, step.min(steps), steps),
            Self::Polynomial {
                initial,
                end,
                steps,
                power,
            } => {
                if step >= steps {
                    return Ok(end);
                }
                let remaining = 1.0 - step as f64 / steps as f64;
                rate(end + (initial - end) * remaining.powf(power))
            }
            Self::CosineRestarts {
                initial,
                minimum,
                first_period,
                multiplier,
            } => {
                let (position, period) = restart_position(step, first_period, multiplier, budget)?;
                cosine(initial, minimum, position, period)
            }
            Self::WarmupCosine {
                start,
                peak,
                minimum,
                warmup_steps,
                total_steps,
            } => {
                if step <= warmup_steps {
                    let progress = step as f64 / warmup_steps as f64;
                    return rate(start + (peak - start) * progress);
                }
                let decay_steps = total_steps - warmup_steps;
                let position = (step - warmup_steps).min(decay_steps);
                cosine(peak, minimum, position, decay_steps)
            }
        }
    }
}

fn exponential_rate(initial: f64, gamma: f64, step: u64) -> Result<f64, Diagnostic> {
    let factor = gamma.powf(step as f64);
    // The factor can underflow long before the scaled rate itself does.
    if factor < f64::MIN_POSITIVE && initial > 1.0 {
        rate((initial.ln() + (step as f64) * gamma.ln()).exp())
    } else {
        rate(initial * factor)
    }
}
fn validate_range(initial: f64, minimum: f64, name: &str) -> Result<(), Diagnostic> {
    nonnegative(
        initial,
        &format!("{name} initial rate must be finite and nonnegative"),
    )?;
    nonnegative(
        minimum,
        &format!("{name} minimum rate must be finite and nonnegative"),
    )?;
    if minimum > initial {
        return Err(domain(&format!(
            "{name} minimum cannot exceed its initial rate"
        )));
    }
    Ok(())
}

fn cosine(initial: f64, minimum: f64, step: u64, steps: u64) -> Result<f64, Diagnostic> {
    debug_assert!(steps != 0 && step <= steps);
    if step == steps {
        return Ok(minimum);
    }
    if initial == minimum {
        return Ok(initial);
    }
    let phase = std::f64::consts::PI * step as f64 / steps as f64;
    let weight = 0.5 * (1.0 + phase.cos());
    rate(minimum + (initial - minimum) * weight)
}

fn restart_position(
    step: u64,
    first_period: u64,
    multiplier: u32,
    budget: &mut Budget,
) -> Result<(u64, u64), Diagnostic> {
    let mut position = step;
    let mut period = first_period;
    loop {
        if position < period {
            return Ok((position, period));
        }
        budget.charge(1, Span::default())?;
        position -= period;
        if multiplier == 1 {
            position %= period;
            return Ok((position, period));
        }
        let next = period.saturating_mul(u64::from(multiplier));
        if next == period || next == u64::MAX {
            // Once growth saturates, every representable remaining step falls
            // inside this final period after at most one modulo operation.
            return Ok((position.min(u64::MAX - 1), u64::MAX));
        }
        period = next;
    }
}

impl ScheduleState {
    pub fn new(schedule: LearningRateSchedule) -> Result<Self, Diagnostic> {
        Ok(Self {
            schedule: schedule.validate()?,
            step: 0,
        })
    }

    pub fn restore(schedule: LearningRateSchedule, step: u64) -> Result<Self, Diagnostic> {
        Ok(Self {
            schedule: schedule.validate()?,
            step,
        })
    }

    pub fn schedule(&self) -> LearningRateSchedule {
        self.schedule
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn current(&self, limits: OptimizerLimits) -> Result<f64, Diagnostic> {
        self.schedule.at(self.step, limits)
    }

    /// Return the current rate and a state advanced by one step. The state is
    /// unchanged when the work budget, numerical evaluation or counter fails.
    pub fn advance(&self, limits: OptimizerLimits) -> Result<ScheduleAdvance, Diagnostic> {
        let mut budget = limits.budget();
        self.advance_with_budget(&mut budget)
    }

    pub(crate) fn advance_with_budget(
        &self,
        budget: &mut Budget,
    ) -> Result<ScheduleAdvance, Diagnostic> {
        let next = self.step.checked_add(1).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::ExecutionLimit,
                Span::default(),
                "learning-rate schedule step counter exhausted",
            )
        })?;
        let rate = self.schedule.at_with_budget(self.step, budget)?;
        Ok(ScheduleAdvance {
            rate,
            state: Self {
                schedule: self.schedule,
                step: next,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits(steps: u64) -> OptimizerLimits {
        OptimizerLimits {
            max_steps: steps,
            max_vector_bytes: 0,
        }
    }

    #[test]
    fn constant_and_warmup_boundaries() {
        let constant = LearningRateSchedule::Constant { rate: 0.25 };
        assert_eq!(constant.at(0, limits(4)).unwrap(), 0.25);
        assert_eq!(constant.at(u64::MAX, limits(4)).unwrap(), 0.25);
        let warmup = LearningRateSchedule::LinearWarmup {
            start: 0.0,
            end: 1.0,
            steps: 4,
        };
        assert_eq!(warmup.at(0, limits(4)).unwrap(), 0.0);
        assert_eq!(warmup.at(2, limits(4)).unwrap(), 0.5);
        assert_eq!(warmup.at(4, limits(4)).unwrap(), 1.0);
        assert_eq!(warmup.at(40, limits(4)).unwrap(), 1.0);
    }

    #[test]
    fn state_advance_is_immutable() {
        let state = ScheduleState::new(LearningRateSchedule::Exponential {
            initial: 1.0,
            gamma: 0.5,
        })
        .unwrap();
        let first = state.advance(limits(4)).unwrap();
        let second = first.state.advance(limits(4)).unwrap();
        assert_eq!(first.rate, 1.0);
        assert_eq!(second.rate, 0.5);
        assert_eq!(state.step_count(), 0);
        assert_eq!(first.state.step_count(), 1);
        assert_eq!(second.state.step_count(), 2);
    }
}
