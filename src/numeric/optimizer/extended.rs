//! Additional immutable, explicitly budgeted optimizer states.
//!
//! Every update returns a new weight vector and a new state snapshot. Input
//! vectors and previous states are never modified, so source-level aliases keep
//! stable values and failed updates cannot expose partially updated training data.

use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    numeric::{buffer, domain, length_error},
    value::{finite_number, NumericVector, MAX_VECTOR_LENGTH},
};

use super::{checked, finish, nonnegative, OptimizerLimits};

fn validate_length(length: usize) -> Result<(), Diagnostic> {
    if length > MAX_VECTOR_LENGTH {
        Err(length_error(Span::default()))
    } else {
        Ok(())
    }
}

fn same_lengths(values: &[&NumericVector]) -> Result<usize, Diagnostic> {
    let length = values.first().map_or(0, |value| value.len());
    if values.iter().all(|value| value.len() == length) {
        validate_length(length)?;
        Ok(length)
    } else {
        Err(length_error(Span::default()))
    }
}

fn zero_vector(length: usize, budget: &mut Budget) -> Result<NumericVector, Diagnostic> {
    validate_length(length)?;
    budget.charge((length as u64).max(1), Span::default())?;
    let mut values = buffer(length, budget, Span::default())?;
    values.resize(length, checked(0.0)?);
    finish(values)
}

fn finite_unit_interval(value: f64, inclusive_one: bool, message: &str) -> Result<(), Diagnostic> {
    let valid = value.is_finite()
        && value >= 0.0
        && if inclusive_one {
            value <= 1.0
        } else {
            value < 1.0
        };
    if valid {
        Ok(())
    } else {
        Err(domain(Span::default(), message))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MomentumConfig {
    pub momentum: f64,
    pub dampening: f64,
    pub nesterov: bool,
}

impl Default for MomentumConfig {
    fn default() -> Self {
        Self {
            momentum: 0.9,
            dampening: 0.0,
            nesterov: false,
        }
    }
}

impl MomentumConfig {
    fn validate(self) -> Result<(), Diagnostic> {
        finite_unit_interval(
            self.momentum,
            false,
            "momentum factor must be finite and in [0, 1)",
        )?;
        finite_unit_interval(
            self.dampening,
            true,
            "momentum dampening must be finite and in [0, 1]",
        )?;
        if self.nesterov && (self.momentum == 0.0 || self.dampening != 0.0) {
            return Err(domain(
                Span::default(),
                "Nesterov momentum requires positive momentum and zero dampening",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MomentumState {
    config: MomentumConfig,
    velocity: NumericVector,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MomentumUpdate {
    pub weights: NumericVector,
    pub state: MomentumState,
}

impl MomentumState {
    pub fn new(
        length: usize,
        config: MomentumConfig,
        limits: OptimizerLimits,
    ) -> Result<Self, Diagnostic> {
        let mut budget = limits.budget();
        Self::new_with_budget(length, config, &mut budget)
    }

    pub(crate) fn new_with_budget(
        length: usize,
        config: MomentumConfig,
        budget: &mut Budget,
    ) -> Result<Self, Diagnostic> {
        config.validate()?;
        Ok(Self {
            config,
            velocity: zero_vector(length, budget)?,
        })
    }

    pub fn restore(
        config: MomentumConfig,
        velocity: NumericVector,
        limits: OptimizerLimits,
    ) -> Result<Self, Diagnostic> {
        let mut budget = limits.budget();
        Self::restore_with_budget(config, velocity, &mut budget)
    }

    pub(crate) fn restore_with_budget(
        config: MomentumConfig,
        velocity: NumericVector,
        budget: &mut Budget,
    ) -> Result<Self, Diagnostic> {
        config.validate()?;
        validate_length(velocity.len())?;
        budget.charge((velocity.len() as u64).max(1), Span::default())?;
        Ok(Self { config, velocity })
    }

    pub fn config(&self) -> MomentumConfig {
        self.config
    }

    pub fn velocity(&self) -> &NumericVector {
        &self.velocity
    }

    pub fn step(
        &self,
        weights: &NumericVector,
        gradient: &NumericVector,
        rate: f64,
        limits: OptimizerLimits,
    ) -> Result<MomentumUpdate, Diagnostic> {
        let mut budget = limits.budget();
        self.step_with_budget(weights, gradient, rate, &mut budget)
    }

    pub(crate) fn step_with_budget(
        &self,
        weights: &NumericVector,
        gradient: &NumericVector,
        rate: f64,
        budget: &mut Budget,
    ) -> Result<MomentumUpdate, Diagnostic> {
        let n = same_lengths(&[weights, gradient, &self.velocity])?;
        nonnegative(
            rate,
            "momentum learning rate must be finite and nonnegative",
        )?;
        let span = Span::default();
        budget.charge(16 * n as u64 + 4, span)?;
        let mut next_weights = buffer(n, budget, span)?;
        let mut next_velocity = buffer(n, budget, span)?;
        let retain_gradient = 1.0 - self.config.dampening;
        for ((weight, gradient), velocity) in weights
            .as_slice()
            .iter()
            .zip(gradient.as_slice())
            .zip(self.velocity.as_slice())
        {
            let gradient = gradient.get();
            let velocity = finite_number(
                self.config.momentum * velocity.get() + retain_gradient * gradient,
                span,
            )?
            .get();
            let direction = if self.config.nesterov {
                finite_number(gradient + self.config.momentum * velocity, span)?.get()
            } else {
                velocity
            };
            let next = if rate == 0.0 {
                weight.get()
            } else {
                finite_number(weight.get() - rate * direction, span)?.get()
            };
            next_weights.push(finite_number(next, span)?);
            next_velocity.push(finite_number(velocity, span)?);
        }
        Ok(MomentumUpdate {
            weights: finish(next_weights)?,
            state: Self {
                config: self.config,
                velocity: finish(next_velocity)?,
            },
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdagradConfig {
    pub epsilon: f64,
}

impl Default for AdagradConfig {
    fn default() -> Self {
        Self { epsilon: 1e-10 }
    }
}

impl AdagradConfig {
    fn validate(self) -> Result<(), Diagnostic> {
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            Err(domain(
                Span::default(),
                "Adagrad epsilon must be finite and positive",
            ))
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AdagradState {
    config: AdagradConfig,
    sum_squares: NumericVector,
    step: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AdagradUpdate {
    pub weights: NumericVector,
    pub state: AdagradState,
}

impl AdagradState {
    pub fn new(
        length: usize,
        config: AdagradConfig,
        limits: OptimizerLimits,
    ) -> Result<Self, Diagnostic> {
        let mut budget = limits.budget();
        Self::new_with_budget(length, config, &mut budget)
    }

    pub(crate) fn new_with_budget(
        length: usize,
        config: AdagradConfig,
        budget: &mut Budget,
    ) -> Result<Self, Diagnostic> {
        config.validate()?;
        Ok(Self {
            config,
            sum_squares: zero_vector(length, budget)?,
            step: 0,
        })
    }

    pub fn restore(
        config: AdagradConfig,
        step: u64,
        sum_squares: NumericVector,
        limits: OptimizerLimits,
    ) -> Result<Self, Diagnostic> {
        let mut budget = limits.budget();
        Self::restore_with_budget(config, step, sum_squares, &mut budget)
    }

    pub(crate) fn restore_with_budget(
        config: AdagradConfig,
        step: u64,
        sum_squares: NumericVector,
        budget: &mut Budget,
    ) -> Result<Self, Diagnostic> {
        config.validate()?;
        validate_length(sum_squares.len())?;
        budget.charge((sum_squares.len() as u64).max(1), Span::default())?;
        if sum_squares.as_slice().iter().any(|value| value.get() < 0.0) {
            return Err(domain(
                Span::default(),
                "Adagrad accumulated squares must be nonnegative",
            ));
        }
        if step == 0
            && sum_squares
                .as_slice()
                .iter()
                .any(|value| value.get() != 0.0)
        {
            return Err(domain(
                Span::default(),
                "Adagrad step-zero checkpoint must contain zero accumulated squares",
            ));
        }
        Ok(Self {
            config,
            sum_squares,
            step,
        })
    }

    pub fn config(&self) -> AdagradConfig {
        self.config
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn sum_squares(&self) -> &NumericVector {
        &self.sum_squares
    }

    pub fn step(
        &self,
        weights: &NumericVector,
        gradient: &NumericVector,
        rate: f64,
        limits: OptimizerLimits,
    ) -> Result<AdagradUpdate, Diagnostic> {
        let mut budget = limits.budget();
        self.step_with_budget(weights, gradient, rate, &mut budget)
    }

    pub(crate) fn step_with_budget(
        &self,
        weights: &NumericVector,
        gradient: &NumericVector,
        rate: f64,
        budget: &mut Budget,
    ) -> Result<AdagradUpdate, Diagnostic> {
        let n = same_lengths(&[weights, gradient, &self.sum_squares])?;
        nonnegative(rate, "Adagrad learning rate must be finite and nonnegative")?;
        let step = self.step.checked_add(1).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::ExecutionLimit,
                Span::default(),
                "Adagrad step counter exhausted",
            )
        })?;
        let span = Span::default();
        budget.charge(18 * n as u64 + 4, span)?;
        let mut next_weights = buffer(n, budget, span)?;
        let mut next_sum = buffer(n, budget, span)?;
        for ((weight, gradient), total) in weights
            .as_slice()
            .iter()
            .zip(gradient.as_slice())
            .zip(self.sum_squares.as_slice())
        {
            let gradient = gradient.get();
            let square = finite_number(gradient * gradient, span)?.get();
            let total = finite_number(total.get() + square, span)?.get();
            let next = if rate == 0.0 {
                weight.get()
            } else {
                let denominator = finite_number(total.sqrt() + self.config.epsilon, span)?.get();
                finite_number(weight.get() - rate * (gradient / denominator), span)?.get()
            };
            next_weights.push(finite_number(next, span)?);
            next_sum.push(finite_number(total, span)?);
        }
        Ok(AdagradUpdate {
            weights: finish(next_weights)?,
            state: Self {
                config: self.config,
                sum_squares: finish(next_sum)?,
                step,
            },
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsPropConfig {
    pub alpha: f64,
    pub epsilon: f64,
}

impl Default for RmsPropConfig {
    fn default() -> Self {
        Self {
            alpha: 0.99,
            epsilon: 1e-8,
        }
    }
}

impl RmsPropConfig {
    fn validate(self) -> Result<(), Diagnostic> {
        finite_unit_interval(
            self.alpha,
            false,
            "RMSProp alpha must be finite and in [0, 1)",
        )?;
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(domain(
                Span::default(),
                "RMSProp epsilon must be finite and positive",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RmsPropState {
    config: RmsPropConfig,
    square_average: NumericVector,
    step: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RmsPropUpdate {
    pub weights: NumericVector,
    pub state: RmsPropState,
}

impl RmsPropState {
    pub fn new(
        length: usize,
        config: RmsPropConfig,
        limits: OptimizerLimits,
    ) -> Result<Self, Diagnostic> {
        let mut budget = limits.budget();
        Self::new_with_budget(length, config, &mut budget)
    }

    pub(crate) fn new_with_budget(
        length: usize,
        config: RmsPropConfig,
        budget: &mut Budget,
    ) -> Result<Self, Diagnostic> {
        config.validate()?;
        Ok(Self {
            config,
            square_average: zero_vector(length, budget)?,
            step: 0,
        })
    }

    pub fn restore(
        config: RmsPropConfig,
        step: u64,
        square_average: NumericVector,
        limits: OptimizerLimits,
    ) -> Result<Self, Diagnostic> {
        let mut budget = limits.budget();
        Self::restore_with_budget(config, step, square_average, &mut budget)
    }

    pub(crate) fn restore_with_budget(
        config: RmsPropConfig,
        step: u64,
        square_average: NumericVector,
        budget: &mut Budget,
    ) -> Result<Self, Diagnostic> {
        config.validate()?;
        validate_length(square_average.len())?;
        budget.charge((square_average.len() as u64).max(1), Span::default())?;
        if square_average
            .as_slice()
            .iter()
            .any(|value| value.get() < 0.0)
        {
            return Err(domain(
                Span::default(),
                "RMSProp square averages must be nonnegative",
            ));
        }
        if step == 0
            && square_average
                .as_slice()
                .iter()
                .any(|value| value.get() != 0.0)
        {
            return Err(domain(
                Span::default(),
                "RMSProp step-zero checkpoint must contain zero square averages",
            ));
        }
        Ok(Self {
            config,
            square_average,
            step,
        })
    }

    pub fn config(&self) -> RmsPropConfig {
        self.config
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn square_average(&self) -> &NumericVector {
        &self.square_average
    }

    pub fn step(
        &self,
        weights: &NumericVector,
        gradient: &NumericVector,
        rate: f64,
        limits: OptimizerLimits,
    ) -> Result<RmsPropUpdate, Diagnostic> {
        let mut budget = limits.budget();
        self.step_with_budget(weights, gradient, rate, &mut budget)
    }

    pub(crate) fn step_with_budget(
        &self,
        weights: &NumericVector,
        gradient: &NumericVector,
        rate: f64,
        budget: &mut Budget,
    ) -> Result<RmsPropUpdate, Diagnostic> {
        let n = same_lengths(&[weights, gradient, &self.square_average])?;
        nonnegative(rate, "RMSProp learning rate must be finite and nonnegative")?;
        let step = self.step.checked_add(1).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::ExecutionLimit,
                Span::default(),
                "RMSProp step counter exhausted",
            )
        })?;
        let span = Span::default();
        budget.charge(20 * n as u64 + 4, span)?;
        let mut next_weights = buffer(n, budget, span)?;
        let mut next_square = buffer(n, budget, span)?;
        let gradient_scale = (1.0 - self.config.alpha).sqrt();
        for ((weight, gradient), average) in weights
            .as_slice()
            .iter()
            .zip(gradient.as_slice())
            .zip(self.square_average.as_slice())
        {
            let gradient = gradient.get();
            let scaled = finite_number(gradient_scale * gradient, span)?.get();
            let square = finite_number(scaled * scaled, span)?.get();
            let average = finite_number(self.config.alpha * average.get() + square, span)?.get();
            let next = if rate == 0.0 {
                weight.get()
            } else {
                let denominator = finite_number(average.sqrt() + self.config.epsilon, span)?.get();
                finite_number(weight.get() - rate * (gradient / denominator), span)?.get()
            };
            next_weights.push(finite_number(next, span)?);
            next_square.push(finite_number(average, span)?);
        }
        Ok(RmsPropUpdate {
            weights: finish(next_weights)?,
            state: Self {
                config: self.config,
                square_average: finish(next_square)?,
                step,
            },
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LionConfig {
    pub beta1: f64,
    pub beta2: f64,
}

impl Default for LionConfig {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.99,
        }
    }
}

impl LionConfig {
    fn validate(self) -> Result<(), Diagnostic> {
        finite_unit_interval(self.beta1, false, "Lion beta1 must be finite and in [0, 1)")?;
        finite_unit_interval(self.beta2, false, "Lion beta2 must be finite and in [0, 1)")?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LionState {
    config: LionConfig,
    momentum: NumericVector,
    step: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LionUpdate {
    pub weights: NumericVector,
    pub state: LionState,
}

impl LionState {
    pub fn new(
        length: usize,
        config: LionConfig,
        limits: OptimizerLimits,
    ) -> Result<Self, Diagnostic> {
        let mut budget = limits.budget();
        Self::new_with_budget(length, config, &mut budget)
    }

    pub(crate) fn new_with_budget(
        length: usize,
        config: LionConfig,
        budget: &mut Budget,
    ) -> Result<Self, Diagnostic> {
        config.validate()?;
        Ok(Self {
            config,
            momentum: zero_vector(length, budget)?,
            step: 0,
        })
    }

    pub fn restore(
        config: LionConfig,
        step: u64,
        momentum: NumericVector,
        limits: OptimizerLimits,
    ) -> Result<Self, Diagnostic> {
        let mut budget = limits.budget();
        Self::restore_with_budget(config, step, momentum, &mut budget)
    }

    pub(crate) fn restore_with_budget(
        config: LionConfig,
        step: u64,
        momentum: NumericVector,
        budget: &mut Budget,
    ) -> Result<Self, Diagnostic> {
        config.validate()?;
        validate_length(momentum.len())?;
        budget.charge((momentum.len() as u64).max(1), Span::default())?;
        if step == 0 && momentum.as_slice().iter().any(|value| value.get() != 0.0) {
            return Err(domain(
                Span::default(),
                "Lion step-zero checkpoint must contain zero momentum",
            ));
        }
        Ok(Self {
            config,
            momentum,
            step,
        })
    }

    pub fn config(&self) -> LionConfig {
        self.config
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn momentum(&self) -> &NumericVector {
        &self.momentum
    }

    pub fn step(
        &self,
        weights: &NumericVector,
        gradient: &NumericVector,
        rate: f64,
        limits: OptimizerLimits,
    ) -> Result<LionUpdate, Diagnostic> {
        let mut budget = limits.budget();
        self.step_with_budget(weights, gradient, rate, &mut budget)
    }

    pub(crate) fn step_with_budget(
        &self,
        weights: &NumericVector,
        gradient: &NumericVector,
        rate: f64,
        budget: &mut Budget,
    ) -> Result<LionUpdate, Diagnostic> {
        let n = same_lengths(&[weights, gradient, &self.momentum])?;
        nonnegative(rate, "Lion learning rate must be finite and nonnegative")?;
        let step = self.step.checked_add(1).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::ExecutionLimit,
                Span::default(),
                "Lion step counter exhausted",
            )
        })?;
        let span = Span::default();
        budget.charge(18 * n as u64 + 4, span)?;
        let mut next_weights = buffer(n, budget, span)?;
        let mut next_momentum = buffer(n, budget, span)?;
        for ((weight, gradient), momentum) in weights
            .as_slice()
            .iter()
            .zip(gradient.as_slice())
            .zip(self.momentum.as_slice())
        {
            let gradient = gradient.get();
            let direction_value = finite_number(
                self.config.beta1 * momentum.get() + (1.0 - self.config.beta1) * gradient,
                span,
            )?
            .get();
            let direction = if direction_value > 0.0 {
                1.0
            } else if direction_value < 0.0 {
                -1.0
            } else {
                0.0
            };
            let next = if rate == 0.0 {
                weight.get()
            } else {
                finite_number(weight.get() - rate * direction, span)?.get()
            };
            let momentum = finite_number(
                self.config.beta2 * momentum.get() + (1.0 - self.config.beta2) * gradient,
                span,
            )?
            .get();
            next_weights.push(finite_number(next, span)?);
            next_momentum.push(finite_number(momentum, span)?);
        }
        Ok(LionUpdate {
            weights: finish(next_weights)?,
            state: Self {
                config: self.config,
                momentum: finish(next_momentum)?,
                step,
            },
        })
    }
}

/// Elementwise gradient-value clipping. Unchanged values share storage when
/// every element already lies inside the requested symmetric bound.
pub fn clip_value(
    gradient: &NumericVector,
    maximum: f64,
    limits: OptimizerLimits,
) -> Result<NumericVector, Diagnostic> {
    nonnegative(
        maximum,
        "gradient value bound must be finite and nonnegative",
    )?;
    validate_length(gradient.len())?;
    let span = Span::default();
    let mut budget = limits.budget();
    budget.charge((3 * gradient.len() as u64).max(1), span)?;
    if gradient
        .as_slice()
        .iter()
        .all(|value| value.get().abs() <= maximum)
    {
        return Ok(gradient.clone());
    }
    let mut output = buffer(gradient.len(), &mut budget, span)?;
    for value in gradient.as_slice() {
        output.push(finite_number(value.get().clamp(-maximum, maximum), span)?);
    }
    finish(output)
}
