//! Adamax: immutable infinity-norm Adam, with an explicit work and byte budget.
//!
//! Unlike Adam, Adamax accumulates the magnitude envelope of gradients
//! instead of squaring them. This permits training on finite gradients whose
//! squares would overflow, while preserving deterministic checkpoint replay.

use super::{
    bias_correction, buffer, checked, domain, finish, length_error, nonnegative, AdamConfig,
    OptimizerLimits,
};
use crate::{
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    limits::Budget,
    value::{NumericVector, MAX_VECTOR_LENGTH},
};

#[derive(Debug, Clone, PartialEq)]
pub struct AdamaxState {
    config: AdamConfig,
    step: u64,
    momentum: NumericVector,
    infinity_norm: NumericVector,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AdamaxUpdate {
    pub weights: NumericVector,
    pub state: AdamaxState,
}

impl AdamaxState {
    /// Initialize zero momentum and magnitude envelopes sharing one buffer.
    /// Charges max(1,n) work and 8*n bytes.
    pub fn new(
        length: usize,
        config: AdamConfig,
        limits: OptimizerLimits,
    ) -> Result<Self, Diagnostic> {
        Self::new_with_budget(length, config, &mut limits.budget())
    }

    pub(crate) fn new_with_budget(
        length: usize,
        config: AdamConfig,
        budget: &mut Budget,
    ) -> Result<Self, Diagnostic> {
        config.validate()?;
        let span = Span::default();
        if length > MAX_VECTOR_LENGTH {
            return Err(length_error(span));
        }
        budget.charge((length as u64).max(1), span)?;
        let mut zeros = buffer(length, budget, span)?;
        zeros.resize(length, checked(0.0)?);
        let zeros = finish(zeros)?;
        Ok(Self {
            config,
            step: 0,
            momentum: zeros.clone(),
            infinity_norm: zeros,
        })
    }

    /// Restore a checkpoint with immutable, shared vectors.
    /// At step zero all moments must be zero. The envelope is nonnegative.
    pub fn restore(
        config: AdamConfig,
        step: u64,
        momentum: NumericVector,
        infinity_norm: NumericVector,
        limits: OptimizerLimits,
    ) -> Result<Self, Diagnostic> {
        Self::restore_with_budget(config, step, momentum, infinity_norm, &mut limits.budget())
    }

    pub(crate) fn restore_with_budget(
        config: AdamConfig,
        step: u64,
        momentum: NumericVector,
        infinity_norm: NumericVector,
        budget: &mut Budget,
    ) -> Result<Self, Diagnostic> {
        config.validate()?;
        let span = Span::default();
        if momentum.len() != infinity_norm.len() {
            return Err(length_error(span));
        }
        budget.charge((momentum.len() as u64).max(1), span)?;
        for (moment, magnitude) in momentum.as_slice().iter().zip(infinity_norm.as_slice()) {
            if magnitude.get() < 0.0
                || (step == 0 && (moment.get() != 0.0 || magnitude.get() != 0.0))
            {
                return Err(domain(span, "invalid Adamax checkpoint moments"));
            }
        }
        Ok(Self {
            config,
            step,
            momentum,
            infinity_norm,
        })
    }

    pub fn config(&self) -> AdamConfig {
        self.config
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn momentum(&self) -> &NumericVector {
        &self.momentum
    }

    pub fn infinity_norm(&self) -> &NumericVector {
        &self.infinity_norm
    }

    /// Adamax update: m = beta1*m + (1-beta1)*g,
    /// u = max(beta2*u, abs(g)), w -= rate * (m/(u+epsilon))/(1-beta1^t).
    /// A zero rate advances moments but leaves weights unchanged.
    /// Charges 20*n + 8 work and 24*n bytes, prepaid before allocating.
    pub fn step(
        &self,
        weights: &NumericVector,
        gradient: &NumericVector,
        rate: f64,
        limits: OptimizerLimits,
    ) -> Result<AdamaxUpdate, Diagnostic> {
        self.step_with_budget(weights, gradient, rate, &mut limits.budget())
    }

    pub(crate) fn step_with_budget(
        &self,
        weights: &NumericVector,
        gradient: &NumericVector,
        rate: f64,
        budget: &mut Budget,
    ) -> Result<AdamaxUpdate, Diagnostic> {
        let span = Span::default();
        let n = weights.len();
        if n != gradient.len() || n != self.momentum.len() {
            return Err(length_error(span));
        }
        nonnegative(rate, "Adamax learning rate must be finite and nonnegative")?;
        let step = self.step.checked_add(1).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::ExecutionLimit,
                span,
                "Adamax step counter exhausted",
            )
        })?;
        budget.charge(20 * n as u64 + 8, span)?;
        let mut next_weights = buffer(n, budget, span)?;
        let mut next_momentum = buffer(n, budget, span)?;
        let mut next_infinity_norm = buffer(n, budget, span)?;
        let AdamConfig {
            beta1,
            beta2,
            epsilon,
        } = self.config;
        let correction = bias_correction(beta1, step);
        for (((w, g), old_m), old_u) in weights
            .as_slice()
            .iter()
            .zip(gradient.as_slice())
            .zip(self.momentum.as_slice())
            .zip(self.infinity_norm.as_slice())
        {
            let g = g.get();
            let m = checked(beta1 * old_m.get() + (1.0 - beta1) * g)?.get();
            let u = checked((beta2 * old_u.get()).max(g.abs()))?.get();
            let next = if rate == 0.0 {
                w.get()
            } else {
                let denom = u + epsilon;
                // A finite quotient may survive overflow in the sum of two
                // positive finite quantities. Divide in scaled coordinates.
                let normalized = if denom.is_infinite() {
                    let scale = u.max(epsilon);
                    (m / scale) / ((u / scale) + (epsilon / scale))
                } else {
                    m / denom
                };
                let direction = checked(normalized / correction)?.get();
                let delta = checked(rate * direction)?.get();
                checked(w.get() - delta)?.get()
            };
            next_weights.push(checked(next)?);
            next_momentum.push(checked(m)?);
            next_infinity_norm.push(checked(u)?);
        }
        Ok(AdamaxUpdate {
            weights: finish(next_weights)?,
            state: Self {
                config: self.config,
                step,
                momentum: finish(next_momentum)?,
                infinity_norm: finish(next_infinity_norm)?,
            },
        })
    }
}
