//! Typed tensor training calls over the reusable optimizer engines.
//!
//! The source surface deliberately exposes immutable optimizer checkpoints.
//! Each update returns new weights and a new state; input tensors and state
//! snapshots remain shareable and valid after the call.

use super::{
    optimizer::{
        AdagradConfig, AdagradState, AdamConfig, AdamState, AdamaxState, LionConfig, LionState,
        MomentumConfig, MomentumState, RmsPropConfig, RmsPropState,
    },
    source_tensor::{self, tensor_shape},
    training,
};
use crate::{
    ast::{CallArgument, Expression},
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    evaluator::make_tuple,
    limits::Budget,
    types::SourceType,
    value::{finite_number, NumericTensor, NumericVector, Value, ValueType},
};

#[derive(Debug, Clone, Copy)]
pub(crate) enum TensorOptimizer {
    Sgd,
    AdamInitial,
    Adam,
    AdamW,
    AdamaxInitial,
    Adamax,
    MomentumInitial,
    Momentum,
    AdagradInitial,
    Adagrad,
    RmsPropInitial,
    RmsProp,
    LionInitial,
    Lion,
    Schedule(SourceSchedule),
}

impl TensorOptimizer {
    pub(crate) fn named(name: &str) -> Option<Self> {
        Some(match name {
            "tensor_sgd" => Self::Sgd,
            "tensor_adam_init" => Self::AdamInitial,
            "tensor_adam" => Self::Adam,
            "tensor_adamw" => Self::AdamW,
            "tensor_adamax_init" => Self::AdamaxInitial,
            "tensor_adamax" => Self::Adamax,
            "tensor_momentum_init" => Self::MomentumInitial,
            "tensor_momentum" => Self::Momentum,
            "tensor_adagrad_init" => Self::AdagradInitial,
            "tensor_adagrad" => Self::Adagrad,
            "tensor_rmsprop_init" => Self::RmsPropInitial,
            "tensor_rmsprop" => Self::RmsProp,
            "tensor_lion_init" => Self::LionInitial,
            "tensor_lion" => Self::Lion,
            _ => return SourceSchedule::named(name).map(Self::Schedule),
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Sgd => "tensor_sgd",
            Self::AdamInitial => "tensor_adam_init",
            Self::Adam => "tensor_adam",
            Self::AdamW => "tensor_adamw",
            Self::AdamaxInitial => "tensor_adamax_init",
            Self::Adamax => "tensor_adamax",
            Self::MomentumInitial => "tensor_momentum_init",
            Self::Momentum => "tensor_momentum",
            Self::AdagradInitial => "tensor_adagrad_init",
            Self::Adagrad => "tensor_adagrad",
            Self::RmsPropInitial => "tensor_rmsprop_init",
            Self::RmsProp => "tensor_rmsprop",
            Self::LionInitial => "tensor_lion_init",
            Self::Lion => "tensor_lion",
            Self::Schedule(schedule) => schedule.name(),
        }
    }

    fn arity(self) -> usize {
        match self {
            Self::Sgd => 3,
            Self::AdamInitial | Self::AdamaxInitial => 4,
            Self::Adam | Self::Adamax => 4,
            Self::AdamW => 5,
            Self::MomentumInitial => 4,
            Self::Momentum => 4,
            Self::AdagradInitial => 2,
            Self::Adagrad => 4,
            Self::RmsPropInitial => 3,
            Self::RmsProp => 4,
            Self::LionInitial => 3,
            Self::Lion => 4,
            Self::Schedule(schedule) => schedule.types().len(),
        }
    }

    pub(crate) fn infer(
        self,
        syntax: &Expression,
        arguments: &[CallArgument],
        types: &[SourceType],
        span: Span,
    ) -> Result<SourceType, Diagnostic> {
        let arity = self.arity();
        if arguments.len() != arity || arguments.iter().any(|arg| arg.label.is_some()) {
            return Err(Diagnostic::new(
                DiagnosticKind::CallArguments,
                span,
                format!("{} requires {arity} positional arguments", self.name()),
            ));
        }
        let kind = |position: usize| &types[arguments[position].expression];
        let at = |position: usize| syntax.nodes()[arguments[position].expression].span;
        if let Self::Schedule(schedule) = self {
            for (position, expected) in schedule.types().iter().enumerate() {
                crate::resolver::require_type(kind(position), *expected, at(position))?;
            }
            return Ok(ValueType::Float.into());
        }
        let weights = kind(0);
        tensor_shape(weights, at(0))?;
        match self {
            Self::Sgd => {
                crate::resolver::require_type(kind(1), weights, at(1))?;
                require_float(kind(2), at(2))?;
                Ok(weights.clone())
            }
            Self::AdamInitial | Self::AdamaxInitial => {
                require_float(kind(1), at(1))?;
                require_float(kind(2), at(2))?;
                require_float(kind(3), at(3))?;
                Ok(adam_state_type(weights))
            }
            Self::Adam | Self::AdamW | Self::Adamax => {
                crate::resolver::require_type(kind(1), weights, at(1))?;
                crate::resolver::require_type(kind(2), adam_state_type(weights), at(2))?;
                require_float(kind(3), at(3))?;
                if matches!(self, Self::AdamW) {
                    require_float(kind(4), at(4))?;
                }
                update_type(weights, adam_state_type(weights))
            }
            Self::MomentumInitial => {
                require_float(kind(1), at(1))?;
                require_float(kind(2), at(2))?;
                crate::resolver::require_type(kind(3), ValueType::Boolean, at(3))?;
                Ok(momentum_state_type(weights))
            }
            Self::Momentum => {
                crate::resolver::require_type(kind(1), weights, at(1))?;
                crate::resolver::require_type(kind(2), momentum_state_type(weights), at(2))?;
                require_float(kind(3), at(3))?;
                update_type(weights, momentum_state_type(weights))
            }
            Self::AdagradInitial => {
                require_float(kind(1), at(1))?;
                Ok(adagrad_state_type(weights))
            }
            Self::Adagrad => {
                crate::resolver::require_type(kind(1), weights, at(1))?;
                crate::resolver::require_type(kind(2), adagrad_state_type(weights), at(2))?;
                require_float(kind(3), at(3))?;
                update_type(weights, adagrad_state_type(weights))
            }
            Self::RmsPropInitial => {
                require_float(kind(1), at(1))?;
                require_float(kind(2), at(2))?;
                Ok(rmsprop_state_type(weights))
            }
            Self::RmsProp => {
                crate::resolver::require_type(kind(1), weights, at(1))?;
                crate::resolver::require_type(kind(2), rmsprop_state_type(weights), at(2))?;
                require_float(kind(3), at(3))?;
                update_type(weights, rmsprop_state_type(weights))
            }
            Self::LionInitial => {
                require_float(kind(1), at(1))?;
                require_float(kind(2), at(2))?;
                Ok(lion_state_type(weights))
            }
            Self::Lion => {
                crate::resolver::require_type(kind(1), weights, at(1))?;
                crate::resolver::require_type(kind(2), lion_state_type(weights), at(2))?;
                require_float(kind(3), at(3))?;
                update_type(weights, lion_state_type(weights))
            }
            Self::Schedule(_) => unreachable!("handled scalar schedule type"),
        }
    }

    pub(crate) fn evaluate(
        self,
        args: &[Value],
        budget: &mut Budget,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        self.run(args, budget, span).map_err(|mut error| {
            if error.span == Span::default() {
                error.span = span;
            }
            error
        })
    }

    fn run(self, args: &[Value], budget: &mut Budget, span: Span) -> Result<Value, Diagnostic> {
        if let Self::Schedule(schedule) = self {
            return schedule.evaluate(args, budget, span);
        }
        let weights = args[0].as_tensor().expect("typed optimizer weights");
        let shape = weights.shape();
        let wrap = |vector: NumericVector| {
            source_tensor::wrap(
                NumericTensor::from_vector(vector, shape).expect("optimizer preserves shape"),
            )
        };
        match self {
            Self::Sgd => {
                let gradient = tensor_vector(&args[1]);
                let rate = args[2].require_float(span)?;
                Ok(wrap(training::sgd_with_budget(
                    weights.as_vector(),
                    &gradient,
                    rate,
                    budget,
                    span,
                    span,
                )?))
            }
            Self::AdamInitial => {
                let config = AdamConfig {
                    beta1: args[1].require_float(span)?,
                    beta2: args[2].require_float(span)?,
                    epsilon: args[3].require_float(span)?,
                };
                let state = AdamState::new_with_budget(weights.len(), config, budget)?;
                encode_adam_state(&state, wrap, budget, span)
            }
            Self::Adam | Self::AdamW => {
                let gradient = tensor_vector(&args[1]);
                let state = decode_adam_state(&args[2], budget, span)?;
                let rate = args[3].require_float(span)?;
                let decay = if matches!(self, Self::AdamW) {
                    args[4].require_float(span)?
                } else {
                    0.0
                };
                let update =
                    state.adamw_with_budget(weights.as_vector(), &gradient, rate, decay, budget)?;
                let state = encode_adam_state(&update.state, wrap, budget, span)?;
                make_tuple([wrap(update.weights), state], budget, span)
            }
            Self::AdamaxInitial => {
                let config = AdamConfig {
                    beta1: args[1].require_float(span)?,
                    beta2: args[2].require_float(span)?,
                    epsilon: args[3].require_float(span)?,
                };
                let state = AdamaxState::new_with_budget(weights.len(), config, budget)?;
                encode_adamax_state(&state, wrap, budget, span)
            }
            Self::Adamax => {
                let gradient = tensor_vector(&args[1]);
                let state = decode_adamax_state(&args[2], budget, span)?;
                let rate = args[3].require_float(span)?;
                let update =
                    state.step_with_budget(weights.as_vector(), &gradient, rate, budget)?;
                let state = encode_adamax_state(&update.state, wrap, budget, span)?;
                make_tuple([wrap(update.weights), state], budget, span)
            }
            Self::MomentumInitial => {
                let config = MomentumConfig {
                    momentum: args[1].require_float(span)?,
                    dampening: args[2].require_float(span)?,
                    nesterov: args[3].require_boolean(span)?,
                };
                let state = MomentumState::new_with_budget(weights.len(), config, budget)?;
                encode_momentum_state(&state, wrap, budget, span)
            }
            Self::Momentum => {
                let gradient = tensor_vector(&args[1]);
                let state = decode_momentum_state(&args[2], budget, span)?;
                let rate = args[3].require_float(span)?;
                let update =
                    state.step_with_budget(weights.as_vector(), &gradient, rate, budget)?;
                let state = encode_momentum_state(&update.state, wrap, budget, span)?;
                make_tuple([wrap(update.weights), state], budget, span)
            }
            Self::AdagradInitial => {
                let config = AdagradConfig {
                    epsilon: args[1].require_float(span)?,
                };
                let state = AdagradState::new_with_budget(weights.len(), config, budget)?;
                encode_adagrad_state(&state, wrap, budget, span)
            }
            Self::Adagrad => {
                let gradient = tensor_vector(&args[1]);
                let state = decode_adagrad_state(&args[2], budget, span)?;
                let rate = args[3].require_float(span)?;
                let update =
                    state.step_with_budget(weights.as_vector(), &gradient, rate, budget)?;
                let state = encode_adagrad_state(&update.state, wrap, budget, span)?;
                make_tuple([wrap(update.weights), state], budget, span)
            }
            Self::RmsPropInitial => {
                let config = RmsPropConfig {
                    alpha: args[1].require_float(span)?,
                    epsilon: args[2].require_float(span)?,
                };
                let state = RmsPropState::new_with_budget(weights.len(), config, budget)?;
                encode_rmsprop_state(&state, wrap, budget, span)
            }
            Self::RmsProp => {
                let gradient = tensor_vector(&args[1]);
                let state = decode_rmsprop_state(&args[2], budget, span)?;
                let rate = args[3].require_float(span)?;
                let update =
                    state.step_with_budget(weights.as_vector(), &gradient, rate, budget)?;
                let state = encode_rmsprop_state(&update.state, wrap, budget, span)?;
                make_tuple([wrap(update.weights), state], budget, span)
            }
            Self::LionInitial => {
                let config = LionConfig {
                    beta1: args[1].require_float(span)?,
                    beta2: args[2].require_float(span)?,
                };
                let state = LionState::new_with_budget(weights.len(), config, budget)?;
                encode_lion_state(&state, wrap, budget, span)
            }
            Self::Lion => {
                let gradient = tensor_vector(&args[1]);
                let state = decode_lion_state(&args[2], budget, span)?;
                let rate = args[3].require_float(span)?;
                let update =
                    state.step_with_budget(weights.as_vector(), &gradient, rate, budget)?;
                let state = encode_lion_state(&update.state, wrap, budget, span)?;
                make_tuple([wrap(update.weights), state], budget, span)
            }
            Self::Schedule(_) => unreachable!("handled scalar schedule evaluation"),
        }
    }
}

fn require_float(kind: &SourceType, span: Span) -> Result<(), Diagnostic> {
    crate::resolver::require_type(kind, ValueType::Float, span)
}

fn update_type(weights: &SourceType, state: SourceType) -> Result<SourceType, Diagnostic> {
    Ok(SourceType::tuple(vec![weights.clone(), state]).expect("bounded optimizer update type"))
}

fn tensor_vector(value: &Value) -> NumericVector {
    value
        .as_tensor()
        .expect("typed optimizer tensor")
        .as_vector()
        .clone()
}

fn checked_source_step(value: &Value, span: Span, optimizer: &str) -> Result<u64, Diagnostic> {
    let step = value.require_integer(span)?;
    if !(0..i64::MAX).contains(&step) {
        return Err(Diagnostic::new(
            DiagnosticKind::NumericDomain,
            span,
            format!("{optimizer} step must be nonnegative and leave room for the next step"),
        ));
    }
    Ok(step as u64)
}

fn tuple_elements(value: &Value) -> &[Value] {
    value
        .as_tuple()
        .expect("typed optimizer checkpoint")
        .elements()
}

fn adam_state_type(tensor: &SourceType) -> SourceType {
    let float = ValueType::Float;
    SourceType::tuple(vec![
        tensor.clone(),
        tensor.clone(),
        ValueType::Integer.into(),
        float.into(),
        float.into(),
        float.into(),
    ])
    .expect("bounded Adam state type")
}

fn momentum_state_type(tensor: &SourceType) -> SourceType {
    SourceType::tuple(vec![
        tensor.clone(),
        ValueType::Float.into(),
        ValueType::Float.into(),
        ValueType::Boolean.into(),
    ])
    .expect("bounded momentum state type")
}

fn adagrad_state_type(tensor: &SourceType) -> SourceType {
    SourceType::tuple(vec![
        tensor.clone(),
        ValueType::Integer.into(),
        ValueType::Float.into(),
    ])
    .expect("bounded Adagrad state type")
}

fn rmsprop_state_type(tensor: &SourceType) -> SourceType {
    SourceType::tuple(vec![
        tensor.clone(),
        ValueType::Integer.into(),
        ValueType::Float.into(),
        ValueType::Float.into(),
    ])
    .expect("bounded RMSProp state type")
}

fn lion_state_type(tensor: &SourceType) -> SourceType {
    SourceType::tuple(vec![
        tensor.clone(),
        ValueType::Integer.into(),
        ValueType::Float.into(),
        ValueType::Float.into(),
    ])
    .expect("bounded Lion state type")
}

fn decode_adam_state(
    value: &Value,
    budget: &mut Budget,
    span: Span,
) -> Result<AdamState, Diagnostic> {
    let state = tuple_elements(value);
    AdamState::restore_with_budget(
        AdamConfig {
            beta1: state[3].require_float(span)?,
            beta2: state[4].require_float(span)?,
            epsilon: state[5].require_float(span)?,
        },
        checked_source_step(&state[2], span, "Adam")?,
        tensor_vector(&state[0]),
        tensor_vector(&state[1]),
        budget,
    )
}

fn decode_adamax_state(
    value: &Value,
    budget: &mut Budget,
    span: Span,
) -> Result<AdamaxState, Diagnostic> {
    let state = tuple_elements(value);
    AdamaxState::restore_with_budget(
        AdamConfig {
            beta1: state[3].require_float(span)?,
            beta2: state[4].require_float(span)?,
            epsilon: state[5].require_float(span)?,
        },
        checked_source_step(&state[2], span, "Adamax")?,
        tensor_vector(&state[0]),
        tensor_vector(&state[1]),
        budget,
    )
}
fn decode_momentum_state(
    value: &Value,
    budget: &mut Budget,
    span: Span,
) -> Result<MomentumState, Diagnostic> {
    let state = tuple_elements(value);
    MomentumState::restore_with_budget(
        MomentumConfig {
            momentum: state[1].require_float(span)?,
            dampening: state[2].require_float(span)?,
            nesterov: state[3].require_boolean(span)?,
        },
        tensor_vector(&state[0]),
        budget,
    )
}

fn decode_adagrad_state(
    value: &Value,
    budget: &mut Budget,
    span: Span,
) -> Result<AdagradState, Diagnostic> {
    let state = tuple_elements(value);
    AdagradState::restore_with_budget(
        AdagradConfig {
            epsilon: state[2].require_float(span)?,
        },
        checked_source_step(&state[1], span, "Adagrad")?,
        tensor_vector(&state[0]),
        budget,
    )
}

fn decode_rmsprop_state(
    value: &Value,
    budget: &mut Budget,
    span: Span,
) -> Result<RmsPropState, Diagnostic> {
    let state = tuple_elements(value);
    RmsPropState::restore_with_budget(
        RmsPropConfig {
            alpha: state[2].require_float(span)?,
            epsilon: state[3].require_float(span)?,
        },
        checked_source_step(&state[1], span, "RMSProp")?,
        tensor_vector(&state[0]),
        budget,
    )
}

fn decode_lion_state(
    value: &Value,
    budget: &mut Budget,
    span: Span,
) -> Result<LionState, Diagnostic> {
    let state = tuple_elements(value);
    LionState::restore_with_budget(
        LionConfig {
            beta1: state[2].require_float(span)?,
            beta2: state[3].require_float(span)?,
        },
        checked_source_step(&state[1], span, "Lion")?,
        tensor_vector(&state[0]),
        budget,
    )
}

fn encode_adam_state(
    state: &AdamState,
    wrap: impl Fn(NumericVector) -> Value,
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    let config = state.config();
    make_tuple(
        [
            wrap(state.first_moment().clone()),
            wrap(state.second_moment().clone()),
            source_step(state.step_count()),
            source_float(config.beta1, span)?,
            source_float(config.beta2, span)?,
            source_float(config.epsilon, span)?,
        ],
        budget,
        span,
    )
}

fn encode_adamax_state(
    state: &AdamaxState,
    wrap: impl Fn(NumericVector) -> Value,
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    let config = state.config();
    make_tuple(
        [
            wrap(state.momentum().clone()),
            wrap(state.infinity_norm().clone()),
            source_step(state.step_count()),
            source_float(config.beta1, span)?,
            source_float(config.beta2, span)?,
            source_float(config.epsilon, span)?,
        ],
        budget,
        span,
    )
}
fn encode_momentum_state(
    state: &MomentumState,
    wrap: impl Fn(NumericVector) -> Value,
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    let config = state.config();
    make_tuple(
        [
            wrap(state.velocity().clone()),
            source_float(config.momentum, span)?,
            source_float(config.dampening, span)?,
            Value::Boolean(config.nesterov),
        ],
        budget,
        span,
    )
}

fn encode_adagrad_state(
    state: &AdagradState,
    wrap: impl Fn(NumericVector) -> Value,
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    let config = state.config();
    make_tuple(
        [
            wrap(state.sum_squares().clone()),
            source_step(state.step_count()),
            source_float(config.epsilon, span)?,
        ],
        budget,
        span,
    )
}

fn encode_rmsprop_state(
    state: &RmsPropState,
    wrap: impl Fn(NumericVector) -> Value,
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    let config = state.config();
    make_tuple(
        [
            wrap(state.square_average().clone()),
            source_step(state.step_count()),
            source_float(config.alpha, span)?,
            source_float(config.epsilon, span)?,
        ],
        budget,
        span,
    )
}

fn encode_lion_state(
    state: &LionState,
    wrap: impl Fn(NumericVector) -> Value,
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    let config = state.config();
    make_tuple(
        [
            wrap(state.momentum().clone()),
            source_step(state.step_count()),
            source_float(config.beta1, span)?,
            source_float(config.beta2, span)?,
        ],
        budget,
        span,
    )
}

fn source_float(value: f64, span: Span) -> Result<Value, Diagnostic> {
    Ok(Value::Float(finite_number(value, span)?))
}

fn source_step(step: u64) -> Value {
    Value::Integer(i64::try_from(step).expect("source optimizer step was bounded"))
}

// Schedules are scalar training operations; host implementation already
// validates parameters and prepays actual work. The explicit step argument
// also makes training from a saved optimizer checkpoint deterministic.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SourceSchedule {
    Constant,
    LinearWarmup,
    Exponential,
    InverseTime,
    StepDecay,
    Cosine,
    Polynomial,
    CosineRestarts,
    WarmupCosine,
}

impl SourceSchedule {
    fn named(name: &str) -> Option<Self> {
        Some(match name {
            "lr_constant" => Self::Constant,
            "lr_linear_warmup" => Self::LinearWarmup,
            "lr_exponential" => Self::Exponential,
            "lr_inverse_time" => Self::InverseTime,
            "lr_step_decay" => Self::StepDecay,
            "lr_cosine" => Self::Cosine,
            "lr_polynomial" => Self::Polynomial,
            "lr_cosine_restarts" => Self::CosineRestarts,
            "lr_warmup_cosine" => Self::WarmupCosine,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Constant => "lr_constant",
            Self::LinearWarmup => "lr_linear_warmup",
            Self::Exponential => "lr_exponential",
            Self::InverseTime => "lr_inverse_time",
            Self::StepDecay => "lr_step_decay",
            Self::Cosine => "lr_cosine",
            Self::Polynomial => "lr_polynomial",
            Self::CosineRestarts => "lr_cosine_restarts",
            Self::WarmupCosine => "lr_warmup_cosine",
        }
    }

    fn types(self) -> &'static [ValueType] {
        use ValueType::{Float as F, Integer as I};
        match self {
            Self::Constant => &[F, I],
            Self::Exponential | Self::InverseTime => &[F, F, I],
            Self::LinearWarmup | Self::StepDecay | Self::Cosine => &[F, F, I, I],
            Self::Polynomial => &[F, F, I, F, I],
            Self::CosineRestarts => &[F, F, I, I, I],
            Self::WarmupCosine => &[F, F, F, I, I, I],
        }
    }

    fn evaluate(
        self,
        args: &[Value],
        budget: &mut Budget,
        span: Span,
    ) -> Result<Value, Diagnostic> {
        use super::optimizer::schedule::LearningRateSchedule as Schedule;
        let float = |i: usize| args[i].require_float(span);
        let integer = |i: usize| {
            u64::try_from(args[i].require_integer(span)?).map_err(|_| {
                Diagnostic::new(
                    DiagnosticKind::NumericDomain,
                    span,
                    "learning-rate schedule integers must be nonnegative",
                )
            })
        };
        let step = integer(args.len() - 1)?;
        let schedule = match self {
            Self::Constant => Schedule::Constant { rate: float(0)? },
            Self::LinearWarmup => Schedule::LinearWarmup {
                start: float(0)?,
                end: float(1)?,
                steps: integer(2)?,
            },
            Self::Exponential => Schedule::Exponential {
                initial: float(0)?,
                gamma: float(1)?,
            },
            Self::InverseTime => Schedule::InverseTime {
                initial: float(0)?,
                decay: float(1)?,
            },
            Self::StepDecay => Schedule::StepDecay {
                initial: float(0)?,
                gamma: float(1)?,
                interval: integer(2)?,
            },
            Self::Cosine => Schedule::Cosine {
                initial: float(0)?,
                minimum: float(1)?,
                steps: integer(2)?,
            },
            Self::Polynomial => Schedule::Polynomial {
                initial: float(0)?,
                end: float(1)?,
                steps: integer(2)?,
                power: float(3)?,
            },
            Self::CosineRestarts => Schedule::CosineRestarts {
                initial: float(0)?,
                minimum: float(1)?,
                first_period: integer(2)?,
                multiplier: u32::try_from(integer(3)?).map_err(|_| {
                    Diagnostic::new(
                        DiagnosticKind::NumericDomain,
                        span,
                        "cosine restart multiplier exceeds unsigned 32-bit range",
                    )
                })?,
            },
            Self::WarmupCosine => Schedule::WarmupCosine {
                start: float(0)?,
                peak: float(1)?,
                minimum: float(2)?,
                warmup_steps: integer(3)?,
                total_steps: integer(4)?,
            },
        };
        source_float(schedule.at_with_budget(step, budget)?, span)
    }
}
