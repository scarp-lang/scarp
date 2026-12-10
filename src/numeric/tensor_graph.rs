//! Bounded source tensor reverse mode over the existing forward and VJP kernels.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    source_tensor::{self, TensorCall},
    tensor::{self, TensorBinary, TensorLoss, TensorMathUnary, TensorUnary},
};
use crate::{
    ast::{CallArgument, Expression, ExpressionKind},
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    evaluator::{checked_tuple, make_tuple, reserve_tuple_for_nodes},
    limits::Budget,
    resolver::ResolvedCall,
    types::SourceType,
    value::{FiniteFloat, NumericTensor, Value, ValueType},
};

use super::tensor::{embedding::EmbeddingBagMode, pairwise::PairwiseMetric};

use super::tensor::segment::SegmentReduction;

const MAX_GRAPH_NODES: usize = 1024;

#[derive(Clone, Copy)]
pub(crate) enum GradientCall {
    ValueGrad,
    Vjp,
}

impl GradientCall {
    pub(crate) fn named(name: &str) -> Option<Self> {
        match name {
            "tensor_value_grad" => Some(Self::ValueGrad),
            "tensor_vjp" => Some(Self::Vjp),
            _ => None,
        }
    }
}

#[derive(Default)]
pub(crate) struct TapeWorkspace {
    values: Vec<Option<NumericTensor>>,
    gradients: Vec<Option<NumericTensor>>,
}

impl TapeWorkspace {
    pub(crate) fn clear(&mut self) {
        self.values.clear();
        self.gradients.clear();
    }

    pub(crate) fn retire_for_reuse(&mut self, slots: usize) {
        self.clear();
        let limit = slots.min(128);
        if self.values.capacity().max(self.gradients.capacity()) > limit {
            *self = Self::default();
        }
    }
}

#[derive(Debug)]
pub(crate) struct TensorGraph {
    nodes: Box<[Node]>,
    output: usize,
    seed_expression: Option<usize>,
    parameter_count: usize,
    parameter_tuple: bool,
}

#[derive(Debug)]
struct Node {
    op: Operation,
    kind: SourceType,
    span: Span,
    active: bool,
}

#[derive(Debug, Clone, Copy)]
enum Operation {
    Input(usize),
    Alias(usize),
    Binary(TensorBinary, usize, usize),
    Matmul(usize, usize),
    Pairwise(PairwiseMetric, usize, usize),
    EmbeddingLookup(usize, usize),
    EmbeddingBag(usize, usize, usize, EmbeddingBagMode),
    Attention([usize; 3], BooleanConfig),
    Classification(usize, ClassifierConfig),
    MaskedSoftmax(usize, usize),
    Unary(TensorUnary, usize),
    MathUnary(TensorMathUnary, usize),
    Loss(TensorLoss, usize, usize),
    Reshape(usize),
    Broadcast(usize),
    Transpose(usize),
    Concatenate(usize, usize, usize),
    StackPair(usize, usize, usize),
    Segment(SegmentReduction, usize, usize, usize),
    SumAxis(usize, usize),
    MeanAxis(usize, usize),
    VarianceAxis(usize, usize),
    RmsAxis(usize, usize),
    LogSumExpAxis(usize, usize),
    SoftmaxAxis(usize, usize),
    LogSoftmaxAxis(usize, usize),
    NormalizeAxis(usize, usize),
    ReverseAxis(usize, usize),
    SliceAxis(usize, usize, usize, usize),
    PermuteAxes(usize, [usize; crate::value::MAX_TENSOR_RANK], usize),
    CumulativeSumAxis(usize, usize),
    RepeatAxis(usize, usize, usize),
    RollAxis(usize, usize, i64),
    Conv1d(usize, usize, [usize; 4]),
    ConvTranspose1d(usize, usize, [usize; 5]),
    Resize(usize, ResizeGeometry, BooleanConfig),
    Conv2d(usize, usize, [usize; 8]),
    AveragePool1d(usize, [usize; 4]),
    MaxPool1d(usize, [usize; 2]),
    AveragePool2d(usize, [usize; 8]),
    MaxPool2d(usize, [usize; 4]),
}

#[derive(Debug, Clone, Copy)]
enum BooleanConfig {
    Literal(bool),
    Binding(usize),
}

impl BooleanConfig {
    fn compile(
        syntax: &Expression,
        index: usize,
        slots: &[Option<usize>],
        description: &str,
    ) -> Result<Self, Diagnostic> {
        let index = ungrouped(syntax, index);
        let node = &syntax.nodes()[index];
        match node.kind {
            ExpressionKind::Boolean(value) => Ok(Self::Literal(value)),
            ExpressionKind::Name(_) => slots[index].map(Self::Binding).ok_or_else(|| {
                error(node.span, &format!("{description} requires a named Boolean binding"))
            }),
            _ => Err(error(node.span, &format!("{description} in a tensor gradient must be a Boolean literal or named Boolean binding"))),
        }
    }

    fn read(self, environment: &[Value]) -> bool {
        match self {
            Self::Literal(value) => value,
            Self::Binding(slot) => environment[slot]
                .as_boolean()
                .expect("typed tensor Boolean configuration"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ClassifierConfig {
    labels: usize,
    smoothing: Smoothing,
}

#[derive(Debug, Clone, Copy)]
enum Smoothing {
    Literal(f64),
    Binding(usize),
}

impl ClassifierConfig {
    fn compile(
        syntax: &Expression,
        labels: usize,
        smoothing: usize,
        slots: &[Option<usize>],
    ) -> Result<Self, Diagnostic> {
        let labels = ungrouped(syntax, labels);
        let label_node = &syntax.nodes()[labels];
        let label_slot = slots[labels]
            .filter(|_| matches!(label_node.kind, ExpressionKind::Name(_)))
            .ok_or_else(|| {
                error(
                    label_node.span,
                    "classification labels in a tensor gradient must be a named integer vector",
                )
            })?;
        let smoothing = ungrouped(syntax, smoothing);
        let node = &syntax.nodes()[smoothing];
        let invalid = || {
            error(node.span, "label smoothing in a tensor gradient must be a float literal or named float binding")
        };
        let smoothing = match node.kind {
            ExpressionKind::Float(value) => Smoothing::Literal(value.get()),
            ExpressionKind::Name(_) => slots[smoothing]
                .map(Smoothing::Binding)
                .ok_or_else(invalid)?,
            ExpressionKind::Negate { operand, .. } => {
                let operand = ungrouped(syntax, operand);
                let ExpressionKind::Float(value) = syntax.nodes()[operand].kind else {
                    return Err(invalid());
                };
                Smoothing::Literal(-value.get())
            }
            _ => return Err(invalid()),
        };
        Ok(Self {
            labels: label_slot,
            smoothing,
        })
    }

    fn read(self, environment: &[Value]) -> (tensor::classification::Labels<'_>, f64) {
        let labels = environment[self.labels]
            .as_integers()
            .expect("typed classification labels");
        let smoothing = match self.smoothing {
            Smoothing::Literal(value) => value,
            Smoothing::Binding(slot) => {
                environment[slot].as_float().expect("typed label smoothing")
            }
        };
        (
            tensor::classification::Labels::Source(labels.as_slice()),
            smoothing,
        )
    }
}

#[derive(Debug, Clone, Copy)]
enum ResizeGeometry {
    Linear(usize),
    Bilinear(usize, usize),
}

impl Operation {
    fn map(self, mut index: impl FnMut(usize) -> usize) -> Self {
        match self {
            Self::Input(_) => self,
            Self::Alias(a) => Self::Alias(index(a)),
            Self::Binary(op, a, b) => Self::Binary(op, index(a), index(b)),
            Self::Matmul(a, b) => Self::Matmul(index(a), index(b)),
            Self::Pairwise(metric, a, b) => Self::Pairwise(metric, index(a), index(b)),
            Self::EmbeddingLookup(table, indices) => Self::EmbeddingLookup(index(table), indices),
            Self::EmbeddingBag(table, indices, offsets, mode) => {
                Self::EmbeddingBag(index(table), indices, offsets, mode)
            }
            Self::Attention(operands, mask) => Self::Attention(operands.map(index), mask),
            Self::Classification(a, config) => Self::Classification(index(a), config),
            Self::MaskedSoftmax(a, mask) => Self::MaskedSoftmax(index(a), mask),
            Self::Unary(op, a) => Self::Unary(op, index(a)),
            Self::MathUnary(op, a) => Self::MathUnary(op, index(a)),
            Self::Loss(op, a, b) => Self::Loss(op, index(a), index(b)),
            Self::Reshape(a) => Self::Reshape(index(a)),
            Self::Broadcast(a) => Self::Broadcast(index(a)),
            Self::Transpose(a) => Self::Transpose(index(a)),
            Self::Concatenate(a, b, axis) => Self::Concatenate(index(a), index(b), axis),
            Self::Segment(kind, a, ids, amount) => Self::Segment(kind, index(a), ids, amount),
            Self::StackPair(a, b, axis) => Self::StackPair(index(a), index(b), axis),
            Self::SumAxis(a, axis) => Self::SumAxis(index(a), axis),
            Self::MeanAxis(a, axis) => Self::MeanAxis(index(a), axis),
            Self::VarianceAxis(a, axis) => Self::VarianceAxis(index(a), axis),
            Self::RmsAxis(a, axis) => Self::RmsAxis(index(a), axis),
            Self::LogSumExpAxis(a, axis) => Self::LogSumExpAxis(index(a), axis),
            Self::SoftmaxAxis(a, axis) => Self::SoftmaxAxis(index(a), axis),
            Self::LogSoftmaxAxis(a, axis) => Self::LogSoftmaxAxis(index(a), axis),
            Self::NormalizeAxis(a, axis) => Self::NormalizeAxis(index(a), axis),
            Self::ReverseAxis(a, axis) => Self::ReverseAxis(index(a), axis),
            Self::SliceAxis(a, axis, start, end) => Self::SliceAxis(index(a), axis, start, end),
            Self::PermuteAxes(a, axes, rank) => Self::PermuteAxes(index(a), axes, rank),
            Self::CumulativeSumAxis(a, axis) => Self::CumulativeSumAxis(index(a), axis),
            Self::RepeatAxis(a, axis, repeats) => Self::RepeatAxis(index(a), axis, repeats),
            Self::RollAxis(a, axis, shift) => Self::RollAxis(index(a), axis, shift),
            Self::Conv1d(a, b, geometry) => Self::Conv1d(index(a), index(b), geometry),
            Self::Resize(a, geometry, align) => Self::Resize(index(a), geometry, align),
            Self::ConvTranspose1d(a, b, geometry) => {
                Self::ConvTranspose1d(index(a), index(b), geometry)
            }
            Self::Conv2d(a, b, geometry) => Self::Conv2d(index(a), index(b), geometry),
            Self::AveragePool1d(a, geometry) => Self::AveragePool1d(index(a), geometry),
            Self::MaxPool1d(a, geometry) => Self::MaxPool1d(index(a), geometry),
            Self::AveragePool2d(a, geometry) => Self::AveragePool2d(index(a), geometry),
            Self::MaxPool2d(a, geometry) => Self::MaxPool2d(index(a), geometry),
        }
    }
}

impl TensorGraph {
    pub(crate) fn compile(
        call: GradientCall,
        syntax: &Expression,
        arguments: &[CallArgument],
        types: &[SourceType],
        slots: &[Option<usize>],
        calls: &[Option<ResolvedCall>],
        span: Span,
    ) -> Result<(Self, SourceType), Diagnostic> {
        let (arity, usage) = match call {
            GradientCall::ValueGrad => (2, "tensor_value_grad(parameters, tensor_sum(expression))"),
            GradientCall::Vjp => (3, "tensor_vjp(parameters, expression, upstream)"),
        };
        if arguments.len() != arity || arguments.iter().any(|arg| arg.label.is_some()) {
            return Err(Diagnostic::new(
                DiagnosticKind::CallArguments,
                span,
                format!("use {usage} with positional arguments"),
            ));
        }

        let selector = ungrouped(syntax, arguments[0].expression);
        let (parameters, parameter_tuple) = match &syntax.nodes()[selector].kind {
            ExpressionKind::Tuple { elements } => (elements.as_slice(), true),
            _ => (std::slice::from_ref(&selector), false),
        };
        let parameter_count = parameters.len();
        // Selected inputs occupy the first tape slots in the requested order.
        // Keep a slot even for a parameter disconnected from the output.
        let mut nodes: Vec<Node> = Vec::with_capacity(parameter_count);
        let mut bindings = BTreeMap::<usize, usize>::new();
        for &parameter in parameters {
            let parameter = ungrouped(syntax, parameter);
            let kind = &types[parameter];
            let parameter_span = syntax.nodes()[parameter].span;
            let slot = slots[parameter]
                .filter(|_| kind.as_tensor().is_some())
                .ok_or_else(|| {
                    error(
                        parameter_span,
                        "select a named tensor binding or a tuple of named tensor bindings",
                    )
                })?;
            if let Some(&previous) = bindings.get(&slot) {
                return Err(error(parameter_span, "tensor parameter is selected twice")
                    .with_related(nodes[previous].span, "first selection is here"));
            }
            bindings.insert(slot, nodes.len());
            nodes.push(Node {
                op: Operation::Input(slot),
                span: parameter_span,
                kind: kind.clone(),
                active: true,
            });
        }

        let output = arguments[1].expression;
        let (root, seed_expression, primal_type) = match call {
            GradientCall::ValueGrad => (
                sum_operand(syntax, calls, output)?,
                None,
                ValueType::Float.into(),
            ),
            GradientCall::Vjp => {
                let seed = arguments[2].expression;
                let kind = &types[output];
                if kind.as_tensor().is_none() {
                    return Err(error(
                        syntax.nodes()[output].span,
                        "tensor_vjp requires a tensor expression",
                    ));
                }
                if &types[seed] != kind {
                    let diagnostic = if types[seed].as_tensor().is_some() {
                        DiagnosticKind::TensorShape
                    } else {
                        DiagnosticKind::TypeMismatch
                    };
                    return Err(Diagnostic::new(
                        diagnostic,
                        syntax.nodes()[seed].span,
                        format!("upstream must have type {kind}, found {}", types[seed]),
                    )
                    .with_related(syntax.nodes()[output].span, "tensor output is here"));
                }
                (output, Some(seed), kind.clone())
            }
        };

        let mut pending = vec![root];
        let mut checked = BTreeSet::new();
        let mut operations = BTreeMap::new();
        while let Some(index) = pending.pop() {
            if !checked.insert(index) {
                continue;
            }
            let node = &syntax.nodes()[index];
            if checked.len() + parameter_count > MAX_GRAPH_NODES {
                return Err(error(
                    node.span,
                    "tensor gradient graph exceeds 1024 expression nodes and parameters combined",
                ));
            }
            let op = match &node.kind {
                ExpressionKind::Name(_) => {
                    Operation::Input(slots[index].expect("resolved tensor binding"))
                }
                ExpressionKind::Group { expression } => Operation::Alias(*expression),
                ExpressionKind::Negate { operand, .. } => {
                    Operation::Unary(TensorUnary::Negate, *operand)
                }
                ExpressionKind::Binary { left, right, .. } => {
                    let Some(ResolvedCall::Tensor(TensorCall::Binary(operation))) = calls[index]
                    else {
                        return Err(unsupported(node.span));
                    };
                    Operation::Binary(operation, *left, *right)
                }
                ExpressionKind::UserCall { arguments, .. } => {
                    let Some(ResolvedCall::Tensor(operation)) = calls[index] else {
                        return Err(unsupported(node.span));
                    };
                    let first = arguments[0].expression;
                    match operation {
                        TensorCall::Matmul => Operation::Matmul(first, arguments[1].expression),
                        TensorCall::EmbeddingLookup => Operation::EmbeddingLookup(
                            first,
                            embedding_index_slot(syntax, arguments[1].expression, slots)?,
                        ),
                        TensorCall::EmbeddingBag(mode) => Operation::EmbeddingBag(
                            first,
                            embedding_index_slot(syntax, arguments[1].expression, slots)?,
                            embedding_index_slot(syntax, arguments[2].expression, slots)?,
                            mode,
                        ),
                        TensorCall::Pairwise(metric) => {
                            Operation::Pairwise(metric, first, arguments[1].expression)
                        }
                        TensorCall::MaskedSoftmax => {
                            let at = ungrouped(syntax, arguments[1].expression);
                            let node = &syntax.nodes()[at];
                            let mask=slots[at].filter(|_|matches!(node.kind,ExpressionKind::Name(_)))
                                .ok_or_else(||error(node.span,"softmax mask in a tensor gradient must be a named Boolean array"))?;
                            Operation::MaskedSoftmax(first, mask)
                        }
                        TensorCall::SoftmaxCrossEntropy => Operation::Classification(
                            first,
                            ClassifierConfig::compile(
                                syntax,
                                arguments[1].expression,
                                arguments[2].expression,
                                slots,
                            )?,
                        ),
                        TensorCall::Attention => Operation::Attention(
                            [first, arguments[1].expression, arguments[2].expression],
                            BooleanConfig::compile(
                                syntax,
                                arguments[3].expression,
                                slots,
                                "attention mask",
                            )?,
                        ),
                        TensorCall::Unary(op) => Operation::Unary(op, first),
                        TensorCall::MathUnary(op) => Operation::MathUnary(op, first),
                        TensorCall::Loss(op) => Operation::Loss(op, first, arguments[1].expression),
                        TensorCall::Reshape => Operation::Reshape(first),
                        TensorCall::Broadcast => Operation::Broadcast(first),
                        TensorCall::Transpose => Operation::Transpose(first),
                        TensorCall::Segment(kind) => {
                            let at = ungrouped(syntax, arguments[1].expression);
                            let node = &syntax.nodes()[at];
                            let ids=slots[at].filter(|_|matches!(node.kind,ExpressionKind::Name(_)))
                                .ok_or_else(||error(node.span,"segment ids in a tensor gradient must be a named integer array"))?;
                            Operation::Segment(
                                kind,
                                first,
                                ids,
                                source_tensor::static_axis(syntax, arguments[2].expression)?,
                            )
                        }
                        TensorCall::StackPair => Operation::StackPair(
                            first,
                            arguments[1].expression,
                            source_tensor::static_axis(syntax, arguments[2].expression)?,
                        ),
                        TensorCall::Concatenate => Operation::Concatenate(
                            first,
                            arguments[1].expression,
                            source_tensor::static_axis(syntax, arguments[2].expression)?,
                        ),
                        TensorCall::SumAxis => Operation::SumAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::MeanAxis => Operation::MeanAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::VarianceAxis => Operation::VarianceAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::RmsAxis => Operation::RmsAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::LogSumExpAxis => Operation::LogSumExpAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::SoftmaxAxis => Operation::SoftmaxAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::LogSoftmaxAxis => Operation::LogSoftmaxAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::NormalizeAxis => Operation::NormalizeAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::ReverseAxis => Operation::ReverseAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::SliceAxis => Operation::SliceAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                            source_tensor::static_axis(syntax, arguments[2].expression)?,
                            source_tensor::static_axis(syntax, arguments[3].expression)?,
                        ),
                        TensorCall::PermuteAxes => {
                            let mut axes = [0; crate::value::MAX_TENSOR_RANK];
                            for (slot, argument) in arguments[1..].iter().enumerate() {
                                axes[slot] =
                                    source_tensor::static_axis(syntax, argument.expression)?;
                            }
                            Operation::PermuteAxes(first, axes, arguments.len() - 1)
                        }
                        TensorCall::CumulativeSumAxis => Operation::CumulativeSumAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::RepeatAxis => Operation::RepeatAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                            source_tensor::static_axis(syntax, arguments[2].expression)?,
                        ),
                        TensorCall::RollAxis => Operation::RollAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                            source_tensor::static_integer(syntax, arguments[2].expression)?,
                        ),
                        TensorCall::Conv1d => Operation::Conv1d(
                            first,
                            arguments[1].expression,
                            [
                                source_tensor::static_axis(syntax, arguments[2].expression)?,
                                source_tensor::static_axis(syntax, arguments[3].expression)?,
                                source_tensor::static_axis(syntax, arguments[4].expression)?,
                                source_tensor::static_axis(syntax, arguments[5].expression)?,
                            ],
                        ),
                        TensorCall::ResizeLinear | TensorCall::ResizeBilinear => {
                            let axis = source_tensor::static_axis(syntax, arguments[1].expression)?;
                            let (geometry, flag) =
                                if matches!(operation, TensorCall::ResizeBilinear) {
                                    let width = source_tensor::static_axis(
                                        syntax,
                                        arguments[2].expression,
                                    )?;
                                    (ResizeGeometry::Bilinear(axis, width), 3)
                                } else {
                                    (ResizeGeometry::Linear(axis), 2)
                                };
                            Operation::Resize(
                                first,
                                geometry,
                                BooleanConfig::compile(
                                    syntax,
                                    arguments[flag].expression,
                                    slots,
                                    "resize coordinate flag",
                                )?,
                            )
                        }
                        TensorCall::ConvTranspose1d => {
                            let mut geometry = [0; 5];
                            for (axis, literal) in geometry.iter_mut().zip(&arguments[2..]) {
                                *axis = source_tensor::static_axis(syntax, literal.expression)?;
                            }
                            Operation::ConvTranspose1d(first, arguments[1].expression, geometry)
                        }
                        TensorCall::Conv2d => Operation::Conv2d(
                            first,
                            arguments[1].expression,
                            [
                                source_tensor::static_axis(syntax, arguments[2].expression)?,
                                source_tensor::static_axis(syntax, arguments[3].expression)?,
                                source_tensor::static_axis(syntax, arguments[4].expression)?,
                                source_tensor::static_axis(syntax, arguments[5].expression)?,
                                source_tensor::static_axis(syntax, arguments[6].expression)?,
                                source_tensor::static_axis(syntax, arguments[7].expression)?,
                                source_tensor::static_axis(syntax, arguments[8].expression)?,
                                source_tensor::static_axis(syntax, arguments[9].expression)?,
                            ],
                        ),
                        TensorCall::AveragePool1d => Operation::AveragePool1d(
                            first,
                            [
                                source_tensor::static_axis(syntax, arguments[1].expression)?,
                                source_tensor::static_axis(syntax, arguments[2].expression)?,
                                source_tensor::static_axis(syntax, arguments[3].expression)?,
                                source_tensor::static_axis(syntax, arguments[4].expression)?,
                            ],
                        ),
                        TensorCall::MaxPool1d => Operation::MaxPool1d(
                            first,
                            [
                                source_tensor::static_axis(syntax, arguments[1].expression)?,
                                source_tensor::static_axis(syntax, arguments[2].expression)?,
                            ],
                        ),
                        TensorCall::AveragePool2d => Operation::AveragePool2d(
                            first,
                            [
                                source_tensor::static_axis(syntax, arguments[1].expression)?,
                                source_tensor::static_axis(syntax, arguments[2].expression)?,
                                source_tensor::static_axis(syntax, arguments[3].expression)?,
                                source_tensor::static_axis(syntax, arguments[4].expression)?,
                                source_tensor::static_axis(syntax, arguments[5].expression)?,
                                source_tensor::static_axis(syntax, arguments[6].expression)?,
                                source_tensor::static_axis(syntax, arguments[7].expression)?,
                                source_tensor::static_axis(syntax, arguments[8].expression)?,
                            ],
                        ),
                        TensorCall::MaxPool2d => Operation::MaxPool2d(
                            first,
                            [
                                source_tensor::static_axis(syntax, arguments[1].expression)?,
                                source_tensor::static_axis(syntax, arguments[2].expression)?,
                                source_tensor::static_axis(syntax, arguments[3].expression)?,
                                source_tensor::static_axis(syntax, arguments[4].expression)?,
                            ],
                        ),
                        _ => return Err(unsupported(node.span)),
                    }
                }
                _ => return Err(unsupported(node.span)),
            };
            op.map(|child| {
                pending.push(child);
                child
            });
            operations.insert(index, op);
        }
        // Intern each binding once so repeated edges accumulate in one adjoint.
        let mut indices = BTreeMap::new();
        for (index, op) in operations {
            let id = match op {
                Operation::Alias(operand) => indices[&operand],
                Operation::Input(slot) => *bindings.entry(slot).or_insert_with(|| {
                    let id = nodes.len();
                    nodes.push(Node {
                        op,
                        span: syntax.nodes()[index].span,
                        kind: types[index].clone(),
                        active: false,
                    });
                    id
                }),
                _ => {
                    let mut active = false;
                    let lowered = op.map(|child| {
                        let id = indices[&child];
                        active |= nodes[id].active;
                        id
                    });
                    let id = nodes.len();
                    nodes.push(Node {
                        op: lowered,
                        span: syntax.nodes()[index].span,
                        kind: types[index].clone(),
                        active,
                    });
                    id
                }
            };
            indices.insert(index, id);
        }
        let graph = Self {
            nodes: nodes.into(),
            output: indices[&root],
            seed_expression,
            parameter_count,
            parameter_tuple,
        };
        let pair = SourceType::tuple(vec![primal_type, types[selector].clone()])
            .expect("bounded tensor gradient result type");
        Ok((graph, pair))
    }

    pub(crate) fn seed_expression(&self) -> Option<usize> {
        self.seed_expression
    }

    pub(crate) fn evaluate(
        &self,
        environment: &[Value],
        budget: &mut Budget,
        span: Span,
        workspace: &mut TapeWorkspace,
        seed: Option<&Value>,
    ) -> Result<Value, Diagnostic> {
        debug_assert_eq!(self.seed_expression.is_some(), seed.is_some());
        let result = self.evaluate_tape(environment, budget, span, workspace, seed);
        workspace.clear();
        result
    }

    fn evaluate_tape(
        &self,
        environment: &[Value],
        budget: &mut Budget,
        span: Span,
        workspace: &mut TapeWorkspace,
        seed: Option<&Value>,
    ) -> Result<Value, Diagnostic> {
        let count = self.nodes.len();
        budget.charge(4 * count as u64, span)?;
        let TapeWorkspace { values, gradients } = workspace;
        super::reserve_empty_buffer(values, count, budget, span)?;
        super::reserve_empty_buffer(gradients, count, budget, span)?;
        gradients.resize_with(count, || None);
        for node in self.nodes.iter() {
            let input = |id: usize| values[id].as_ref().expect("earlier graph node");
            let shape = node
                .kind
                .as_tensor()
                .expect("typed graph node")
                .dimensions();
            let value = match node.op {
                Operation::Input(slot) => Ok(environment[slot]
                    .as_tensor()
                    .expect("typed graph input")
                    .clone()),
                Operation::Binary(op, a, b) => {
                    tensor::binary_with_budget(op, input(a), input(b), budget)
                }
                Operation::Matmul(a, b) => tensor::matmul_with_budget(input(a), input(b), budget),
                Operation::EmbeddingLookup(table, indices) =>
                    tensor::embedding::embedding_lookup_with_budget(input(table), embedding_indices(environment, indices), budget),
                Operation::EmbeddingBag(table, indices, offsets, mode) => tensor::embedding::embedding_bag_with_budget(
                    input(table), embedding_indices(environment, indices), embedding_indices(environment, offsets), mode, budget,
                ),
                Operation::Pairwise(metric, a, b) => tensor::pairwise::pairwise_with_budget(metric, input(a), input(b), budget),
                Operation::MaskedSoftmax(a, mask) => {
                    let enabled = environment[mask].as_array().expect("typed Boolean mask").elements();
                    tensor::masked_softmax::masked_softmax_with_budget(
                        input(a),tensor::masked_softmax::Mask::Source(enabled),budget,
                    )
                }
                Operation::Classification(a, config) => {
                    let (labels, smoothing) = config.read(environment);
                    tensor::classification::softmax_cross_entropy_with_budget(input(a), labels, smoothing, budget)
                }
                Operation::Attention([q,k,v], mask) => tensor::attention::scaled_dot_product_attention_with_budget(
                    input(q), input(k), input(v), mask.read(environment), budget,
                ),
                Operation::Unary(op, a) => tensor::unary_with_budget(op, input(a), budget),
                Operation::MathUnary(op, a) => tensor::math_unary_with_budget(op, input(a), budget),
                Operation::Loss(op, a, b) => {
                    tensor::loss_binary_with_budget(op, input(a), input(b), budget)
                }
                Operation::Reshape(a) => Ok(input(a).reshape(shape).expect("checked reshape")),
                Operation::Broadcast(a) => {
                    tensor::broadcast_to_with_budget(input(a), shape, budget)
                }
                Operation::Transpose(a) => {
                    tensor::transpose_with_budget(input(a), budget, node.span)
                }
                Operation::Segment(kind,a,ids,amount) => tensor::segment::segment_reduce_with_budget(
                    kind,input(a),embedding_indices(environment,ids),amount,budget,
                ),
                Operation::StackPair(a,b,axis) =>
                    tensor::stack_pair_with_budget(input(a),input(b),axis,budget),
                Operation::Concatenate(a, b, axis) => {
                    tensor::concatenate_with_budget(input(a), input(b), axis, budget)
                }
                Operation::SumAxis(a, axis) => {
                    tensor::sum_axis_with_budget(input(a), axis, false, budget)
                }
                Operation::MeanAxis(a, axis) => {
                    tensor::mean_axis_with_budget(input(a), axis, false, budget)
                }
                Operation::VarianceAxis(a, axis) => {
                    tensor::variance_axis_with_budget(input(a), axis, false, budget)
                }
                Operation::RmsAxis(a, axis) => {
                    tensor::rms_axis_with_budget(input(a), axis, false, budget)
                }
                Operation::LogSumExpAxis(a, axis) => {
                    tensor::logsumexp_axis_with_budget(input(a), axis, false, budget)
                }
                Operation::SoftmaxAxis(a, axis) => {
                    tensor::softmax_axis_with_budget(input(a), axis, budget)
                }
                Operation::LogSoftmaxAxis(a, axis) => {
                    tensor::log_softmax_axis_with_budget(input(a), axis, budget)
                }
                Operation::NormalizeAxis(a, axis) => {
                    tensor::normalize_axis_with_budget(input(a), axis, budget)
                }
                Operation::ReverseAxis(a, axis) => {
                    tensor::reverse_axis_with_budget(input(a), axis, budget)
                }
                Operation::SliceAxis(a, axis, start, end) => {
                    tensor::slice_axis_with_budget(input(a), axis, start, end, budget)
                }
                Operation::PermuteAxes(a, axes, rank) => {
                    tensor::permute_axes_with_budget(input(a), &axes[..rank], budget)
                }
                Operation::CumulativeSumAxis(a, axis) => {
                    tensor::cumulative_sum_axis_with_budget(input(a), axis, budget)
                }
                Operation::RepeatAxis(a, axis, repeats) => {
                    tensor::repeat_axis_with_budget(input(a), axis, repeats, budget)
                }
                Operation::RollAxis(a, axis, shift) => {
                    tensor::roll_axis_with_budget(input(a), axis, shift, budget)
                }
                Operation::Resize(a, geometry, align) => {
                    let align = align.read(environment);
                    match geometry {
                        ResizeGeometry::Linear(size) => tensor::resample::resize_linear_with_budget(input(a),size,align,budget),
                        ResizeGeometry::Bilinear(height,width) => tensor::resample::resize_bilinear_with_budget(input(a),height,width,align,budget),
                    }
                }
                Operation::ConvTranspose1d(a, b, [size, stride, dilation, left, right]) =>
                    tensor::conv_transpose1d_with_budget(input(a), input(b), size, stride, dilation, left, right, budget),
                Operation::Conv1d(a, b, [stride, dilation, pad_left, pad_right]) => {
                    tensor::conv1d_with_budget(
                        input(a), input(b), stride, dilation, pad_left, pad_right, budget,
                    )
                }
                Operation::Conv2d(
                    a,
                    b,
                    [stride_y, stride_x, dilation_y, dilation_x, pad_top, pad_bottom, pad_left, pad_right],
                ) => tensor::conv2d_with_budget(
                    input(a),
                    input(b),
                    stride_y,
                    stride_x,
                    dilation_y,
                    dilation_x,
                    pad_top,
                    pad_bottom,
                    pad_left,
                    pad_right,
                    budget,
                ),
                Operation::AveragePool1d(a, [window, stride, pad_left, pad_right]) => {
                    tensor::avg_pool1d_with_budget(
                        input(a), window, stride, pad_left, pad_right, budget,
                    )
                }
                Operation::MaxPool1d(a, [window, stride]) => {
                    tensor::max_pool1d_with_budget(input(a), window, stride, budget)
                }
                Operation::AveragePool2d(
                    a,
                    [window_y, window_x, stride_y, stride_x, pad_top, pad_bottom, pad_left, pad_right],
                ) => tensor::avg_pool2d_with_budget(
                    input(a),
                    window_y,
                    window_x,
                    stride_y,
                    stride_x,
                    pad_top,
                    pad_bottom,
                    pad_left,
                    pad_right,
                    budget,
                ),
                Operation::MaxPool2d(a, [window_y, window_x, stride_y, stride_x]) => {
                    tensor::max_pool2d_with_budget(
                        input(a), window_y, window_x, stride_y, stride_x, budget,
                    )
                }
                Operation::Alias(_) => unreachable!("aliases share an existing node"),
            }
            .map_err(|err| at(err, node.span))?;
            values.push(Some(value));
        }
        let output = values[self.output].as_ref().expect("graph output");
        let primal = if seed.is_some() {
            source_tensor::wrap(output.clone())
        } else {
            let loss = tensor::sum_to_shape_with_budget(output, &[], budget)
                .map_err(|err| at(err, span))?;
            Value::Float(loss.cells()[0])
        };
        if self.nodes[self.output].active {
            gradients[self.output] = Some(match seed {
                Some(seed) => seed.as_tensor().expect("typed upstream").clone(),
                None => fill(output, 1.0, budget, span)?,
            });
        }
        for (id, node) in self
            .nodes
            .iter()
            .enumerate()
            .skip(self.parameter_count)
            .rev()
        {
            if let Some(upstream) = gradients[id].take() {
                self.backward(id, &upstream, values, gradients, budget, environment)
                    .map_err(|err| at(err, node.span))?;
            }
            // All consumers are later in the topological order and have run.
            // Release references while retaining earlier primals for their VJPs.
            values[id] = None;
        }
        let mut gradient_at = |id: usize, budget: &mut Budget| -> Result<Value, Diagnostic> {
            let gradient = match gradients[id].take() {
                Some(value) => value,
                None => fill(
                    values[id].as_ref().expect("graph parameter"),
                    0.0,
                    budget,
                    span,
                )?,
            };
            Ok(source_tensor::wrap(gradient))
        };
        let gradient = if self.parameter_tuple {
            let mut members = reserve_tuple_for_nodes(
                self.nodes[..self.parameter_count]
                    .iter()
                    .map(|node| node.kind.node_count()),
                budget,
                span,
            )?;
            for id in 0..self.parameter_count {
                members.push(gradient_at(id, budget)?);
            }
            checked_tuple(members, span)?
        } else {
            gradient_at(0, budget)?
        };
        make_tuple([primal, gradient], budget, span)
    }

    fn backward(
        &self,
        id: usize,
        upstream: &NumericTensor,
        values: &[Option<NumericTensor>],
        gradients: &mut [Option<NumericTensor>],
        budget: &mut Budget,
        environment: &[Value],
    ) -> Result<(), Diagnostic> {
        let input = |id: usize| values[id].as_ref().expect("retained graph operand");
        let add = |gradients: &mut [Option<NumericTensor>],
                   id: usize,
                   contribution,
                   budget: &mut Budget| {
            if self.nodes[id].active {
                gradients[id] = Some(match gradients[id].take() {
                    Some(previous) => tensor::binary_with_budget(
                        TensorBinary::Add,
                        &previous,
                        &contribution,
                        budget,
                    )?,
                    None => contribution,
                });
            }
            Ok::<(), Diagnostic>(())
        };
        let node = &self.nodes[id];
        match node.op {
            Operation::Input(_) => Ok(()),
            Operation::Resize(a, geometry, align) => {
                let align = align.read(environment);
                let original = input(a).shape();
                let grad = match geometry {
                    ResizeGeometry::Linear(size) => {
                        tensor::resample::resize_linear_backward_with_budget(
                            original, size, align, upstream, budget,
                        )
                    }
                    ResizeGeometry::Bilinear(height, width) => {
                        tensor::resample::resize_bilinear_backward_with_budget(
                            original, height, width, align, upstream, budget,
                        )
                    }
                }?;
                add(gradients, a, grad, budget)
            }
            Operation::Segment(kind, a, ids, amount) => {
                let derivative = tensor::segment::segment_reduce_backward_with_budget(
                    kind,
                    input(a),
                    embedding_indices(environment, ids),
                    amount,
                    upstream,
                    budget,
                )?;
                add(gradients, a, derivative, budget)
            }
            Operation::EmbeddingLookup(table, indices) => {
                let derivative = tensor::embedding::embedding_lookup_backward_with_budget(
                    input(table).shape(),
                    embedding_indices(environment, indices),
                    upstream,
                    budget,
                )?;
                add(gradients, table, derivative, budget)
            }
            Operation::EmbeddingBag(table, indices, offsets, mode) => {
                let derivative = tensor::embedding::embedding_bag_backward_with_budget(
                    input(table).shape(),
                    embedding_indices(environment, indices),
                    embedding_indices(environment, offsets),
                    mode,
                    upstream,
                    budget,
                )?;
                add(gradients, table, derivative, budget)
            }
            Operation::MaskedSoftmax(a, _) => {
                let gradient = tensor::masked_softmax::masked_softmax_from_primal(
                    input(id),
                    upstream,
                    budget,
                )?;
                add(gradients, a, gradient, budget)
            }
            Operation::Classification(a, config) => {
                let (labels, smoothing) = config.read(environment);
                let gradient = tensor::classification::softmax_cross_entropy_backward_with_budget(
                    input(a),
                    labels,
                    smoothing,
                    upstream,
                    budget,
                )?;
                add(gradients, a, gradient, budget)
            }
            Operation::Attention(operands @ [q, k, v], mask) => {
                let needed = operands.map(|id| self.nodes[id].active);
                let adjoints = tensor::attention::selected_attention_adjoints_with_budget(
                    input(q),
                    input(k),
                    input(v),
                    mask.read(environment),
                    upstream,
                    needed,
                    budget,
                )?;
                // A tensor binding may occupy more than one role. Keep their
                // addition order when the graph accumulates these adjoints.
                for (id, contribution) in operands.into_iter().zip(adjoints) {
                    if let Some(contribution) = contribution {
                        add(gradients, id, contribution, budget)?;
                    }
                }
                Ok(())
            }
            Operation::Binary(_, a, b)
            | Operation::Matmul(a, b)
            | Operation::Pairwise(_, a, b)
            | Operation::Concatenate(a, b, _)
            | Operation::StackPair(a, b, _)
            | Operation::Conv1d(a, b, _)
            | Operation::ConvTranspose1d(a, b, _)
            | Operation::Conv2d(a, b, _)
            | Operation::Loss(_, a, b) => {
                let (left, right) = match node.op {
                    Operation::Binary(op, _, _) => tensor::binary_backward_with_budget(
                        op,
                        input(a),
                        input(b),
                        upstream,
                        budget,
                    )?,
                    Operation::Pairwise(metric, _, _) => {
                        tensor::pairwise::pairwise_backward_with_budget(
                            metric,
                            input(a),
                            input(b),
                            upstream,
                            budget,
                        )?
                    }
                    Operation::Matmul(_, _) => {
                        tensor::matmul_backward_with_budget(input(a), input(b), upstream, budget)?
                    }
                    Operation::StackPair(_, _, axis) => tensor::stack_pair_backward_with_budget(
                        input(a).shape(),
                        axis,
                        upstream,
                        budget,
                    )?,
                    Operation::Concatenate(_, _, axis) => tensor::concatenate_backward_with_budget(
                        input(a).shape(),
                        input(b).shape(),
                        axis,
                        upstream,
                        budget,
                    )?,
                    Operation::ConvTranspose1d(_, _, [size, stride, dilation, left, right]) => {
                        tensor::conv_transpose1d_backward_with_budget(
                            input(a),
                            input(b),
                            size,
                            stride,
                            dilation,
                            left,
                            right,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::Conv1d(_, _, [stride, dilation, pad_left, pad_right]) => {
                        tensor::conv1d_backward_with_budget(
                            input(a),
                            input(b),
                            stride,
                            dilation,
                            pad_left,
                            pad_right,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::Loss(op, _, _) => tensor::loss_binary_backward_with_budget(
                        op,
                        input(a),
                        input(b),
                        upstream,
                        budget,
                    )?,
                    Operation::Conv2d(
                        _,
                        _,
                        [stride_y, stride_x, dilation_y, dilation_x, pad_top, pad_bottom, pad_left, pad_right],
                    ) => tensor::conv2d_backward_with_budget(
                        input(a),
                        input(b),
                        stride_y,
                        stride_x,
                        dilation_y,
                        dilation_x,
                        pad_top,
                        pad_bottom,
                        pad_left,
                        pad_right,
                        upstream,
                        budget,
                    )?,
                    _ => unreachable!("checked binary operation"),
                };
                add(gradients, a, left, budget)?;
                add(gradients, b, right, budget)
            }
            Operation::Unary(_, a)
            | Operation::MathUnary(_, a)
            | Operation::Reshape(a)
            | Operation::Broadcast(a)
            | Operation::Transpose(a)
            | Operation::SumAxis(a, _)
            | Operation::MeanAxis(a, _)
            | Operation::VarianceAxis(a, _)
            | Operation::RmsAxis(a, _)
            | Operation::LogSumExpAxis(a, _)
            | Operation::SoftmaxAxis(a, _)
            | Operation::LogSoftmaxAxis(a, _)
            | Operation::NormalizeAxis(a, _)
            | Operation::ReverseAxis(a, _)
            | Operation::SliceAxis(a, _, _, _)
            | Operation::PermuteAxes(a, _, _)
            | Operation::CumulativeSumAxis(a, _)
            | Operation::RepeatAxis(a, _, _)
            | Operation::RollAxis(a, _, _)
            | Operation::AveragePool1d(a, _)
            | Operation::MaxPool1d(a, _)
            | Operation::AveragePool2d(a, _)
            | Operation::MaxPool2d(a, _) => {
                let contribution = match node.op {
                    Operation::Unary(op, _) => {
                        tensor::unary_backward_with_budget(op, input(a), upstream, budget)?
                    }
                    Operation::MathUnary(op, _) => {
                        tensor::math_unary_backward_with_budget(op, input(a), upstream, budget)?
                    }
                    Operation::Reshape(_) => upstream
                        .reshape(input(a).shape())
                        .expect("checked reverse reshape"),
                    Operation::Broadcast(_) => {
                        tensor::sum_to_shape_with_budget(upstream, input(a).shape(), budget)?
                    }
                    Operation::Transpose(_) => {
                        tensor::transpose_with_budget(upstream, budget, node.span)?
                    }
                    Operation::SumAxis(_, axis) => tensor::sum_axis_backward_with_budget(
                        input(a).shape(),
                        axis,
                        false,
                        upstream,
                        budget,
                    )?,
                    Operation::MeanAxis(_, axis) => tensor::mean_axis_backward_with_budget(
                        input(a).shape(),
                        axis,
                        false,
                        upstream,
                        budget,
                    )?,
                    Operation::VarianceAxis(_, axis) => tensor::variance_axis_backward_with_budget(
                        input(a),
                        axis,
                        false,
                        upstream,
                        budget,
                    )?,
                    Operation::RmsAxis(_, axis) => tensor::rms_axis_backward_with_budget(
                        input(a),
                        axis,
                        false,
                        upstream,
                        budget,
                    )?,
                    Operation::LogSumExpAxis(_, axis) => {
                        tensor::logsumexp_axis_backward_with_budget(
                            input(a),
                            axis,
                            false,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::SoftmaxAxis(_, axis) => {
                        tensor::softmax_axis_backward_with_budget(input(a), axis, upstream, budget)?
                    }
                    Operation::LogSoftmaxAxis(_, axis) => {
                        tensor::log_softmax_axis_backward_with_budget(
                            input(a),
                            axis,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::NormalizeAxis(_, axis) => {
                        tensor::normalize_axis_backward_with_budget(
                            input(a),
                            axis,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::ReverseAxis(_, axis) => tensor::reverse_axis_backward_with_budget(
                        input(a).shape(),
                        axis,
                        upstream,
                        budget,
                    )?,
                    Operation::SliceAxis(_, axis, start, end) => {
                        tensor::slice_axis_backward_with_budget(
                            input(a).shape(),
                            axis,
                            start,
                            end,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::PermuteAxes(_, axes, rank) => {
                        tensor::permute_axes_backward_with_budget(
                            input(a).shape(),
                            &axes[..rank],
                            upstream,
                            budget,
                        )?
                    }
                    Operation::CumulativeSumAxis(_, axis) => {
                        tensor::cumulative_sum_axis_backward_with_budget(
                            input(a).shape(),
                            axis,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::RepeatAxis(_, axis, repeats) => {
                        tensor::repeat_axis_backward_with_budget(
                            input(a).shape(),
                            axis,
                            repeats,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::RollAxis(_, axis, shift) => tensor::roll_axis_backward_with_budget(
                        input(a).shape(),
                        axis,
                        shift,
                        upstream,
                        budget,
                    )?,
                    Operation::AveragePool1d(_, [window, stride, pad_left, pad_right]) => {
                        tensor::avg_pool1d_backward_with_budget(
                            input(a).shape(),
                            window,
                            stride,
                            pad_left,
                            pad_right,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::MaxPool1d(_, [window, stride]) => {
                        tensor::max_pool1d_backward_with_budget(
                            input(a),
                            window,
                            stride,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::AveragePool2d(
                        _,
                        [window_y, window_x, stride_y, stride_x, pad_top, pad_bottom, pad_left, pad_right],
                    ) => tensor::avg_pool2d_backward_with_budget(
                        input(a).shape(),
                        window_y,
                        window_x,
                        stride_y,
                        stride_x,
                        pad_top,
                        pad_bottom,
                        pad_left,
                        pad_right,
                        upstream,
                        budget,
                    )?,
                    Operation::MaxPool2d(_, [window_y, window_x, stride_y, stride_x]) => {
                        tensor::max_pool2d_backward_with_budget(
                            input(a),
                            window_y,
                            window_x,
                            stride_y,
                            stride_x,
                            upstream,
                            budget,
                        )?
                    }
                    _ => unreachable!("checked unary operation"),
                };
                add(gradients, a, contribution, budget)
            }
            Operation::Alias(_) => unreachable!("aliases share an existing node"),
        }
    }
}

fn fill(
    input: &NumericTensor,
    value: f64,
    budget: &mut Budget,
    span: Span,
) -> Result<NumericTensor, Diagnostic> {
    budget.charge(input.len() as u64, span)?;
    let mut cells = super::buffer(input.len(), budget, span)?;
    cells.resize(
        input.len(),
        FiniteFloat::new(value).expect("finite gradient seed"),
    );
    tensor::finish(cells, input.shape()).map_err(|err| at(err, span))
}

fn embedding_index_slot(
    syntax: &Expression,
    index: usize,
    slots: &[Option<usize>],
) -> Result<usize, Diagnostic> {
    let index = ungrouped(syntax, index);
    let node = &syntax.nodes()[index];
    slots[index]
        .filter(|_| matches!(node.kind, ExpressionKind::Name(_)))
        .ok_or_else(|| {
            error(
                node.span,
                "embedding indices and offsets in a tensor gradient must be named integer arrays",
            )
        })
}

fn embedding_indices(environment: &[Value], slot: usize) -> tensor::embedding::LookupIndices<'_> {
    tensor::embedding::LookupIndices::Source(
        environment[slot]
            .as_array()
            .expect("typed embedding lookup indices")
            .elements(),
    )
}

fn ungrouped(syntax: &Expression, mut index: usize) -> usize {
    while let ExpressionKind::Group { expression } = syntax.nodes()[index].kind {
        index = expression;
    }
    index
}

fn error(span: Span, message: &str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::AutoDiffExpression, span, message)
}

fn sum_operand(
    syntax: &Expression,
    calls: &[Option<ResolvedCall>],
    loss: usize,
) -> Result<usize, Diagnostic> {
    let loss = ungrouped(syntax, loss);
    let node = &syntax.nodes()[loss];
    match (&calls[loss], &node.kind) {
        (
            Some(ResolvedCall::Tensor(TensorCall::Sum)),
            ExpressionKind::UserCall { arguments, .. },
        ) => Ok(arguments[0].expression),
        _ => Err(error(
            node.span,
            "tensor loss must be written as tensor_sum(expression)",
        )),
    }
}

fn unsupported(span: Span) -> Diagnostic {
    error(span, "unsupported tensor gradient operation; use named tensors, arithmetic, matmul, unary activations, reshape, broadcast, transpose, tensor_concat, reductions, normalization, slicing, permutation, reverse, cumulative-sum, convolution or pooling tensor operations")
}

fn at(mut error: Diagnostic, span: Span) -> Diagnostic {
    if error.span == Span::default() {
        error.span = span;
    }
    error
}
