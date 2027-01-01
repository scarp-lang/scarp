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
    take_indices: Box<[Box<[usize]>]>,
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
    Unary(TensorUnary, usize),
    MathUnary(TensorMathUnary, usize),
    Loss(TensorLoss, usize, usize),
    Reshape(usize),
    Broadcast(usize),
    Transpose(usize),
    Concatenate(usize, usize, usize),
    SumAxis(usize, usize),
    Reduction(tensor::reduction_ext::TensorReduction, usize, usize),
    DifferenceAxis(usize, usize),
    MovingMeanAxis(usize, usize, usize),
    TakeAxis(usize, usize, usize),
    Diagonal(usize, i64),
    Trace(usize, i64),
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
    Conv2d(usize, usize, [usize; 8]),
    AveragePool1d(usize, [usize; 4]),
    MaxPool1d(usize, [usize; 2]),
    AveragePool2d(usize, [usize; 8]),
    MaxPool2d(usize, [usize; 4]),
}

impl Operation {
    fn map(self, mut index: impl FnMut(usize) -> usize) -> Self {
        match self {
            Self::Input(_) => self,
            Self::Alias(a) => Self::Alias(index(a)),
            Self::Binary(op, a, b) => Self::Binary(op, index(a), index(b)),
            Self::Matmul(a, b) => Self::Matmul(index(a), index(b)),
            Self::Unary(op, a) => Self::Unary(op, index(a)),
            Self::MathUnary(op, a) => Self::MathUnary(op, index(a)),
            Self::Loss(op, a, b) => Self::Loss(op, index(a), index(b)),
            Self::Reshape(a) => Self::Reshape(index(a)),
            Self::Broadcast(a) => Self::Broadcast(index(a)),
            Self::Transpose(a) => Self::Transpose(index(a)),
            Self::Concatenate(a, b, axis) => Self::Concatenate(index(a), index(b), axis),
            Self::SumAxis(a, axis) => Self::SumAxis(index(a), axis),
            Self::Reduction(op, a, axis) => Self::Reduction(op, index(a), axis),
            Self::DifferenceAxis(a, axis) => Self::DifferenceAxis(index(a), axis),
            Self::MovingMeanAxis(a, axis, window) => Self::MovingMeanAxis(index(a), axis, window),
            Self::TakeAxis(a, axis, list) => Self::TakeAxis(index(a), axis, list),
            Self::Diagonal(a, offset) => Self::Diagonal(index(a), offset),
            Self::Trace(a, offset) => Self::Trace(index(a), offset),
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
        let mut take_indices: Vec<Box<[usize]>> = Vec::new();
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
                        TensorCall::Unary(op) => Operation::Unary(op, first),
                        TensorCall::MathUnary(op) => Operation::MathUnary(op, first),
                        TensorCall::Loss(op) => Operation::Loss(op, first, arguments[1].expression),
                        TensorCall::Reshape => Operation::Reshape(first),
                        TensorCall::Broadcast => Operation::Broadcast(first),
                        TensorCall::Transpose => Operation::Transpose(first),
                        TensorCall::Concatenate => Operation::Concatenate(
                            first,
                            arguments[1].expression,
                            source_tensor::static_axis(syntax, arguments[2].expression)?,
                        ),
                        TensorCall::SumAxis => Operation::SumAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::Reduction(op) => Operation::Reduction(
                            op,
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::DifferenceAxis => Operation::DifferenceAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::MovingMeanAxis => Operation::MovingMeanAxis(
                            first,
                            source_tensor::static_axis(syntax, arguments[1].expression)?,
                            source_tensor::static_axis(syntax, arguments[2].expression)?,
                        ),
                        TensorCall::TakeAxis => {
                            let list = arguments[2..]
                                .iter()
                                .map(|argument| {
                                    source_tensor::static_axis(syntax, argument.expression)
                                })
                                .collect::<Result<Vec<_>, _>>()?;
                            let index = take_indices.len();
                            take_indices.push(list.into_boxed_slice());
                            Operation::TakeAxis(
                                first,
                                source_tensor::static_axis(syntax, arguments[1].expression)?,
                                index,
                            )
                        }
                        TensorCall::Diagonal => Operation::Diagonal(
                            first,
                            source_tensor::static_integer(syntax, arguments[1].expression)?,
                        ),
                        TensorCall::Trace => Operation::Trace(
                            first,
                            source_tensor::static_integer(syntax, arguments[1].expression)?,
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
            take_indices: take_indices.into(),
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
                Operation::Concatenate(a, b, axis) => {
                    tensor::concatenate_with_budget(input(a), input(b), axis, budget)
                }
                Operation::SumAxis(a, axis) => {
                    tensor::sum_axis_with_budget(input(a), axis, false, budget)
                }
                Operation::Reduction(op, a, axis) => tensor::reduction_ext::reduce_axis_with_budget(
                    op, input(a), axis, false, budget,
                ),
                Operation::DifferenceAxis(a, axis) => tensor::differences::difference_axis_with_budget(
                    input(a), axis, budget,
                ),
                Operation::MovingMeanAxis(a, axis, window) => tensor::differences::moving_mean_axis_with_budget(
                    input(a), axis, window, budget,
                ),
                Operation::TakeAxis(a, axis, list) => tensor::layout::take_axis_with_budget(
                    input(a), axis, &self.take_indices[list], budget,
                ),
                Operation::Diagonal(a, offset) => tensor::layout::diagonal_with_budget(input(a), offset, budget),
                Operation::Trace(a, offset) => tensor::layout::trace_with_budget(input(a), offset, budget),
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
                self.backward(node, &upstream, values, gradients, budget)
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
        node: &Node,
        upstream: &NumericTensor,
        values: &[Option<NumericTensor>],
        gradients: &mut [Option<NumericTensor>],
        budget: &mut Budget,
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
        match node.op {
            Operation::Input(_) => Ok(()),
            Operation::Binary(_, a, b)
            | Operation::Matmul(a, b)
            | Operation::Concatenate(a, b, _)
            | Operation::Conv1d(a, b, _)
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
                    Operation::Matmul(_, _) => {
                        tensor::matmul_backward_with_budget(input(a), input(b), upstream, budget)?
                    }
                    Operation::Concatenate(_, _, axis) => tensor::concatenate_backward_with_budget(
                        input(a).shape(),
                        input(b).shape(),
                        axis,
                        upstream,
                        budget,
                    )?,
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
            | Operation::Reduction(_, a, _)
            | Operation::DifferenceAxis(a, _)
            | Operation::MovingMeanAxis(a, _, _)
            | Operation::TakeAxis(a, _, _)
            | Operation::Diagonal(a, _)
            | Operation::Trace(a, _)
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
                    Operation::Reduction(op, _, axis) => {
                        tensor::reduction_ext::reduce_axis_backward_with_budget(
                            op,
                            input(a),
                            axis,
                            false,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::DifferenceAxis(_, axis) => {
                        tensor::differences::difference_axis_backward_with_budget(
                            input(a),
                            axis,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::MovingMeanAxis(_, axis, window) => {
                        tensor::differences::moving_mean_axis_backward_with_budget(
                            input(a),
                            axis,
                            window,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::TakeAxis(_, axis, list) => {
                        tensor::layout::take_axis_backward_with_budget(
                            input(a).shape(),
                            axis,
                            &self.take_indices[list],
                            upstream,
                            budget,
                        )?
                    }
                    Operation::Diagonal(_, offset) => {
                        tensor::layout::diagonal_backward_with_budget(
                            input(a).shape(),
                            offset,
                            upstream,
                            budget,
                        )?
                    }
                    Operation::Trace(_, offset) => tensor::layout::trace_backward_with_budget(
                        input(a).shape(),
                        offset,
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
