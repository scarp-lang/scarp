//! Bounded source tensor reverse mode over the existing forward and VJP kernels.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    source_tensor::{self, TensorCall},
    tensor::{self, TensorBinary, TensorUnary},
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
    Reshape(usize),
    Broadcast(usize),
    Transpose(usize),
    Concatenate(usize, usize, usize),
    SumAxis(usize, usize),
}

impl Operation {
    fn map(self, mut index: impl FnMut(usize) -> usize) -> Self {
        match self {
            Self::Input(_) => self,
            Self::Alias(a) => Self::Alias(index(a)),
            Self::Binary(op, a, b) => Self::Binary(op, index(a), index(b)),
            Self::Matmul(a, b) => Self::Matmul(index(a), index(b)),
            Self::Unary(op, a) => Self::Unary(op, index(a)),
            Self::Reshape(a) => Self::Reshape(index(a)),
            Self::Broadcast(a) => Self::Broadcast(index(a)),
            Self::Transpose(a) => Self::Transpose(index(a)),
            Self::Concatenate(a, b, axis) => Self::Concatenate(index(a), index(b), axis),
            Self::SumAxis(a, axis) => Self::SumAxis(index(a), axis),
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
                        TensorCall::Unary(op) => Operation::Unary(op, first),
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
                Operation::Unary(op, a) => tensor::unary_with_budget(op, input(a), budget),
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
            | Operation::Concatenate(a, b, _) => {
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
                    _ => unreachable!("checked binary operation"),
                };
                add(gradients, a, left, budget)?;
                add(gradients, b, right, budget)
            }
            Operation::Unary(_, a)
            | Operation::Reshape(a)
            | Operation::Broadcast(a)
            | Operation::Transpose(a)
            | Operation::SumAxis(a, _) => {
                let contribution = match node.op {
                    Operation::Unary(op, _) => {
                        tensor::unary_backward_with_budget(op, input(a), upstream, budget)?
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
    error(span, "unsupported tensor gradient operation; use named tensors, arithmetic, matmul, unary activations, reshape, broadcast, transpose, tensor_concat or tensor_sum_axis")
}

fn at(mut error: Diagnostic, span: Span) -> Diagnostic {
    if error.span == Span::default() {
        error.span = span;
    }
    error
}
