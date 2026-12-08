//! Primitive evaluation with checked integers and finite binary64 arithmetic.

use crate::{
    ast::{BinaryOperator, Expression, ExpressionKind, LogicalOperator},
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    input::IoBuiltin,
    limits::Budget,
    numeric::{
        self,
        source_tensor::{self, TensorCall},
        Builtin,
    },
    resolver::{
        self, ArrayIntrinsic, BigIntTupleIntrinsic, ListIntrinsic, MapIntrinsic, ResolvedCall,
        ResolvedExpression,
    },
    types::{SourceType, MAX_LIST_LENGTH, MAX_MAP_ENTRIES},
    value::{
        finite_number, key_compare, key_work, type_mismatch, ArrayValue, ListValue, MapValue,
        RecordValue, TupleValue, Value, ValueType, VariantValue,
    },
};

/// Evaluate a standalone integer expression, preserving the v0.0.1 return type.
/// Use `evaluate_value` when any value result is allowed.
pub fn evaluate(expression: &Expression) -> Result<i64, Diagnostic> {
    evaluate_value(expression)?.require_integer(expression.nodes()[expression.root()].span)
}

/// Evaluate a standalone expression without a variable environment. This legacy
/// helper has an unbounded work allowance; capped program/native APIs are
/// preferable for controlled execution of numerical workloads.
pub fn evaluate_value(expression: &Expression) -> Result<Value, Diagnostic> {
    Workspace::default().evaluate(
        &resolver::resolve_standalone(expression)?,
        &[],
        &mut Budget::new(u64::MAX),
    )
}

const LITERAL_CACHE_SLOTS: usize = 32;
const MAX_CACHED_LITERAL_BYTES: usize = 256;

/// Keep a bounded number of small literal payloads for one execution. The
/// identity key is borrowed from the resolved program, so an evicted or
/// out-of-scope source allocation cannot be mistaken for another string.
#[derive(Default)]
pub(crate) struct LiteralCache<'a> {
    entries: [Option<(&'a str, std::sync::Arc<str>)>; LITERAL_CACHE_SLOTS],
}

impl<'a> LiteralCache<'a> {
    fn index(text: &str) -> usize {
        // Heap addresses are aligned, while the length helps distribute
        // short neighboring literals. Collisions only affect reuse.
        ((text.as_ptr() as usize >> 4) ^ text.len()) & (LITERAL_CACHE_SLOTS - 1)
    }

    fn intern(&mut self, text: &'a str) -> std::sync::Arc<str> {
        if text.len() > MAX_CACHED_LITERAL_BYTES {
            return std::sync::Arc::from(text);
        }
        let entry = &mut self.entries[Self::index(text)];
        if let Some((source, value)) = entry {
            if std::ptr::eq(*source, text) {
                return value.clone();
            }
        }
        let value: std::sync::Arc<str> = std::sync::Arc::from(text);
        *entry = Some((text, value.clone()));
        value
    }
}

/// Scratch storage belongs to one execution, never to the immutable program.
#[derive(Default)]
pub(crate) struct Workspace {
    values: Vec<Value>,
    tasks: Vec<Task>,
    map_order: Vec<usize>,
    tensor_tape: Option<Box<numeric::tensor_graph::TapeWorkspace>>,
}

enum Task {
    BitNot(Span),
    Vector(usize, bool, Span),
    Numeric(NumericTask, Span),
    TensorVjp(usize, Span),
    Tuple(usize, Span),
    Array(usize, Span),
    List(usize, Span),
    Map(usize, Span),
    Record(usize, Span),
    Variant(usize, bool, Span),
    Field(usize, Span),
    Index(usize, Span),
    Builtin(Builtin, usize, Span),
    BigIntTuple(BigIntTupleIntrinsic, usize, Span),
    ArrayIntrinsic(ArrayIntrinsic, usize, Span),
    ListIntrinsic(ListIntrinsic, usize, Span),
    MapIntrinsic(MapIntrinsic, usize, Span),
    UserCall(usize, usize, Span),
    Io(IoBuiltin, Span),
    Visit(usize),
    VisitSiblings {
        parent: usize,
        next: usize,
        count: usize,
    },
    Negate(Span),
    Not(Span),
    Boolean(Span),
    Binary(BinaryOperator, Span),
    Logical(LogicalOperator, usize, Span),
    Conditional(usize, usize, Span),
}

const MAX_EAGER_CHILD_TASKS: usize = 32;

fn schedule_children(
    tasks: &mut Vec<Task>,
    parent: usize,
    count: usize,
    children: impl DoubleEndedIterator<Item = usize>,
) {
    if count > MAX_EAGER_CHILD_TASKS {
        tasks.push(Task::VisitSiblings {
            parent,
            next: 0,
            count,
        });
    } else {
        for child in children.rev() {
            tasks.push(Task::Visit(child));
        }
    }
}

fn child_at(parent: &ExpressionKind, index: usize) -> usize {
    match parent {
        ExpressionKind::UserCall { arguments, .. } => arguments[index].expression,
        ExpressionKind::Record { fields, .. } => fields[index].expression,
        ExpressionKind::Tuple { elements }
        | ExpressionKind::Tensor { elements, .. }
        | ExpressionKind::Array { elements, .. }
        | ExpressionKind::List { elements, .. }
        | ExpressionKind::Vector { elements }
        | ExpressionKind::Integers { elements } => elements[index],
        ExpressionKind::Map { entries, .. } => {
            let (key, value) = entries[index / 2];
            if index % 2 == 0 {
                key
            } else {
                value
            }
        }
        _ => unreachable!("only wide ordered expressions have sibling cursors"),
    }
}

pub(crate) enum Evaluation {
    Complete(Value),
    Io {
        builtin: IoBuiltin,
        prompt: Option<Value>,
        fallback: Option<Value>,
        span: Span,
    },
    Call {
        node: usize,
        argument_count: usize,
        span: Span,
    },
}

// Keep numerical materialization and VJP temporaries out of the general
// evaluator frame, including in Windows debug builds with a small host stack.
enum NumericTask {
    Construct(usize),
    Tensor(TensorCall, usize),
    Optimizer(numeric::source_optimizer::TensorOptimizer, usize),
    ScalarUnary(numeric::autodiff::Unary),
    FixedCast(ValueType),
    FixedIntrinsic(crate::value::fixed_integer::intrinsics::Intrinsic),
}

/// Construct the same canonical Option representation as an explicit source
/// constructor. Only Some owns a nominal payload allocation.
fn lookup_option(
    expression: &ResolvedExpression,
    node: usize,
    payload: Option<&Value>,
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    let resolver::NodeMetadata::CollectionOption(kind) = &expression.node_metadata[&node] else {
        unreachable!("resolved collection lookup type");
    };
    let tag = u8::from(payload.is_some());
    if payload.is_some() {
        budget.charge_nominal_allocation(
            VariantValue::allocation_bytes(),
            span,
            DiagnosticKind::VariantAllocation,
        )?;
    }
    Ok(Value::Variant(VariantValue::from_checked(
        kind.clone(),
        tag,
        payload.cloned(),
    )))
}

impl Workspace {
    pub(crate) fn clear(&mut self) {
        self.values.clear();
        self.tasks.clear();
        self.map_order.clear();
        if let Some(tape) = &mut self.tensor_tape {
            tape.clear();
        }
    }

    pub(crate) fn retire_for_reuse(&mut self, max_items: usize) {
        self.clear();
        if self.values.capacity() > max_items {
            self.values = Vec::new();
        }
        if self.tasks.capacity() > max_items {
            self.tasks = Vec::new();
        }
        if self.map_order.capacity() > max_items {
            self.map_order = Vec::new();
        }
        if let Some(tape) = &mut self.tensor_tape {
            tape.retire_for_reuse(max_items);
        }
    }

    pub(crate) fn evaluate(
        &mut self,
        expression: &ResolvedExpression,
        environment: &[Value],
        budget: &mut Budget,
    ) -> Result<Value, Diagnostic> {
        self.start(expression);
        match self.resume(expression, environment, budget, None)? {
            Evaluation::Complete(value) => Ok(value),
            Evaluation::Io {
                builtin,
                prompt,
                span,
                ..
            } => Err(if builtin.output_target().is_some() {
                Diagnostic::new(
                    DiagnosticKind::FunctionUnsupported,
                    span,
                    "stream flush requires a program execution frame",
                )
            } else if prompt.is_some() {
                crate::input::prompt_unavailable(span)
            } else {
                crate::input::unavailable(span)
            }),
            Evaluation::Call { span, .. } => Err(Diagnostic::new(
                DiagnosticKind::FunctionUnsupported,
                span,
                "user calls require a program execution frame",
            )),
        }
    }

    pub(crate) fn start(&mut self, expression: &ResolvedExpression) {
        self.clear();
        self.tasks.push(Task::Visit(expression.syntax.root()));
    }

    pub(crate) fn accept_input_tuple(
        &mut self,
        present: bool,
        line: Value,
        budget: &mut Budget,
        span: Span,
    ) -> Result<(), Diagnostic> {
        self.values.extend([Value::Boolean(present), line]);
        finish_tuple(&mut self.values, 2, budget, span)
    }

    pub(crate) fn accept(&mut self, value: Value) {
        self.values.push(value);
    }

    /// A suspended call can forward its result directly when the caller
    /// has no pending evaluator work or other operands to preserve.
    pub(crate) fn can_forward_call(&self, argument_count: usize) -> bool {
        self.tasks.is_empty() && self.values.len() == argument_count
    }

    /// Consume only the completed arguments at the end of the operand stack.
    /// The earlier values belong to the suspended caller expression.
    pub(crate) fn transfer_call_arguments(
        &mut self,
        count: usize,
        parameters: &[usize],
        environment: &mut [Value],
        supplied: &mut [bool],
    ) {
        debug_assert_eq!(count, parameters.len());
        if count == 0 {
            return;
        }
        let start = self.values.len() - count;
        for (&parameter, value) in parameters.iter().zip(self.values.drain(start..)) {
            environment[parameter] = value;
            supplied[parameter] = true;
        }
    }

    pub(crate) fn resume<'a>(
        &mut self,
        expression: &'a ResolvedExpression,
        environment: &[Value],
        budget: &mut Budget,
        mut literals: Option<&mut LiteralCache<'a>>,
    ) -> Result<Evaluation, Diagnostic> {
        let Self {
            values,
            tasks,
            map_order,
            tensor_tape,
        } = self;
        while let Some(task) = tasks.pop() {
            // A continuation represents an old Visit, not a new source step.
            // Keep only one cursor for the parent's remaining siblings,
            // including across input and user-call suspension.
            let task = match task {
                Task::VisitSiblings {
                    parent,
                    next,
                    count,
                } => {
                    if next + 1 < count {
                        tasks.push(Task::VisitSiblings {
                            parent,
                            next: next + 1,
                            count,
                        });
                    }
                    Task::Visit(child_at(&expression.syntax.nodes()[parent].kind, next))
                }
                task => task,
            };
            let span = match &task {
                Task::Visit(index) => expression.syntax.nodes()[*index].span,
                Task::VisitSiblings { .. } => unreachable!("expanded sibling cursor"),
                Task::UserCall(_, _, span)
                | Task::Tuple(_, span)
                | Task::Numeric(_, span)
                | Task::TensorVjp(_, span)
                | Task::Array(_, span)
                | Task::List(_, span)
                | Task::Map(_, span)
                | Task::Record(_, span)
                | Task::Variant(_, _, span)
                | Task::Field(_, span)
                | Task::Io(_, span)
                | Task::Vector(_, _, span)
                | Task::BitNot(span)
                | Task::Index(_, span)
                | Task::Builtin(_, _, span)
                | Task::BigIntTuple(_, _, span)
                | Task::ArrayIntrinsic(_, _, span)
                | Task::ListIntrinsic(_, _, span)
                | Task::MapIntrinsic(_, _, span)
                | Task::Negate(span)
                | Task::Not(span)
                | Task::Boolean(span)
                | Task::Binary(_, span)
                | Task::Logical(_, _, span)
                | Task::Conditional(_, _, span) => *span,
            };
            budget.charge(1, span)?;
            match task {
                Task::VisitSiblings { .. } => unreachable!("expanded sibling cursor"),
                Task::Visit(index) => {
                    let node = &expression.syntax.nodes()[index];
                    match &node.kind {
                        ExpressionKind::UserCall { arguments, .. } => {
                            if let Some(ResolvedCall::ScalarGraph(graph)) = &expression.calls[index]
                            {
                                values.push(graph.evaluate(environment, budget, node.span)?);
                                continue;
                            }
                            if let Some(ResolvedCall::TensorGraph(graph)) = &expression.calls[index]
                            {
                                if let Some(seed) = graph.seed_expression() {
                                    tasks.push(Task::TensorVjp(index, node.span));
                                    tasks.push(Task::Visit(seed));
                                } else {
                                    values.push(graph.evaluate(
                                        environment,
                                        budget,
                                        node.span,
                                        tensor_tape.get_or_insert_with(Box::default),
                                        None,
                                    )?);
                                }
                                continue;
                            }
                            tasks.push(match &expression.calls[index] {
                                Some(ResolvedCall::Native(_)) => {
                                    return Err(Diagnostic::new(
                                        DiagnosticKind::NativeUnsupported,
                                        node.span,
                                        "native target intrinsics cannot run in the interpreter",
                                    ));
                                }
                                Some(ResolvedCall::Io(input)) => Task::Io(*input, node.span),
                                Some(ResolvedCall::Builtin(builtin)) => {
                                    Task::Builtin(*builtin, index, node.span)
                                }
                                Some(ResolvedCall::BigIntTuple(op)) => {
                                    Task::BigIntTuple(*op, index, node.span)
                                }
                                Some(ResolvedCall::Array(op)) => {
                                    Task::ArrayIntrinsic(*op, index, node.span)
                                }
                                Some(ResolvedCall::List(op)) => {
                                    Task::ListIntrinsic(*op, index, node.span)
                                }
                                Some(ResolvedCall::FixedCast(kind)) => {
                                    Task::Numeric(NumericTask::FixedCast(*kind), node.span)
                                }
                                Some(ResolvedCall::FixedIntrinsic(operation)) => Task::Numeric(
                                    NumericTask::FixedIntrinsic(*operation),
                                    node.span,
                                ),
                                Some(ResolvedCall::ScalarUnary(op)) => {
                                    Task::Numeric(NumericTask::ScalarUnary(*op), node.span)
                                }
                                Some(ResolvedCall::TensorOptimizer(op)) => Task::Numeric(
                                    NumericTask::Optimizer(*op, arguments.len()),
                                    node.span,
                                ),
                                Some(ResolvedCall::Tensor(op)) => Task::Numeric(
                                    NumericTask::Tensor(*op, arguments.len()),
                                    node.span,
                                ),
                                Some(ResolvedCall::Map(op)) => {
                                    Task::MapIntrinsic(*op, index, node.span)
                                }
                                _ => Task::UserCall(index, arguments.len(), node.span),
                            });
                            schedule_children(
                                tasks,
                                index,
                                arguments.len(),
                                arguments.iter().map(|argument| argument.expression),
                            );
                        }
                        ExpressionKind::Variant(constructor) => {
                            tasks.push(Task::Variant(
                                index,
                                constructor.payload.is_some(),
                                node.span,
                            ));
                            if let Some(payload) = constructor.payload {
                                tasks.push(Task::Visit(payload));
                            }
                        }
                        ExpressionKind::Record { fields, .. } => {
                            tasks.push(Task::Record(index, node.span));
                            schedule_children(
                                tasks,
                                index,
                                fields.len(),
                                fields.iter().map(|field| field.expression),
                            );
                        }
                        ExpressionKind::Field { receiver, .. } => {
                            tasks.push(Task::Field(index, node.span));
                            tasks.push(Task::Visit(*receiver));
                        }
                        ExpressionKind::Tuple { elements } => {
                            tasks.push(Task::Tuple(elements.len(), node.span));
                            schedule_children(
                                tasks,
                                index,
                                elements.len(),
                                elements.iter().copied(),
                            );
                        }
                        ExpressionKind::Tensor { elements, .. } => {
                            tasks.push(Task::Numeric(NumericTask::Construct(index), node.span));
                            schedule_children(
                                tasks,
                                index,
                                elements.len(),
                                elements.iter().copied(),
                            );
                        }
                        ExpressionKind::Array { elements, .. } => {
                            tasks.push(Task::Array(index, node.span));
                            schedule_children(
                                tasks,
                                index,
                                elements.len(),
                                elements.iter().copied(),
                            );
                        }
                        ExpressionKind::List { elements, .. } => {
                            tasks.push(Task::List(index, node.span));
                            schedule_children(
                                tasks,
                                index,
                                elements.len(),
                                elements.iter().copied(),
                            );
                        }
                        ExpressionKind::Map { entries, .. } => {
                            tasks.push(Task::Map(index, node.span));
                            schedule_children(
                                tasks,
                                index,
                                2 * entries.len(),
                                entries.iter().flat_map(|&(key, value)| [key, value]),
                            );
                        }
                        ExpressionKind::Vector { elements }
                        | ExpressionKind::Integers { elements } => {
                            tasks.push(Task::Vector(
                                elements.len(),
                                matches!(&node.kind, ExpressionKind::Integers { .. }),
                                node.span,
                            ));
                            schedule_children(
                                tasks,
                                index,
                                elements.len(),
                                elements.iter().copied(),
                            );
                        }
                        ExpressionKind::Index {
                            vector,
                            index,
                            operator_span,
                            ..
                        } => {
                            tasks.push(Task::Index(*index, *operator_span));
                            tasks.push(Task::Visit(*index));
                            tasks.push(Task::Visit(*vector));
                        }
                        ExpressionKind::Integer(value) => values.push(Value::Integer(*value)),
                        ExpressionKind::Float(value) => values.push(Value::Float(*value)),
                        ExpressionKind::Decimal(value) => values.push(Value::Decimal(*value)),
                        ExpressionKind::Boolean(value) => values.push(Value::Boolean(*value)),
                        ExpressionKind::String(value) => {
                            budget.charge_text_allocation(value.len(), node.span)?;
                            values.push(match literals.as_deref_mut() {
                                Some(cache) => Value::String(cache.intern(value)),
                                None => Value::from(value.as_str()),
                            });
                        }
                        ExpressionKind::Name(name) => {
                            let value = expression.slots[index]
                                .and_then(|slot| environment.get(slot))
                                .cloned()
                                .ok_or_else(|| resolver::unknown_name(name, node.span))?;
                            values.push(value);
                        }
                        ExpressionKind::Group { expression } => {
                            tasks.push(Task::Visit(*expression))
                        }
                        ExpressionKind::Conditional { branches, .. } => {
                            let condition = branches[0].condition;
                            let span = expression.syntax.nodes()[condition].span;
                            tasks.push(Task::Conditional(index, 0, span));
                            tasks.push(Task::Visit(condition));
                        }
                        ExpressionKind::BitNot {
                            operand,
                            operator_span,
                        } => {
                            tasks.push(Task::BitNot(*operator_span));
                            tasks.push(Task::Visit(*operand));
                        }
                        ExpressionKind::Negate {
                            operand,
                            operator_span,
                        } => {
                            tasks.push(match expression.calls[index] {
                                Some(ResolvedCall::Tensor(operation)) => {
                                    Task::Numeric(NumericTask::Tensor(operation, 1), *operator_span)
                                }
                                _ => Task::Negate(*operator_span),
                            });
                            tasks.push(Task::Visit(*operand));
                        }
                        ExpressionKind::Not {
                            operand,
                            operator_span,
                        } => {
                            tasks.push(Task::Not(*operator_span));
                            tasks.push(Task::Visit(*operand));
                        }
                        ExpressionKind::Binary {
                            left,
                            operator,
                            right,
                            operator_span,
                        } => {
                            if let Some(ResolvedCall::Tensor(operation)) = expression.calls[index] {
                                tasks.push(Task::Numeric(
                                    NumericTask::Tensor(operation, 2),
                                    *operator_span,
                                ));
                            } else if direct_operand(&expression.syntax.nodes()[*left].kind)
                                && direct_operand(&expression.syntax.nodes()[*right].kind)
                            {
                                values.push(evaluate_direct_binary(
                                    expression,
                                    environment,
                                    *left,
                                    *right,
                                    *operator,
                                    *operator_span,
                                    budget,
                                )?);
                                continue;
                            } else {
                                tasks.push(Task::Binary(*operator, *operator_span));
                            }
                            tasks.push(Task::Visit(*right));
                            tasks.push(Task::Visit(*left));
                        }
                        ExpressionKind::Logical {
                            left,
                            operator,
                            right,
                            operator_span,
                        } => {
                            tasks.push(Task::Logical(*operator, *right, *operator_span));
                            tasks.push(Task::Visit(*left));
                        }
                    }
                }
                Task::Variant(node, has_payload, span) => {
                    let resolver::NodeMetadata::Variant { kind, tag } =
                        &expression.node_metadata[&node]
                    else {
                        unreachable!("resolved variant constructor");
                    };
                    let payload = if has_payload {
                        budget.charge_nominal_allocation(
                            VariantValue::allocation_bytes(),
                            span,
                            DiagnosticKind::VariantAllocation,
                        )?;
                        Some(values.pop().expect("resolved variant payload"))
                    } else {
                        None
                    };
                    values.push(Value::Variant(VariantValue::from_checked(
                        kind.clone(),
                        *tag,
                        payload,
                    )));
                }
                Task::Record(node, span) => {
                    let resolver::NodeMetadata::Record { kind, order } =
                        &expression.node_metadata[&node]
                    else {
                        unreachable!("resolved record constructor");
                    };
                    budget.charge(order.len() as u64, span)?;
                    budget.charge_nominal_allocation(
                        RecordValue::allocation_bytes(order.len()),
                        span,
                        DiagnosticKind::RecordAllocation,
                    )?;
                    let start = values.len() - order.len();
                    let mut fields = Vec::new();
                    fields.try_reserve_exact(order.len()).map_err(|_| {
                        Diagnostic::new(
                            DiagnosticKind::RecordAllocation,
                            span,
                            "could not reserve record storage",
                        )
                    })?;
                    for &input in order.iter() {
                        fields.push(std::mem::replace(&mut values[start + input], Value::Unit));
                    }
                    values.truncate(start);
                    values.push(Value::Record(RecordValue::from_checked(
                        kind.clone(),
                        fields,
                    )));
                }
                Task::Field(node, _) => {
                    let resolver::NodeMetadata::Field(offset) = expression.node_metadata[&node]
                    else {
                        unreachable!("resolved record field");
                    };
                    let Some(Value::Record(value)) = values.pop() else {
                        unreachable!("field receiver was resolved as a record");
                    };
                    values.push(value.fields()[offset].clone());
                }
                Task::Tuple(count, span) => finish_tuple(values, count, budget, span)?,
                Task::Numeric(operation, span) => {
                    finish_numeric(operation, expression, values, budget, span)?;
                }
                Task::TensorVjp(index, span) => {
                    let Some(ResolvedCall::TensorGraph(graph)) = &expression.calls[index] else {
                        unreachable!("resolved tensor graph");
                    };
                    let seed = values.last_mut().expect("evaluated upstream");
                    *seed = graph.evaluate(
                        environment,
                        budget,
                        span,
                        tensor_tape.get_or_insert_with(Box::default),
                        Some(seed),
                    )?;
                }
                Task::Array(node, span) => {
                    let ExpressionKind::Array {
                        elements,
                        empty_element_type,
                    } = &expression.syntax.nodes()[node].kind
                    else {
                        unreachable!("fixed array task");
                    };
                    let count = elements.len();
                    let start = values.len() - count;
                    let element = empty_element_type
                        .clone()
                        .unwrap_or_else(|| values[start].kind());
                    let mut elements = reserve_array_elements(&element, count, budget, span)?;
                    let kind = array_result_kind(expression, node, &element, count);
                    elements.extend(values.drain(start..));
                    values.push(Value::Array(ArrayValue::from_checked(kind, elements)));
                }
                Task::List(node, span) => {
                    let ExpressionKind::List {
                        elements,
                        empty_element_type,
                    } = &expression.syntax.nodes()[node].kind
                    else {
                        unreachable!("typed list task");
                    };
                    let count = elements.len();
                    let start = values.len() - count;
                    let element = empty_element_type
                        .clone()
                        .unwrap_or_else(|| values[start].kind());
                    budget.charge((count + element.node_count() + 1) as u64, span)?;
                    let bytes = ListValue::allocation_bytes(&element, count).ok_or_else(|| {
                        Diagnostic::new(
                            DiagnosticKind::ListAllocation,
                            span,
                            "dynamic list allocation size exceeds configured limits",
                        )
                    })?;
                    budget.charge_list_allocation(bytes, span)?;
                    let kind = list_result_kind(expression, node, &element);
                    let mut items = Vec::new();
                    items.try_reserve_exact(count).map_err(|_| {
                        Diagnostic::new(
                            DiagnosticKind::ListAllocation,
                            span,
                            "could not reserve dynamic list storage",
                        )
                    })?;
                    items.extend(values.drain(start..));
                    values.push(Value::List(ListValue::from_checked(kind, items)));
                }
                Task::Map(node, span) => {
                    let ExpressionKind::Map {
                        entries,
                        empty_types,
                    } = &expression.syntax.nodes()[node].kind
                    else {
                        unreachable!("checked map literal task");
                    };
                    let count = entries.len();
                    let start = values.len() - 2 * count;
                    let (key, value) = empty_types
                        .clone()
                        .unwrap_or_else(|| (values[start].kind(), values[start + 1].kind()));
                    let kind = map_result_kind(expression, node, &key, &value);
                    budget.charge(
                        (2 * count + key.node_count() + value.node_count() + 1) as u64,
                        span,
                    )?;
                    let bytes =
                        MapValue::allocation_bytes(&key, &value, count).ok_or_else(|| {
                            Diagnostic::new(
                                DiagnosticKind::MapAllocation,
                                span,
                                "map storage size exceeds its configured limits",
                            )
                        })?;
                    budget.charge_map_allocation(bytes, span)?;
                    let mut sorted: Vec<(Value, Value)> = Vec::new();
                    sorted.try_reserve_exact(count).map_err(|_| {
                        Diagnostic::new(
                            DiagnosticKind::MapAllocation,
                            span,
                            "cannot reserve ordered map storage",
                        )
                    })?;
                    // Keep large-literal shifts to small offsets instead of
                    // full pairs of owned values. The previous direct path
                    // remains cheap for small literals and available if the
                    // optional scratch allocation fails.
                    const MIN_INDIRECT_MAP_ENTRIES: usize = 32;
                    map_order.clear();
                    if count >= MIN_INDIRECT_MAP_ENTRIES
                        && map_order.try_reserve_exact(count).is_ok()
                    {
                        for source in 0..count {
                            let position = ordered_map_insert_position(
                                &values[start + 2 * source],
                                map_order.len(),
                                |mid| &values[start + 2 * map_order[mid]],
                                budget,
                                span,
                            )?;
                            map_order.insert(position, source);
                        }
                        for source in map_order.drain(..) {
                            let offset = start + 2 * source;
                            sorted.push((
                                std::mem::replace(&mut values[offset], Value::Unit),
                                std::mem::replace(&mut values[offset + 1], Value::Unit),
                            ));
                        }
                        values.truncate(start);
                    } else {
                        let mut incoming = values.drain(start..);
                        for _ in 0..count {
                            let entry_key = incoming.next().expect("resolved key");
                            let entry_value = incoming.next().expect("resolved value");
                            let position = ordered_map_insert_position(
                                &entry_key,
                                sorted.len(),
                                |mid| &sorted[mid].0,
                                budget,
                                span,
                            )?;
                            sorted.insert(position, (entry_key, entry_value));
                        }
                    }
                    values.push(Value::Map(MapValue::from_checked(kind, sorted)));
                }
                Task::Vector(count, integers, span) => {
                    budget.charge(count as u64, span)?;
                    let start = values.len() - count;
                    if integers {
                        let mut elements = numeric::buffer(count, budget, span)?;
                        for value in &values[start..] {
                            elements.push(value.require_integer(span)?);
                        }
                        values.truncate(start);
                        values.push(Value::Integers(
                            crate::value::IntegerVector::from_values(elements)
                                .expect("bounded collection"),
                        ));
                        continue;
                    }
                    let mut elements = numeric::buffer(count, budget, span)?;
                    for value in &values[start..] {
                        elements.push(finite_number(value.require_float(span)?, span)?);
                    }
                    values.truncate(start);
                    values.push(numeric::vector(elements, span)?);
                }
                Task::Index(index_node, span) => {
                    let index = values.pop().unwrap().require_integer(span)?;
                    let value = values.pop().unwrap();
                    if let Some(tensor) = value.as_tensor() {
                        let index_span = expression.syntax.nodes()[index_node].span;
                        values.push(select_tensor(tensor, index, index_span)?);
                        continue;
                    }
                    if let Some(tuple) = value.as_tuple() {
                        let element = usize::try_from(index)
                            .ok()
                            .and_then(|i| tuple.elements().get(i))
                            .cloned()
                            .ok_or_else(|| {
                                Diagnostic::new(
                                    DiagnosticKind::TupleIndex,
                                    span,
                                    "tuple index outside arity",
                                )
                            })?;
                        values.push(element);
                        continue;
                    }
                    if let Some(array) = value.as_array() {
                        let element = usize::try_from(index)
                            .ok()
                            .and_then(|index| array.elements().get(index))
                            .ok_or_else(|| {
                                Diagnostic::new(
                                    DiagnosticKind::ArrayIndex,
                                    expression.syntax.nodes()[index_node].span,
                                    format!(
                                        "index {index} is outside fixed array length {}",
                                        array.len()
                                    ),
                                )
                            })?;
                        values.push(element.clone());
                        continue;
                    }
                    if let Some(list) = value.as_list() {
                        let element = usize::try_from(index)
                            .ok()
                            .and_then(|index| list.elements().get(index))
                            .ok_or_else(|| {
                                Diagnostic::new(
                                    DiagnosticKind::ListIndex,
                                    expression.syntax.nodes()[index_node].span,
                                    format!(
                                        "index {index} is outside dynamic list length {}",
                                        list.len()
                                    ),
                                )
                            })?;
                        values.push(element.clone());
                        continue;
                    }
                    if let Some(array) = value.as_integers() {
                        let element = usize::try_from(index)
                            .ok()
                            .and_then(|index| array.as_slice().get(index))
                            .ok_or_else(|| {
                                Diagnostic::new(
                                    DiagnosticKind::VectorIndex,
                                    span,
                                    format!(
                                        "index {index} is outside integer collection length {}",
                                        array.len()
                                    ),
                                )
                            })?;
                        values.push(Value::Integer(*element));
                        continue;
                    }
                    let vector = value.require_vector(span)?;
                    let element = usize::try_from(index)
                        .ok()
                        .and_then(|i| vector.as_slice().get(i))
                        .ok_or_else(|| {
                            Diagnostic::new(
                                DiagnosticKind::VectorIndex,
                                span,
                                format!("index {index} is outside vector length {}", vector.len()),
                            )
                        })?;
                    values.push(Value::Float(*element));
                }
                Task::Builtin(builtin, node, span) => {
                    let ExpressionKind::UserCall { arguments, .. } =
                        &expression.syntax.nodes()[node].kind
                    else {
                        unreachable!("resolved builtin call")
                    };
                    let count = arguments.len();
                    let start = values.len() - count;
                    let value = numeric::evaluate_with_spans(
                        builtin,
                        &values[start..],
                        budget,
                        span,
                        |i| expression.syntax.nodes()[arguments[i].expression].span,
                    )?;
                    values.truncate(start);
                    values.push(value);
                }
                Task::BigIntTuple(op, node, span) => {
                    let ExpressionKind::UserCall { arguments, .. } =
                        &expression.syntax.nodes()[node].kind
                    else {
                        unreachable!("resolved bigint tuple call")
                    };
                    debug_assert_eq!(arguments.len(), op.arity());
                    evaluate_bigint_tuple(op, values, budget, span, |index| {
                        expression.syntax.nodes()[arguments[index].expression].span
                    })?;
                }
                Task::ArrayIntrinsic(operation, node, span) => {
                    let start = values.len() - operation.arity();
                    if operation == ArrayIntrinsic::Fill {
                        let count = usize::try_from(values[start + 1].require_integer(span)?)
                            .expect("resolved array_fill length");
                        let element = values[start].kind();
                        let mut elements = reserve_array_elements(&element, count, budget, span)?;
                        let kind = array_result_kind(expression, node, &element, count);
                        // Values are immutable; cloning nested values safely
                        // shares their backing but creates a fresh outer array.
                        elements.resize(count, values[start].clone());
                        values.truncate(start);
                        values.push(Value::Array(ArrayValue::from_checked(kind, elements)));
                        continue;
                    }
                    let array = values[start].as_array().expect("checked array argument");
                    let result = match operation {
                        ArrayIntrinsic::Fill => unreachable!("array_fill evaluated separately"),
                        ArrayIntrinsic::Len => Value::Integer(array.len() as i64),
                        ArrayIntrinsic::Concat => {
                            let right = values[start + 1]
                                .as_array()
                                .expect("checked array argument");
                            if array.is_empty() {
                                Value::Array(right.clone())
                            } else if right.is_empty() {
                                Value::Array(array.clone())
                            } else {
                                let length = array.len() + right.len();
                                let mut elements =
                                    reserve_array_snapshot(array, length, budget, span)?;
                                elements.extend_from_slice(array.elements());
                                elements.extend_from_slice(right.elements());
                                let kind = array_result_kind(
                                    expression,
                                    node,
                                    array.element_type(),
                                    length,
                                );
                                Value::Array(ArrayValue::from_checked(kind, elements))
                            }
                        }
                        ArrayIntrinsic::Get => {
                            let position = values[start + 1].require_integer(span)?;
                            lookup_option(
                                expression,
                                node,
                                usize::try_from(position)
                                    .ok()
                                    .and_then(|position| array.elements().get(position)),
                                budget,
                                span,
                            )?
                        }
                        ArrayIntrinsic::GetOr => {
                            let index = values[start + 1].require_integer(span)?;
                            usize::try_from(index)
                                .ok()
                                .and_then(|index| array.elements().get(index))
                                .unwrap_or(&values[start + 2])
                                .clone()
                        }
                        ArrayIntrinsic::Set | ArrayIntrinsic::Swap => {
                            let ExpressionKind::UserCall { arguments, .. } =
                                &expression.syntax.nodes()[node].kind
                            else {
                                unreachable!("resolved array operation");
                            };
                            let check_index = |argument: usize| -> Result<usize, Diagnostic> {
                                let position = values[start + argument].require_integer(span)?;
                                usize::try_from(position)
                                    .ok()
                                    .filter(|&index| index < array.len())
                                    .ok_or_else(|| {
                                        Diagnostic::new(
                                            DiagnosticKind::ArrayIndex,
                                            expression.syntax.nodes()
                                                [arguments[argument].expression]
                                                .span,
                                            format!(
                                                "index {position} is outside fixed array length {}",
                                                array.len()
                                            ),
                                        )
                                    })
                            };
                            let first = check_index(1)?;
                            if operation == ArrayIntrinsic::Swap {
                                let second = check_index(2)?;
                                if first == second {
                                    charge_array_snapshot(array, array.len(), budget, span)?;
                                    Value::Array(array.clone())
                                } else {
                                    snapshot_array(array, budget, span, |items| {
                                        items.swap(first, second);
                                    })?
                                }
                            } else {
                                let mut items =
                                    reserve_array_snapshot(array, array.len(), budget, span)?;
                                copy_snapshot_with_value(
                                    &mut items,
                                    array.elements(),
                                    first,
                                    true,
                                    values[start + 2].clone(),
                                );
                                Value::Array(ArrayValue::from_checked(array.kind().clone(), items))
                            }
                        }
                        ArrayIntrinsic::Reverse if array.len() <= 1 => {
                            charge_array_snapshot(array, array.len(), budget, span)?;
                            Value::Array(array.clone())
                        }
                        ArrayIntrinsic::Reverse => snapshot_array(array, budget, span, |items| {
                            items.reverse();
                        })?,
                    };
                    values.truncate(start);
                    values.push(result);
                }
                Task::ListIntrinsic(operation, node, span) => {
                    let ExpressionKind::UserCall { arguments, .. } =
                        &expression.syntax.nodes()[node].kind
                    else {
                        unreachable!("resolved list operation");
                    };
                    let count = arguments.len();
                    let start = values.len() - count;
                    let list = values[start]
                        .as_list()
                        .expect("list operation has checked first argument");
                    let result = if operation == ListIntrinsic::Len {
                        Value::Integer(list.len() as i64)
                    } else if operation == ListIntrinsic::Get {
                        let position = values[start + 1].require_integer(span)?;
                        lookup_option(
                            expression,
                            node,
                            usize::try_from(position)
                                .ok()
                                .and_then(|position| list.elements().get(position)),
                            budget,
                            span,
                        )?
                    } else {
                        let index = if operation == ListIntrinsic::Set
                            || operation == ListIntrinsic::Remove
                            || operation == ListIntrinsic::Swap
                        {
                            let n = values[start + 1].require_integer(span)?;
                            Some(
                                usize::try_from(n)
                                    .ok()
                                    .filter(|&n| n < list.len())
                                    .ok_or_else(|| {
                                        Diagnostic::new(
                                            DiagnosticKind::ListIndex,
                                            expression.syntax.nodes()[arguments[1].expression].span,
                                            format!(
                                                "index {n} is outside dynamic list length {}",
                                                list.len()
                                            ),
                                        )
                                    })?,
                            )
                        } else {
                            None
                        };
                        let second_index = if operation == ListIntrinsic::Swap {
                            let position = values[start + 2].require_integer(span)?;
                            Some(
                                usize::try_from(position)
                                    .ok()
                                    .filter(|&index| index < list.len())
                                    .ok_or_else(|| {
                                        Diagnostic::new(
                                            DiagnosticKind::ListIndex,
                                            expression.syntax.nodes()[arguments[2].expression].span,
                                            format!(
                                                "index {position} is outside dynamic list length {}",
                                                list.len()
                                            ),
                                        )
                                    })?,
                            )
                        } else {
                            None
                        };
                        let length = if operation == ListIntrinsic::Push {
                            list.len().checked_add(1)
                        } else if operation == ListIntrinsic::Remove {
                            list.len().checked_sub(1)
                        } else {
                            Some(list.len())
                        }
                        .filter(|&length| length <= MAX_LIST_LENGTH)
                        .ok_or_else(|| {
                            Diagnostic::new(
                                DiagnosticKind::ListLimit,
                                span,
                                "dynamic list update would exceed its 4096-element limit",
                            )
                        })?;
                        budget.charge((length + list.kind().node_count() + 1) as u64, span)?;
                        let bytes = ListValue::allocation_bytes(list.element_type(), length)
                            .ok_or_else(|| {
                                Diagnostic::new(
                                    DiagnosticKind::ListAllocation,
                                    span,
                                    "list update allocation size overflow",
                                )
                            })?;
                        budget.charge_list_allocation(bytes, span)?;
                        if (operation == ListIntrinsic::Swap && index == second_index)
                            || (operation == ListIntrinsic::Reverse && length <= 1)
                        {
                            let unchanged = Value::List(list.clone());
                            values.truncate(start);
                            values.push(unchanged);
                            continue;
                        }
                        let mut items = Vec::new();
                        items.try_reserve_exact(length).map_err(|_| {
                            Diagnostic::new(
                                DiagnosticKind::ListAllocation,
                                span,
                                "could not reserve new immutable list storage",
                            )
                        })?;
                        let elements = list.elements();
                        match operation {
                            ListIntrinsic::Push => {
                                items.extend_from_slice(elements);
                                items.push(values[start + 1].clone());
                            }
                            ListIntrinsic::Set => {
                                copy_snapshot_with_value(
                                    &mut items,
                                    elements,
                                    index.expect("checked list index"),
                                    true,
                                    values[start + 2].clone(),
                                );
                            }
                            ListIntrinsic::Remove => {
                                let index = index.expect("checked list index");
                                items.extend_from_slice(&elements[..index]);
                                items.extend_from_slice(&elements[index + 1..]);
                            }
                            ListIntrinsic::Reverse => {
                                items.extend_from_slice(elements);
                                items.reverse();
                            }
                            ListIntrinsic::Swap => {
                                items.extend_from_slice(elements);
                                items.swap(
                                    index.expect("checked first list index"),
                                    second_index.expect("checked second list index"),
                                );
                            }
                            ListIntrinsic::Len | ListIntrinsic::Get => {
                                unreachable!("query needs no list snapshot allocation")
                            }
                        }
                        Value::List(ListValue::from_checked(list.kind().clone(), items))
                    };
                    values.truncate(start);
                    values.push(result);
                }
                Task::MapIntrinsic(operation, node, span) => {
                    let ExpressionKind::UserCall { arguments, .. } =
                        &expression.syntax.nodes()[node].kind
                    else {
                        unreachable!("typed map intrinsic");
                    };
                    let count = arguments.len();
                    let start = values.len() - count;
                    let map = values[start]
                        .as_map()
                        .expect("first argument checked as a map");
                    let key_index = if matches!(
                        operation,
                        MapIntrinsic::Len | MapIntrinsic::Keys | MapIntrinsic::Values
                    ) {
                        None
                    } else {
                        let query = &values[start + 1];
                        let mut low = 0;
                        let mut high = map.len();
                        let mut found = None;
                        while low < high {
                            let middle = low + (high - low) / 2;
                            let existing = &map.entries()[middle].0;
                            budget.charge(key_work(query, existing), span)?;
                            match key_compare(query, existing) {
                                std::cmp::Ordering::Less => high = middle,
                                std::cmp::Ordering::Greater => low = middle + 1,
                                std::cmp::Ordering::Equal => {
                                    found = Some(middle);
                                    break;
                                }
                            }
                        }
                        Some((found, low))
                    };
                    let result = match operation {
                        MapIntrinsic::Len => Value::Integer(map.len() as i64),
                        MapIntrinsic::Keys | MapIntrinsic::Values => {
                            // A map has at most 1024 entries, so its canonical
                            // ordered projection fits the list length limit.
                            let projected = if operation == MapIntrinsic::Keys {
                                map.key_type()
                            } else {
                                map.value_type()
                            };
                            let length = map.len();
                            budget.charge((length + projected.node_count() + 1) as u64, span)?;
                            let bytes = ListValue::allocation_bytes(projected, length).ok_or_else(
                                || {
                                    Diagnostic::new(
                                        DiagnosticKind::ListAllocation,
                                        span,
                                        "map projection storage size exceeds list bounds",
                                    )
                                },
                            )?;
                            budget.charge_list_allocation(bytes, span)?;
                            let mut items = Vec::new();
                            items.try_reserve_exact(length).map_err(|_| {
                                Diagnostic::new(
                                    DiagnosticKind::ListAllocation,
                                    span,
                                    "could not reserve ordered map projection",
                                )
                            })?;
                            for (key, value) in map.entries() {
                                items.push(if operation == MapIntrinsic::Keys {
                                    key.clone()
                                } else {
                                    value.clone()
                                });
                            }
                            let kind = list_result_kind(expression, node, projected);
                            Value::List(ListValue::from_checked(kind, items))
                        }
                        MapIntrinsic::Contains => {
                            Value::Boolean(key_index.expect("lookup").0.is_some())
                        }
                        MapIntrinsic::Get => lookup_option(
                            expression,
                            node,
                            key_index
                                .expect("lookup")
                                .0
                                .map(|found| &map.entries()[found].1),
                            budget,
                            span,
                        )?,
                        MapIntrinsic::GetOr => {
                            if let Some(found) = key_index.expect("lookup").0 {
                                map.entries()[found].1.clone()
                            } else {
                                values[start + 2].clone()
                            }
                        }
                        MapIntrinsic::Remove if key_index.expect("lookup").0.is_none() => {
                            // Removing an absent key is an immutable no-op.
                            values[start].clone()
                        }
                        MapIntrinsic::Remove | MapIntrinsic::Set => {
                            let (found, insertion) = key_index.expect("checked key lookup");
                            let next_len = if operation == MapIntrinsic::Remove {
                                map.len() - 1
                            } else if found.is_some() {
                                map.len()
                            } else {
                                map.len().checked_add(1).ok_or_else(|| {
                                    Diagnostic::new(
                                        DiagnosticKind::MapLimit,
                                        span,
                                        "map size arithmetic overflow",
                                    )
                                })?
                            };
                            if next_len > MAX_MAP_ENTRIES {
                                return Err(Diagnostic::new(
                                    DiagnosticKind::MapLimit,
                                    span,
                                    "map update exceeds its 1024-entry limit",
                                ));
                            }
                            budget.charge((next_len + map.kind().node_count() + 1) as u64, span)?;
                            let bytes = MapValue::allocation_bytes(
                                map.key_type(),
                                map.value_type(),
                                next_len,
                            )
                            .ok_or_else(|| {
                                Diagnostic::new(
                                    DiagnosticKind::MapAllocation,
                                    span,
                                    "map update allocation size overflow",
                                )
                            })?;
                            budget.charge_map_allocation(bytes, span)?;
                            let mut entries = Vec::new();
                            entries.try_reserve_exact(next_len).map_err(|_| {
                                Diagnostic::new(
                                    DiagnosticKind::MapAllocation,
                                    span,
                                    "could not reserve new immutable map storage",
                                )
                            })?;
                            match operation {
                                MapIntrinsic::Remove => {
                                    let index = found.expect("validated map removal index");
                                    let previous = map.entries();
                                    entries.extend_from_slice(&previous[..index]);
                                    entries.extend_from_slice(&previous[index + 1..]);
                                }
                                MapIntrinsic::Set => {
                                    let previous = map.entries();
                                    if found.is_none() {
                                        // Preserve the logical suffix-work charge even
                                        // though we now write the sorted suffix once.
                                        budget.charge((previous.len() - insertion) as u64, span)?;
                                    }
                                    copy_snapshot_with_value(
                                        &mut entries,
                                        previous,
                                        found.unwrap_or(insertion),
                                        found.is_some(),
                                        (values[start + 1].clone(), values[start + 2].clone()),
                                    );
                                }
                                _ => unreachable!("map update operation"),
                            }
                            Value::Map(MapValue::from_checked(map.kind().clone(), entries))
                        }
                    };
                    values.truncate(start);
                    values.push(result);
                }
                Task::Io(input, span) => {
                    let fallback = input
                        .has_fallback()
                        .then(|| values.pop().expect("typed fallback"));
                    let prompt = input.prompts().then(|| values.pop().expect("typed prompt"));
                    return Ok(Evaluation::Io {
                        builtin: input,
                        prompt,
                        fallback,
                        span,
                    });
                }
                Task::UserCall(node, count, span) => {
                    // Leave the arguments in their existing workspace buffer.
                    return Ok(Evaluation::Call {
                        node,
                        argument_count: count,
                        span,
                    });
                }
                Task::BitNot(span) => {
                    let value = values.pop().unwrap();
                    values.push(match crate::value::fixed_integer::invert(&value) {
                        Some(value) => value,
                        None => Value::Integer(!value.require_integer(span)?),
                    });
                }
                Task::Negate(span) => {
                    let value = values.pop().unwrap();
                    values.push(match value {
                        Value::Float(value) => finite(-value.get(), span)?,
                        Value::BigInt(value) => Value::BigInt(value.negated()),
                        value @ (Value::FixedInteger(_) | Value::WideFixedInteger(_)) => {
                            crate::value::fixed_integer::negate(&value, span)?
                        }
                        Value::Decimal(value) => Value::Decimal(
                            crate::decimal::Decimal::new(-value.coefficient(), value.scale())
                                .expect("bounded canonical decimal negation"),
                        ),
                        _ => Value::Integer(
                            value
                                .require_integer(span)?
                                .checked_neg()
                                .ok_or_else(|| overflow(span))?,
                        ),
                    });
                }
                Task::Not(span) => {
                    let value = values.pop().unwrap().require_boolean(span)?;
                    values.push(Value::Boolean(!value));
                }
                Task::Boolean(span) => {
                    let value = values.pop().unwrap().require_boolean(span)?;
                    values.push(Value::Boolean(value));
                }
                Task::Binary(operator, span) => {
                    let right = values.pop().unwrap();
                    let left = values.pop().unwrap();
                    values.push(evaluate_binary_operands(
                        operator, &left, &right, budget, span,
                    )?);
                }
                Task::Logical(operator, right, span) => {
                    let left = values.pop().unwrap().require_boolean(span)?;
                    if (operator == LogicalOperator::And && !left)
                        || (operator == LogicalOperator::Or && left)
                    {
                        values.push(Value::Boolean(left));
                    } else {
                        tasks.push(Task::Boolean(span));
                        tasks.push(Task::Visit(right));
                    }
                }
                Task::Conditional(node, branch, span) => {
                    let ExpressionKind::Conditional {
                        branches,
                        otherwise,
                    } = &expression.syntax.nodes()[node].kind
                    else {
                        unreachable!("conditional expression task")
                    };
                    if values.pop().unwrap().require_boolean(span)? {
                        tasks.push(Task::Visit(branches[branch].result));
                    } else if let Some(next) = branches.get(branch + 1) {
                        let span = expression.syntax.nodes()[next.condition].span;
                        tasks.push(Task::Conditional(node, branch + 1, span));
                        tasks.push(Task::Visit(next.condition));
                    } else {
                        tasks.push(Task::Visit(*otherwise));
                    }
                }
            }
        }
        Ok(Evaluation::Complete(
            values
                .pop()
                .expect("a resolved expression produces one value"),
        ))
    }
}

fn direct_operand(kind: &ExpressionKind) -> bool {
    matches!(
        kind,
        ExpressionKind::Integer(_)
            | ExpressionKind::Float(_)
            | ExpressionKind::Decimal(_)
            | ExpressionKind::Boolean(_)
            | ExpressionKind::Name(_)
    )
}

/// Two leaf visits cannot suspend. Keep their original left-to-right charges
/// and spans, then use the same metering and kernels as the task path.
#[inline(never)]
fn evaluate_direct_binary(
    expression: &ResolvedExpression,
    environment: &[Value],
    left: usize,
    right: usize,
    operator: BinaryOperator,
    span: Span,
    budget: &mut Budget,
) -> Result<Value, Diagnostic> {
    let mut read_operand = |index: usize| -> Result<Value, Diagnostic> {
        let node = &expression.syntax.nodes()[index];
        budget.charge(1, node.span)?;
        Ok(match &node.kind {
            ExpressionKind::Integer(value) => Value::Integer(*value),
            ExpressionKind::Float(value) => Value::Float(*value),
            ExpressionKind::Decimal(value) => Value::Decimal(*value),
            ExpressionKind::Boolean(value) => Value::Boolean(*value),
            ExpressionKind::Name(name) => expression.slots[index]
                .and_then(|slot| environment.get(slot))
                .cloned()
                .ok_or_else(|| resolver::unknown_name(name, node.span))?,
            _ => unreachable!("checked direct operand syntax"),
        })
    };
    let left = read_operand(left)?;
    let right = read_operand(right)?;
    budget.charge(1, span)?;
    evaluate_binary_operands(operator, &left, &right, budget, span)
}

fn evaluate_binary_operands(
    operator: BinaryOperator,
    left: &Value,
    right: &Value,
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    // Plain integers never need composite, text or fixed-width type work
    // charges. Use the same checked kernel as the general dispatch directly.
    if let (Value::Integer(left), Value::Integer(right)) = (left, right) {
        return apply_integer_binary(operator, *left, *right, span);
    }
    if let (Some(a), Some(b)) = (left.as_vector(), right.as_vector()) {
        budget.charge(a.len().max(b.len()) as u64, span)?;
    }
    if let (Some(a), Some(b)) = (left.as_tile(), right.as_tile()) {
        budget.charge(a.len().max(b.len()) as u64, span)?;
    }
    if let (Some(a), Some(b)) = (left.as_integers(), right.as_integers()) {
        budget.charge(a.len().max(b.len()) as u64, span)?;
    }
    if let (Some(a), Some(b)) = (left.composite_work(), right.composite_work()) {
        budget.charge(a.max(b), span)?;
    }
    apply_binary_with_budget(operator, left, right, budget, span)
}

#[inline(never)]
fn finish_numeric(
    operation: NumericTask,
    expression: &ResolvedExpression,
    values: &mut Vec<Value>,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    let count = match operation {
        NumericTask::Construct(node) => {
            let ExpressionKind::Tensor { kind, elements } = &expression.syntax.nodes()[node].kind
            else {
                unreachable!("resolved tensor literal");
            };
            let shape = kind.as_tensor().expect("resolved tensor type").dimensions();
            let count = elements.len();
            budget.charge(count as u64, span)?;
            let mut cells = numeric::buffer(count, budget, span)?;
            for value in values.drain(values.len() - count..) {
                let Value::Float(cell) = value else {
                    unreachable!("typed tensor cell");
                };
                cells.push(cell);
            }
            let vector =
                crate::value::NumericVector::from_finite(cells).expect("bounded tensor buffer");
            let tensor = crate::value::NumericTensor::from_vector(vector, shape)
                .expect("typed tensor literal shape");
            values.push(source_tensor::wrap(tensor));
            return Ok(());
        }
        NumericTask::ScalarUnary(_) | NumericTask::FixedCast(_) => 1,
        NumericTask::FixedIntrinsic(operation) => operation.arity(),
        NumericTask::Tensor(_, count) | NumericTask::Optimizer(_, count) => count,
    };
    let start = values.len() - count;
    let args = &values[start..];
    let value = match operation {
        NumericTask::Tensor(operation, _) => operation.evaluate(args, budget, span)?,
        NumericTask::Optimizer(operation, _) => operation.evaluate(args, budget, span)?,
        NumericTask::FixedCast(kind) => {
            crate::value::fixed_integer::cast(kind, &args[0], budget, span)?
        }
        NumericTask::FixedIntrinsic(operation) => {
            use crate::value::fixed_integer::intrinsics::ResultValue;
            match operation.evaluate(args, budget, span)? {
                ResultValue::Scalar(value) => value,
                ResultValue::Overflow(value, overflow) => {
                    let components = [value, Value::Boolean(overflow)];
                    let mut elements = reserve_tuple(&components, budget, span)?;
                    elements.extend(components);
                    checked_tuple(elements, span)?
                }
            }
        }
        NumericTask::ScalarUnary(operation) => {
            numeric::source_autodiff::unary(operation, &args[0], budget, span)?
        }
        NumericTask::Construct(_) => unreachable!("handled tensor construction"),
    };
    values.truncate(start);
    values.push(value);
    Ok(())
}

#[inline(never)]
fn select_tensor(
    tensor: &crate::value::NumericTensor,
    index: i64,
    span: Span,
) -> Result<Value, Diagnostic> {
    let length = tensor.shape()[0];
    let index = usize::try_from(index)
        .ok()
        .filter(|&i| i < length)
        .ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::TensorIndex,
                span,
                format!("index {index} is outside tensor axis length {length}"),
            )
        })?;
    Ok(if tensor.rank() == 1 {
        Value::Float(tensor.cells()[index])
    } else {
        source_tensor::wrap(
            tensor
                .slice_first(index)
                .expect("tensor slice shape checked during resolution"),
        )
    })
}

pub(crate) fn apply_binary_with_budget(
    operator: BinaryOperator,
    left: &Value,
    right: &Value,
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    // Reuse the bounded text kernels, independent of source-level builtin shadowing.
    let text_operator = match operator {
        BinaryOperator::Add if left.as_str().is_some() && right.as_str().is_some() => {
            Some(Builtin::TextConcat)
        }
        BinaryOperator::Multiply if left.as_str().is_some() && right.as_integer().is_some() => {
            Some(Builtin::TextRepeat)
        }
        _ => None,
    };
    if let Some(function) = text_operator {
        return numeric::evaluate_with_budget(
            function,
            &[left.clone(), right.clone()],
            budget,
            span,
        );
    }
    if left.as_tensor().is_some() && right.as_tensor().is_some() {
        if let Some(operation) = TensorCall::operator(operator) {
            return operation.evaluate(&[left.clone(), right.clone()], budget, span);
        }
    }
    if let Some(result) = crate::value::fixed_integer::binary(operator, left, right, span) {
        return result;
    }
    if let (Some(left), Some(right)) = (left.as_bigint(), right.as_bigint()) {
        return crate::bigint::binary(operator, left, right, budget, span);
    }
    if let (Some(left), Some(right)) = (left.as_str(), right.as_str()) {
        // String equality can reject different lengths without scanning. For
        // equal lengths, prepay for all bytes regardless of where they differ.
        if left.len() == right.len() {
            budget.charge(left.len().div_ceil(64) as u64, span)?;
        }
    }
    if left.as_decimal().is_some() && right.as_decimal().is_some() {
        // All decimal arithmetic is fixed-width, with at most 18 digit steps.
        // Charge a conservative work fee before invoking the exact kernel.
        budget.charge(64, span)?;
    }
    apply_binary(operator, left, right, span)
}

pub(crate) fn apply_binary(
    operator: BinaryOperator,
    left: &Value,
    right: &Value,
    span: Span,
) -> Result<Value, Diagnostic> {
    if matches!(
        operator,
        BinaryOperator::Less
            | BinaryOperator::LessEqual
            | BinaryOperator::Greater
            | BinaryOperator::GreaterEqual
    ) {
        if let (Some(left_tuple), Some(right_tuple)) = (left.as_tuple(), right.as_tuple()) {
            if left_tuple.kind() != right_tuple.kind() {
                return Err(type_mismatch(span, left.kind(), right.kind()));
            }
            let order = numeric_tuple_cmp(left_tuple, right_tuple).ok_or_else(|| {
                Diagnostic::new(
                    DiagnosticKind::TypeMismatch,
                    span,
                    "tuple ordering requires numeric elements, including within nested tuples",
                )
            })?;
            return Ok(Value::Boolean(match operator {
                BinaryOperator::Less => order.is_lt(),
                BinaryOperator::LessEqual => order.is_le(),
                BinaryOperator::Greater => order.is_gt(),
                BinaryOperator::GreaterEqual => order.is_ge(),
                _ => unreachable!("only ordering operators reach tuple comparison"),
            }));
        }
    }
    if matches!(operator, BinaryOperator::Equal | BinaryOperator::NotEqual) {
        if left.kind() != right.kind() {
            return Err(type_mismatch(span, left.kind(), right.kind()));
        }
        return Ok(Value::Boolean(if operator == BinaryOperator::Equal {
            left == right
        } else {
            left != right
        }));
    }
    if let (Some(left), Some(right)) = (left.as_decimal(), right.as_decimal()) {
        return numeric::decimals::binary(operator, left, right, span);
    }
    if left.kind() == ValueType::Float || right.kind() == ValueType::Float {
        let left = left.require_float(span)?;
        let right = right.require_float(span)?;
        return match operator {
            BinaryOperator::Add => finite(left + right, span),
            BinaryOperator::Subtract => finite(left - right, span),
            BinaryOperator::Multiply => finite(left * right, span),
            BinaryOperator::Divide => {
                if right == 0.0 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::DivisionByZero,
                        span,
                        "division by zero",
                    )
                    .with_help("the float divisor must be nonzero, including signed zero"));
                }
                finite(left / right, span)
            }
            BinaryOperator::Less => Ok(Value::Boolean(left < right)),
            BinaryOperator::LessEqual => Ok(Value::Boolean(left <= right)),
            BinaryOperator::Greater => Ok(Value::Boolean(left > right)),
            BinaryOperator::GreaterEqual => Ok(Value::Boolean(left >= right)),
            _ => Err(type_mismatch(span, ValueType::Integer, ValueType::Float)),
        };
    }
    apply_integer_binary(
        operator,
        left.require_integer(span)?,
        right.require_integer(span)?,
        span,
    )
}

fn apply_integer_binary(
    operator: BinaryOperator,
    left: i64,
    right: i64,
    span: Span,
) -> Result<Value, Diagnostic> {
    let result = match operator {
        BinaryOperator::BitAnd => return Ok(Value::Integer(left & right)),
        BinaryOperator::BitOr => return Ok(Value::Integer(left | right)),
        BinaryOperator::BitXor => return Ok(Value::Integer(left ^ right)),
        BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight | BinaryOperator::UnsignedRight => {
            if !(0..64).contains(&right) {
                return Err(Diagnostic::new(
                    DiagnosticKind::InvalidShift,
                    span,
                    "shift count must be between 0 and 63",
                ).with_help("supply an integer count from 0 through 63; shifts use a fixed 64-bit bit pattern"));
            }
            return Ok(Value::Integer(match operator {
                BinaryOperator::ShiftLeft => left.wrapping_shl(right as u32),
                BinaryOperator::ShiftRight => left >> right,
                _ => ((left as u64) >> right) as i64,
            }));
        }
        BinaryOperator::Add => left.checked_add(right),
        BinaryOperator::Subtract => left.checked_sub(right),
        BinaryOperator::Multiply => left.checked_mul(right),
        BinaryOperator::Divide | BinaryOperator::Remainder => {
            if right == 0 {
                return Err(Diagnostic::new(
                    DiagnosticKind::DivisionByZero,
                    span,
                    "division by zero",
                )
                .with_help("the divisor must evaluate to a nonzero integer"));
            }
            if operator == BinaryOperator::Divide {
                left.checked_div(right)
            } else {
                left.checked_rem(right)
            }
        }
        BinaryOperator::Less => return Ok(Value::Boolean(left < right)),
        BinaryOperator::LessEqual => return Ok(Value::Boolean(left <= right)),
        BinaryOperator::Greater => return Ok(Value::Boolean(left > right)),
        BinaryOperator::GreaterEqual => return Ok(Value::Boolean(left >= right)),
        BinaryOperator::Equal => return Ok(Value::Boolean(left == right)),
        BinaryOperator::NotEqual => return Ok(Value::Boolean(left != right)),
    };
    result.map(Value::Integer).ok_or_else(|| overflow(span))
}

/// Only the expression root has a portable resolved result shape. Match it
/// against the actual input type: a runtime-refined child must keep its own
/// precise shape, and nested expressions must not reuse a parent hint.
fn root_collection_kind(
    expression: &ResolvedExpression,
    node: usize,
    matches: impl FnOnce(&SourceType) -> bool,
) -> Option<SourceType> {
    (expression.syntax.root() == node && matches(&expression.kind)).then(|| expression.kind.clone())
}

fn array_result_kind(
    expression: &ResolvedExpression,
    node: usize,
    element: &SourceType,
    length: usize,
) -> SourceType {
    root_collection_kind(expression, node, |kind| {
        kind.as_array()
            .is_some_and(|array| array.len() == length && array.element() == element)
    })
    .unwrap_or_else(|| SourceType::array(element, length).expect("validated fixed array shape"))
}

fn list_result_kind(
    expression: &ResolvedExpression,
    node: usize,
    element: &SourceType,
) -> SourceType {
    root_collection_kind(expression, node, |kind| {
        kind.as_list().is_some_and(|list| list.element() == element)
    })
    .unwrap_or_else(|| SourceType::list(element).expect("validated dynamic list type"))
}

fn map_result_kind(
    expression: &ResolvedExpression,
    node: usize,
    key: &SourceType,
    value: &SourceType,
) -> SourceType {
    root_collection_kind(expression, node, |kind| {
        kind.as_map()
            .is_some_and(|map| map.key() == key && map.value() == value)
    })
    .unwrap_or_else(|| SourceType::map(key, value).expect("validated ordered map type"))
}

fn reserve_array_elements(
    element: &SourceType,
    count: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<Vec<Value>, Diagnostic> {
    budget.charge((count + element.node_count() + 1) as u64, span)?;
    let bytes = ArrayValue::allocation_bytes(element, count).ok_or_else(|| {
        Diagnostic::new(
            DiagnosticKind::ArrayAllocation,
            span,
            "fixed array allocation size overflow",
        )
    })?;
    budget.charge_array_allocation(bytes, span)?;
    let mut elements = Vec::new();
    elements.try_reserve_exact(count).map_err(|_| {
        Diagnostic::new(
            DiagnosticKind::ArrayAllocation,
            span,
            "could not reserve fixed array storage",
        )
    })?;
    Ok(elements)
}

/// Preserve source-order duplicate detection and budget boundaries whether
/// the backing being sorted contains complete pairs or just source offsets.
fn ordered_map_insert_position<'a>(
    key: &Value,
    length: usize,
    mut key_at: impl FnMut(usize) -> &'a Value,
    budget: &mut Budget,
    span: Span,
) -> Result<usize, Diagnostic> {
    let mut low = 0;
    let mut high = length;
    while low < high {
        let mid = low + (high - low) / 2;
        let existing = key_at(mid);
        budget.charge(key_work(key, existing), span)?;
        match key_compare(key, existing) {
            std::cmp::Ordering::Less => high = mid,
            std::cmp::Ordering::Equal => {
                return Err(Diagnostic::new(
                    DiagnosticKind::MapKey,
                    span,
                    "duplicate key in map literal",
                ));
            }
            std::cmp::Ordering::Greater => low = mid + 1,
        }
    }
    budget.charge((length - low) as u64, span)?;
    Ok(low)
}

/// The caller reserves the exact snapshot before copying. Copy only the
/// survivors and write them in final order, without a temporary old entry
/// or a second suffix move.
fn copy_snapshot_with_value<T: Clone>(
    output: &mut Vec<T>,
    original: &[T],
    index: usize,
    replace: bool,
    new: T,
) {
    let (prefix, suffix) = original.split_at(index);
    let suffix = &suffix[usize::from(replace)..];
    debug_assert!(output.is_empty());
    debug_assert!(output.capacity() > prefix.len() + suffix.len());
    output.extend_from_slice(prefix);
    output.push(new);
    output.extend_from_slice(suffix);
}

fn snapshot_array(
    array: &ArrayValue,
    budget: &mut Budget,
    span: Span,
    edit: impl FnOnce(&mut [Value]),
) -> Result<Value, Diagnostic> {
    let mut elements = reserve_array_snapshot(array, array.len(), budget, span)?;
    elements.extend_from_slice(array.elements());
    edit(&mut elements);
    Ok(Value::Array(ArrayValue::from_checked(
        array.kind().clone(),
        elements,
    )))
}

fn charge_array_snapshot(
    array: &ArrayValue,
    length: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    // Work and bytes describe the logical snapshot, regardless of whether
    // an exact identity reorder has to reserve physical storage.
    budget.charge((length + array.kind().node_count() + 1) as u64, span)?;
    let bytes = ArrayValue::allocation_bytes(array.element_type(), length).ok_or_else(|| {
        Diagnostic::new(
            DiagnosticKind::ArrayAllocation,
            span,
            "array snapshot allocation size overflow",
        )
    })?;
    budget.charge_array_allocation(bytes, span)
}

fn reserve_array_snapshot(
    array: &ArrayValue,
    length: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<Vec<Value>, Diagnostic> {
    charge_array_snapshot(array, length, budget, span)?;
    let mut elements = Vec::new();
    elements.try_reserve_exact(length).map_err(|_| {
        Diagnostic::new(
            DiagnosticKind::ArrayAllocation,
            span,
            "could not reserve new immutable array storage",
        )
    })?;
    Ok(elements)
}

// Keep the specialized BigInt branches out of the shared evaluator loop.
#[inline(never)]
fn evaluate_bigint_tuple(
    op: BigIntTupleIntrinsic,
    values: &mut Vec<Value>,
    budget: &mut Budget,
    span: Span,
    argument_span: impl Fn(usize) -> Span,
) -> Result<(), Diagnostic> {
    let start = values.len() - op.arity();
    let a = values[start].as_bigint().expect("typed bigint");
    let b = values[start + 1].as_bigint().expect("typed bigint");
    match op {
        BigIntTupleIntrinsic::DivMod | BigIntTupleIntrinsic::EuclideanDivMod => {
            let divisor_span = argument_span(1);
            let (q, r) = if op == BigIntTupleIntrinsic::EuclideanDivMod {
                crate::bigint::euclidean_divmod(a, b, budget, divisor_span)?
            } else {
                crate::bigint::divmod(a, b, budget, divisor_span)?
            };
            values.truncate(start);
            values.extend([Value::BigInt(q), Value::BigInt(r)]);
            finish_tuple(values, 2, budget, span)
        }
        BigIntTupleIntrinsic::ExtendedGcd => {
            let (g, x, y) = a.extended_gcd(b, budget, span)?;
            values.truncate(start);
            values.extend([Value::BigInt(g), Value::BigInt(x), Value::BigInt(y)]);
            finish_tuple(values, 3, budget, span)
        }
        BigIntTupleIntrinsic::Recurrence2Mod => {
            let operands =
                std::array::from_fn(|i| values[start + i].as_bigint().expect("typed bigint"));
            let (first, next) = crate::bigint::BigInt::recurrence2_mod(
                operands,
                budget,
                span,
                std::array::from_fn(argument_span),
            )?;
            values.truncate(start);
            values.extend([Value::BigInt(first), Value::BigInt(next)]);
            finish_tuple(values, 2, budget, span)
        }
        BigIntTupleIntrinsic::LogSplit => {
            let (exponent, power) = crate::bigint::BigInt::log_split(
                a,
                b,
                budget,
                span,
                [argument_span(0), argument_span(1)],
            )?;
            values.truncate(start);
            values.extend([Value::BigInt(exponent), Value::BigInt(power)]);
            finish_tuple(values, 2, budget, span)
        }
        BigIntTupleIntrinsic::BestRatio => {
            let (numerator, denominator) = crate::bigint::BigInt::best_ratio(
                a,
                b,
                values[start + 2].as_bigint().expect("typed bigint"),
                budget,
                span,
                [argument_span(1), argument_span(2)],
            )?;
            values.truncate(start);
            values.extend([Value::BigInt(numerator), Value::BigInt(denominator)]);
            finish_tuple(values, 2, budget, span)
        }
        BigIntTupleIntrinsic::ReconstructRatio => {
            let (numerator, denominator) = crate::bigint::BigInt::reconstruct_ratio(
                a,
                b,
                values[start + 2].as_bigint().expect("typed bigint"),
                values[start + 3].as_bigint().expect("typed bigint"),
                budget,
                span,
                [argument_span(1), argument_span(2), argument_span(3)],
            )?;
            values.truncate(start);
            values.extend([Value::BigInt(numerator), Value::BigInt(denominator)]);
            finish_tuple(values, 2, budget, span)
        }
        BigIntTupleIntrinsic::GeometricMod => {
            let (power, series) = a.geometric_mod(
                b,
                values[start + 2].as_bigint().expect("typed bigint"),
                budget,
                span,
                [argument_span(0), argument_span(1), argument_span(2)],
            )?;
            values.truncate(start);
            values.extend([Value::BigInt(power), Value::BigInt(series)]);
            finish_tuple(values, 2, budget, span)
        }
        BigIntTupleIntrinsic::LinearCongruence => {
            let (solution, period) = a.solve_linear_congruence(
                b,
                values[start + 2].as_bigint().expect("typed bigint"),
                budget,
                span,
                argument_span(2),
            )?;
            values.truncate(start);
            values.extend([Value::BigInt(solution), Value::BigInt(period)]);
            finish_tuple(values, 2, budget, span)
        }
        BigIntTupleIntrinsic::Crt => {
            let (solution, period) = crate::bigint::BigInt::merge_congruences(
                a,
                b,
                values[start + 2].as_bigint().expect("typed bigint"),
                values[start + 3].as_bigint().expect("typed bigint"),
                budget,
                span,
            )?;
            values.truncate(start);
            values.extend([Value::BigInt(solution), Value::BigInt(period)]);
            finish_tuple(values, 2, budget, span)
        }
    }
}

fn finish_tuple(
    values: &mut Vec<Value>,
    count: usize,
    budget: &mut Budget,
    span: Span,
) -> Result<(), Diagnostic> {
    let start = values.len() - count;
    let mut elements = reserve_tuple(&values[start..], budget, span)?;
    elements.extend(values.drain(start..));
    values.push(checked_tuple(elements, span)?);
    Ok(())
}

pub(crate) fn make_tuple<const N: usize>(
    values: [Value; N],
    budget: &mut Budget,
    span: Span,
) -> Result<Value, Diagnostic> {
    let mut elements = reserve_tuple(&values, budget, span)?;
    elements.extend(values);
    checked_tuple(elements, span)
}

fn reserve_tuple(
    values: &[Value],
    budget: &mut Budget,
    span: Span,
) -> Result<Vec<Value>, Diagnostic> {
    reserve_tuple_for_nodes(
        values.iter().map(|value| value.kind().node_count()),
        budget,
        span,
    )
}

pub(crate) fn reserve_tuple_for_nodes(
    element_type_nodes: impl ExactSizeIterator<Item = usize>,
    budget: &mut Budget,
    span: Span,
) -> Result<Vec<Value>, Diagnostic> {
    let count = element_type_nodes.len();
    budget.charge(count as u64, span)?;
    let bytes = TupleValue::allocation_bytes_for_nodes(element_type_nodes).ok_or_else(|| {
        Diagnostic::new(
            DiagnosticKind::TupleAllocation,
            span,
            "tuple allocation size overflow",
        )
    })?;
    budget.charge_tuple_allocation(bytes, span)?;
    let mut elements = Vec::new();
    elements.try_reserve_exact(count).map_err(|_| {
        Diagnostic::new(
            DiagnosticKind::TupleAllocation,
            span,
            "could not reserve tuple storage",
        )
    })?;
    Ok(elements)
}

pub(crate) fn checked_tuple(elements: Vec<Value>, span: Span) -> Result<Value, Diagnostic> {
    TupleValue::new(elements)
        .map(Value::Tuple)
        .ok_or_else(|| Diagnostic::new(DiagnosticKind::TupleLimit, span, "invalid tuple shape"))
}

fn overflow(span: Span) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::ArithmeticOverflow,
        span,
        "integer arithmetic overflow",
    )
    .with_help("each result must fit in a signed 64-bit integer")
}

pub(crate) fn finite(value: f64, span: Span) -> Result<Value, Diagnostic> {
    finite_number(value, span).map(Value::Float)
}

/// Compare numeric tuples from left to right without constructing new values.
/// The resolver checks all leaf types; the finite-float invariant excludes NaN.
/// Tuple nesting is bounded by the source type limit (32).
fn numeric_tuple_cmp(left: &TupleValue, right: &TupleValue) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    for (a, b) in left.elements().iter().zip(right.elements()) {
        let order = match (a, b) {
            (Value::Integer(a), Value::Integer(b)) => a.cmp(b),
            (Value::FixedInteger(_), Value::FixedInteger(_))
            | (Value::WideFixedInteger(_), Value::WideFixedInteger(_)) => {
                crate::value::fixed_integer::compare(a, b)?
            }
            (Value::Float(a), Value::Float(b)) => a.get().partial_cmp(&b.get())?,
            (Value::BigInt(a), Value::BigInt(b)) => a.cmp(b),
            (Value::Decimal(a), Value::Decimal(b)) => a.cmp(b),
            (Value::Tuple(a), Value::Tuple(b)) => numeric_tuple_cmp(a, b)?,
            _ => return None,
        };
        if order != Ordering::Equal {
            return Some(order);
        }
    }
    Some(left.len().cmp(&right.len()))
}

#[cfg(test)]
mod workspace_retirement_tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn literal_cache_distinguishes_colliding_sources_and_keeps_old_snapshots() {
        let sources: Vec<_> = (0..=LITERAL_CACHE_SLOTS)
            .map(|index| format!("literal {index}"))
            .collect();
        let mut by_slot = [None; LITERAL_CACHE_SLOTS];
        let (first, second) = sources
            .iter()
            .find_map(|source| {
                let slot = LiteralCache::index(source);
                by_slot[slot].replace(source).map(|first| (first, source))
            })
            .expect("one more source than cache slots must collide");
        let mut cache = LiteralCache::default();
        let before = cache.intern(first);
        assert!(Arc::ptr_eq(&before, &cache.intern(first)));
        let other = cache.intern(second);
        assert_eq!(other.as_ref(), second);
        assert_eq!(before.as_ref(), first);
        let rebuilt = cache.intern(first);
        assert!(!Arc::ptr_eq(&before, &rebuilt));
        assert_eq!(before, rebuilt);
        assert!(!Arc::ptr_eq(
            &before,
            &LiteralCache::default().intern(first)
        ));
    }

    #[test]
    fn large_literals_bypass_cache_to_bound_retained_payload() {
        let text = "é".repeat(MAX_CACHED_LITERAL_BYTES / 2 + 1);
        let mut cache = LiteralCache::default();
        let first = cache.intern(&text);
        let second = cache.intern(&text);
        assert_eq!(first, second);
        assert!(!Arc::ptr_eq(&first, &second));
        assert!(cache.entries.iter().all(Option::is_none));
    }

    #[test]
    fn argument_transfer_moves_only_the_suffix_and_keeps_caller_storage() {
        let mut workspace = Workspace::default();
        let outside: Arc<str> = Arc::from("an operand from the parent expression");
        let inside: Arc<str> = Arc::from("an owned call argument");
        let weak = Arc::downgrade(&inside);
        workspace.accept(Value::String(outside.clone()));
        workspace.accept(Value::String(inside));
        workspace.accept(Value::Integer(7));
        let buffer = workspace.values.as_ptr();
        let mut environment = [Value::Unit, Value::Unit, Value::Unit];
        let mut supplied = [false; 3];

        workspace.transfer_call_arguments(0, &[], &mut environment, &mut supplied);
        assert_eq!(workspace.values.len(), 3);
        assert_eq!(supplied, [false; 3]);
        workspace.transfer_call_arguments(2, &[2, 0], &mut environment, &mut supplied);
        assert_eq!(workspace.values.as_ptr(), buffer);
        assert_eq!(workspace.values.as_slice(), &[Value::String(outside)]);
        assert_eq!(supplied, [true, false, true]);
        assert_eq!(environment[0], Value::Integer(7));
        assert_eq!(environment[1], Value::Unit);
        assert_eq!(weak.strong_count(), 1);
        environment[2] = Value::Unit;
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn wide_input_literal_suspends_with_only_a_bounded_number_of_tasks() {
        let rest = std::iter::repeat(r#""later""#)
            .take(512)
            .collect::<Vec<_>>()
            .join(", ");
        let program =
            crate::compile(&format!("bind values = [list: read_line(), {rest}];")).unwrap();
        let resolver::ResolvedStatement::Store { value, .. } = &program.statements[0].kind else {
            panic!("expected parsed binding");
        };
        let mut workspace = Workspace::default();
        workspace.start(value);
        assert!(matches!(
            workspace
                .resume(value, &[], &mut Budget::new(100), None)
                .unwrap(),
            Evaluation::Io { .. }
        ));
        assert_eq!(workspace.tasks.len(), 2, "only finish and sibling cursor");
        assert!(workspace.tasks.capacity() <= 8);
    }

    #[test]
    fn collection_root_kinds_share_only_matching_resolved_layouts() {
        let program = crate::compile(
            r#"bind a = [array: 1, 2]; bind l = [list: 1]; bind m = [map: 1: "x"];"#,
        )
        .unwrap();
        let expression = |index: usize| match &program.statements[index].kind {
            resolver::ResolvedStatement::Store { value, .. } => value,
            _ => panic!("expected a resolved binding"),
        };
        let (array, list, map) = (expression(0), expression(1), expression(2));
        let integer = SourceType::from(ValueType::Integer);
        let string = SourceType::from(ValueType::String);
        let replacement = SourceType::from(ValueType::Boolean);

        let shared = array_result_kind(array, array.syntax.root(), &integer, 2);
        assert!(std::ptr::eq(
            shared.as_array().unwrap(),
            array.kind.as_array().unwrap(),
        ));
        let resized = array_result_kind(array, array.syntax.root(), &integer, 3);
        assert_eq!(resized.as_array().unwrap().len(), 3);
        let rerooted = array_result_kind(array, array.syntax.root() ^ 1, &integer, 2);
        assert_eq!(rerooted, shared);
        assert!(!std::ptr::eq(
            rerooted.as_array().unwrap(),
            shared.as_array().unwrap(),
        ));

        let shared = list_result_kind(list, list.syntax.root(), &integer);
        assert!(std::ptr::eq(
            shared.as_list().unwrap(),
            list.kind.as_list().unwrap(),
        ));
        let retyped = list_result_kind(list, list.syntax.root(), &replacement);
        assert_eq!(retyped.as_list().unwrap().element(), &replacement);

        let shared = map_result_kind(map, map.syntax.root(), &integer, &string);
        assert!(std::ptr::eq(
            shared.as_map().unwrap(),
            map.kind.as_map().unwrap(),
        ));
        let retyped = map_result_kind(map, map.syntax.root(), &integer, &replacement);
        assert_eq!(retyped.as_map().unwrap().value(), &replacement);
    }

    #[test]
    fn retired_workspace_drops_large_map_order_scratch() {
        let mut workspace = Workspace::default();
        workspace.map_order.reserve_exact(32);
        workspace.map_order.extend(0..32);
        let small = workspace.map_order.capacity();
        workspace.retire_for_reuse(128);
        assert!(workspace.map_order.is_empty());
        assert_eq!(workspace.map_order.capacity(), small);
        workspace.map_order.reserve_exact(256);
        workspace.map_order.extend(0..256);
        workspace.retire_for_reuse(128);
        assert!(workspace.map_order.is_empty());
        assert_eq!(workspace.map_order.capacity(), 0);
    }

    #[test]
    fn retirement_drops_values_and_only_keeps_buffers_within_the_cap() {
        let mut workspace = Workspace::default();
        workspace.tasks.reserve_exact(256);
        workspace.values.reserve_exact(8);
        let text: Arc<str> = Arc::from("temporary owned only by the evaluator");
        let weak = Arc::downgrade(&text);
        workspace.values.push(Value::String(text));
        let small = workspace.values.capacity();
        workspace.retire_for_reuse(128);
        assert!(weak.upgrade().is_none());
        assert_eq!(workspace.tasks.capacity(), 0);
        assert_eq!(workspace.values.capacity(), small);
        assert!(workspace.values.is_empty());

        workspace.values.reserve_exact(256);
        workspace.tasks.reserve_exact(8);
        workspace.tasks.push(Task::Visit(0));
        let small = workspace.tasks.capacity();
        workspace.retire_for_reuse(128);
        assert_eq!(workspace.values.capacity(), 0);
        assert_eq!(workspace.tasks.capacity(), small);
        assert!(workspace.tasks.is_empty());
    }
}
