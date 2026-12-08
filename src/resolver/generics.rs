//! Scoped generic signatures, call-site inference and bounded instantiation.
use super::*;
use crate::{
    ast::{GenericParameter, TypeAnnotation},
    types::{BuiltinVariant, DefinitionId, TypeConstraint, TypeKind, TypeParameter},
};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::Arc,
};

const MAX_INSTANCES: usize = 256;
const MAX_EXPANDED_SOURCE_BYTES: usize = 4 * 1024 * 1024;
const MAX_EXPANDED_PLAN_NODES: usize = 250_000;

fn definition(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::GenericDefinition, span, message)
}

pub(super) fn arguments(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::GenericArguments, span, message)
        .with_help("supply matching arguments or specify the types with name::<type>(...)")
}

fn limit(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::GenericLimit, span, message)
}

pub(super) fn declare(
    declaration: usize,
    parameters: &[GenericParameter],
    registry: &mut TypeRegistryBuilder,
    span: Span,
) -> Result<Vec<SourceType>, Diagnostic> {
    if parameters.len() > crate::parser::MAX_TYPE_PARAMETERS {
        return Err(limit(
            span,
            "a function can declare at most 64 type parameters",
        ));
    }
    let mut names = HashMap::new();
    let binder = DefinitionId {
        module: u32::MAX - 1,
        declaration: declaration as u32,
    };
    parameters
        .iter()
        .enumerate()
        .map(|(index, parameter)| {
            if let Some(previous) = names.insert(&parameter.name, parameter.span) {
                return Err(definition(
                    parameter.span,
                    format!("duplicate type parameter {:?}", parameter.name),
                )
                .with_related(previous, "the first declaration is here"));
            }
            if crate::parser::reserved_type_parameter_name(&parameter.name) {
                return Err(definition(
                    parameter.span,
                    format!("{:?} is reserved as a type name", parameter.name),
                ));
            }
            let id = registry
                .intern(TypeKind::Parameter {
                    binder,
                    index: index as u32,
                })
                .map_err(|e| type_info::failure(e, parameter.span))?;
            Ok(SourceType::Parameter(Arc::new(TypeParameter {
                id: Some(id),
                index,
                name: parameter.name.as_str().into(),
                constraint: parameter.constraint,
            })))
        })
        .collect()
}

pub(super) fn resolve_type(
    layouts: &nominal::Layouts,
    kind: &SourceType,
    bindings: &[SourceType],
    registry: &mut TypeRegistryBuilder,
    span: Span,
) -> Result<SourceType, Diagnostic> {
    let kind = nominal::resolve_type(layouts, kind, span)?;
    if kind.has_parameter() {
        substitute(&kind, bindings, registry, span)
    } else {
        Ok(kind)
    }
}

pub(super) fn substitute(
    kind: &SourceType,
    bindings: &[SourceType],
    registry: &mut TypeRegistryBuilder,
    span: Span,
) -> Result<SourceType, Diagnostic> {
    substitute_from(kind, |index| bindings.get(index).cloned(), registry, span)
}

fn substitute_from(
    kind: &SourceType,
    mut binding: impl FnMut(usize) -> Option<SourceType>,
    registry: &mut TypeRegistryBuilder,
    span: Span,
) -> Result<SourceType, Diagnostic> {
    kind.map_parameters(
        &mut |p| {
            binding(p.index)
                .ok_or_else(|| definition(span, format!("unknown type parameter {:?}", p.name)))
        },
        &mut |family, first, second| resolve_builtin_variant(family, first, second, registry, span),
        &|| limit(span, "substituted type exceeds the composite type limits"),
    )
}

pub(super) fn resolve_builtin_variant(
    family: BuiltinVariant,
    first: SourceType,
    second: Option<SourceType>,
    registry: &mut TypeRegistryBuilder,
    span: Span,
) -> Result<SourceType, Diagnostic> {
    let error = || {
        limit(
            span,
            "option or result application exceeds composite type or spelling limits",
        )
    };
    let types = std::iter::once(&first).chain(second.iter());
    if types.clone().map(SourceType::display_bytes).sum::<usize>() > 4096 {
        return Err(error());
    }
    let arguments = types
        .map(|kind| {
            require_value(kind, span)?;
            kind.intern(registry)
                .map_err(|e| type_info::failure(e, span))
        })
        .collect::<Result<_, Diagnostic>>()?;
    let name = if let Some(second) = &second {
        format!("{}<{first}, {second}>", family.name())
    } else {
        format!("{}<{first}>", family.name())
    };
    if name.len() > 4096 {
        return Err(error());
    }
    let id = registry
        .intern(TypeKind::Applied {
            constructor: family.definition(),
            arguments,
        })
        .map_err(|e| type_info::failure(e, span))?;
    SourceType::variant(id, span, name.into(), family.cases(first, second)).ok_or_else(error)
}

pub(super) struct Inference<'a> {
    function: &'a FunctionInfo,
    inferred: Vec<Option<(SourceType, Span)>>,
    explicit: bool,
}

impl<'a> Inference<'a> {
    pub(super) fn new(
        function: &'a FunctionInfo,
        explicit: &[TypeAnnotation],
        resolve_annotation: impl FnMut(&TypeAnnotation) -> Result<SourceType, Diagnostic>,
        span: Span,
    ) -> Result<Self, Diagnostic> {
        if !explicit.is_empty() && explicit.len() != function.type_parameters.len() {
            return Err(arguments(
                span,
                format!(
                    "{:?} expects {} type arguments, found {}",
                    function.name,
                    function.type_parameters.len(),
                    explicit.len()
                ),
            )
            .with_related(function.span, "the function is declared here"));
        }
        let inferred = if explicit.is_empty() {
            vec![None; function.type_parameters.len()]
        } else {
            explicit
                .iter()
                .map(resolve_annotation)
                .zip(explicit)
                .map(|(kind, annotation)| kind.map(|kind| Some((kind, annotation.span))))
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(Self {
            function,
            inferred,
            explicit: !explicit.is_empty(),
        })
    }

    pub(super) fn infer_argument(
        &mut self,
        parameter: &ParameterInfo,
        kind: &SourceType,
        span: Span,
    ) -> Result<(), Diagnostic> {
        if self.explicit {
            return Ok(());
        }
        self.unify(&parameter.kind, kind, span, false)
            .map_err(|e| e.with_related(parameter.span, "the parameter is declared here"))
    }

    // Only variables in the callee's template are solved. A caller's type
    // parameter is a rigid type, even for a recursive call to the same binder.
    fn unify(
        &mut self,
        template: &SourceType,
        actual: &SourceType,
        span: Span,
        from_context: bool,
    ) -> Result<(), Diagnostic> {
        if !template.has_parameter() {
            return Ok(());
        }
        match (template, actual) {
            (SourceType::Parameter(p), _) => {
                let binding = &mut self.inferred[p.index];
                if let Some((first, first_span)) = binding {
                    if first != actual && !from_context {
                        return Err(arguments(
                            span,
                            format!(
                                "conflicting types for {}: inferred {first}, found {actual}",
                                p.name
                            ),
                        )
                        .with_related(*first_span, "the earlier inference is here"));
                    }
                } else {
                    *binding = Some((actual.clone(), span));
                }
            }
            (SourceType::Tuple(pattern), SourceType::Tuple(value))
                if pattern.elements().len() == value.elements().len() =>
            {
                for (pattern, actual) in pattern.elements().iter().zip(value.elements()) {
                    self.unify(pattern, actual, span, from_context)?;
                }
            }
            (SourceType::Array(pattern), SourceType::Array(value))
                if pattern.len() == value.len() =>
            {
                self.unify(pattern.element(), value.element(), span, from_context)?;
            }
            (SourceType::List(pattern), SourceType::List(value)) => {
                self.unify(pattern.element(), value.element(), span, from_context)?;
            }
            (SourceType::Map(pattern), SourceType::Map(value))
                if pattern.key().has_parameter() || pattern.key() == value.key() =>
            {
                self.unify(pattern.key(), value.key(), span, from_context)?;
                self.unify(pattern.value(), value.value(), span, from_context)?;
            }
            (SourceType::Variant(pattern), SourceType::Variant(actual_variant)) => {
                if let (Some((family, first, second)), Some((other, actual_first, actual_second))) = (
                    pattern.builtin_arguments(),
                    actual_variant.builtin_arguments(),
                ) {
                    if family == other {
                        self.unify(first, actual_first, span, from_context)?;
                        if let Some((second, actual_second)) = second.zip(actual_second) {
                            self.unify(second, actual_second, span, from_context)?;
                        }
                        return Ok(());
                    }
                }
                if !from_context {
                    return Err(arguments(
                        span,
                        format!(
                            "cannot infer type arguments by matching {actual} against {template}"
                        ),
                    ));
                }
            }
            _ if from_context => {}
            _ => {
                return Err(arguments(
                    span,
                    format!("cannot infer type arguments by matching {actual} against {template}"),
                ))
            }
        }
        Ok(())
    }

    fn apply_context(
        &mut self,
        expected: Option<&SourceType>,
        span: Span,
    ) -> Result<(), Diagnostic> {
        if let Some(expected) = expected.filter(|_| !self.explicit) {
            self.unify(&self.function.result, expected, span, true)?;
        }
        Ok(())
    }

    /// Keep each supported contextual binding independently. A missing
    /// argument type prevents substitution only where that type appears.
    fn contextual_bindings(
        mut self,
        expected: Option<&SourceType>,
        span: Span,
    ) -> Result<Vec<Option<SourceType>>, Diagnostic> {
        self.apply_context(expected, span)?;
        Ok(self
            .function
            .type_parameters
            .iter()
            .zip(self.inferred)
            .map(|(parameter, binding)| {
                binding.and_then(|(kind, span)| checked_binding(parameter, kind, span).ok())
            })
            .collect())
    }

    pub(super) fn finish(
        mut self,
        expected: Option<&SourceType>,
        span: Span,
    ) -> Result<Vec<SourceType>, Diagnostic> {
        self.apply_context(expected, span)?;
        self.function
            .type_parameters
            .iter()
            .zip(self.inferred)
            .map(|(parameter, inferred)| {
                let (kind, argument_span) = inferred.ok_or_else(|| {
                    arguments(
                        span,
                        format!("cannot infer type parameter {}", parameter.name),
                    )
                    .with_related(parameter.span, "the type parameter is declared here")
                })?;
                checked_binding(parameter, kind, argument_span)
            })
            .collect()
    }
}

fn checked_binding(
    parameter: &GenericParameter,
    kind: SourceType,
    span: Span,
) -> Result<SourceType, Diagnostic> {
    let allowed = match parameter.constraint {
        Some(TypeConstraint::Numeric) => kind.is_numeric(),
        Some(TypeConstraint::Comparable) => kind.is_ordered(),
        Some(TypeConstraint::Integral) => kind.is_integral(),
        Some(TypeConstraint::Bitwise) => kind.is_bitwise(),
        Some(TypeConstraint::MapKey) => kind.is_map_key(),
        None => kind != ValueType::Unit,
    };
    if allowed {
        return Ok(kind);
    }
    let requirement = parameter.constraint.map_or_else(
        || "a non-unit value type".into(),
        |constraint| constraint.to_string(),
    );
    Err(arguments(
        span,
        format!(
            "type argument {} requires {requirement}, found {kind}",
            parameter.name
        ),
    )
    .with_related(parameter.span, "the type parameter is declared here"))
}

pub(super) struct Instance {
    pub(super) declaration: usize,
    pub(super) bindings: Vec<SourceType>,
    pub(super) span: Span,
}

pub(super) struct Instances {
    source_count: usize,
    ids: HashMap<(usize, Vec<TypeId>), usize>,
    pending: VecDeque<Instance>,
    source_bytes_left: usize,
    plan_nodes_left: usize,
}

impl Instances {
    pub(super) fn new(source_count: usize) -> Self {
        Self {
            source_count,
            ids: HashMap::new(),
            pending: VecDeque::new(),
            source_bytes_left: MAX_EXPANDED_SOURCE_BYTES,
            plan_nodes_left: MAX_EXPANDED_PLAN_NODES,
        }
    }

    pub(super) fn next(&mut self) -> Option<Instance> {
        self.pending.pop_front()
    }

    pub(super) fn request(
        &mut self,
        declaration: usize,
        function: &FunctionInfo,
        bindings: Vec<SourceType>,
        registry: &mut TypeRegistryBuilder,
        span: Span,
    ) -> Result<usize, Diagnostic> {
        let key = (
            declaration,
            bindings
                .iter()
                .map(|t| t.intern(registry).map_err(|e| type_info::failure(e, span)))
                .collect::<Result<Vec<_>, _>>()?,
        );
        if let Some(id) = self.ids.get(&key) {
            return Ok(*id);
        }
        if self.ids.len() >= MAX_INSTANCES {
            return Err(
                limit(span, "program exceeds 256 distinct generic specializations").with_related(
                    function.span,
                    "this generic function would require another specialization",
                ),
            );
        }
        let id = self.source_count + self.ids.len();
        self.ids.insert(key, id);
        self.pending.push_back(Instance {
            declaration,
            bindings,
            span,
        });
        Ok(id)
    }

    pub(super) fn charge(
        &mut self,
        function: &FunctionInfo,
        template: &ResolvedFunction,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let expanded_source = function.span.end.saturating_sub(function.span.start);
        self.source_bytes_left = self
            .source_bytes_left
            .checked_sub(expanded_source)
            .ok_or_else(|| {
                limit(
                    span,
                    "generic specializations exceed the 4 MiB expansion limit",
                )
            })?;
        let expressions = template
            .defaults
            .iter()
            .flatten()
            .chain(template.contracts.iter().map(|c| &c.expression))
            .chain(
                template
                    .statements
                    .iter()
                    .flat_map(type_info::operation_expressions),
            );
        let plan_nodes = expressions.fold(
            template.slots.saturating_add(template.statements.len()),
            |nodes, e| nodes.saturating_add(e.syntax.nodes().len()),
        );
        self.plan_nodes_left = self
            .plan_nodes_left
            .checked_sub(plan_nodes)
            .ok_or_else(|| {
                limit(
                    span,
                    "generic specializations exceed 250000 expanded plan nodes",
                )
            })?;
        Ok(())
    }
}

pub(super) fn abstract_call_signature(
    function: &FunctionInfo,
    bindings: &[SourceType],
    result: &SourceType,
    registry: &mut TypeRegistryBuilder,
    span: Span,
) -> Result<TypeId, Diagnostic> {
    use crate::types::FunctionEffect;

    let parameters = function
        .parameters
        .iter()
        .map(|p| {
            substitute(&p.kind, bindings, registry, span)?
                .intern(registry)
                .map_err(|e| type_info::failure(e, span))
        })
        .collect::<Result<_, _>>()?;
    let result = result
        .intern(registry)
        .map_err(|e| type_info::failure(e, span))?;
    registry
        .intern(TypeKind::Function {
            parameters,
            result,
            effect: if function.pure {
                FunctionEffect::Pure
            } else {
                FunctionEffect::Impure
            },
        })
        .map_err(|e| type_info::failure(e, span))
}

pub(super) fn operation(
    parameter: &TypeParameter,
    constraint: TypeConstraint,
    span: Span,
) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::TypeMismatch,
        span,
        format!("operation requires {constraint}, found {}", parameter.name),
    )
    .with_help(format!(
        "declare {}: {constraint} to use this operation",
        parameter.name
    ))
}

fn call_needs_inference(node: &crate::ast::ExpressionNode, resolver: &Resolver<'_>) -> bool {
    let ExpressionKind::UserCall {
        name,
        type_arguments: None,
        ..
    } = &node.kind
    else {
        return false;
    };
    resolver
        .names
        .get(name)
        .is_some_and(|&id| !resolver.functions[id].type_parameters.is_empty())
}

pub(super) fn needs_result_inference(syntax: &Expression, resolver: &Resolver<'_>) -> bool {
    let mut pending = vec![syntax.root()];
    while let Some(index) = pending.pop() {
        let node = &syntax.nodes()[index];
        match &node.kind {
            ExpressionKind::Group { expression } => pending.push(*expression),
            ExpressionKind::Conditional {
                branches,
                otherwise,
            } => {
                pending.extend(branches.iter().map(|branch| branch.result));
                pending.push(*otherwise);
            }
            _ if call_needs_inference(node, resolver) => return true,
            _ => {}
        }
    }
    false
}

/// A constructor or callee can supply the result type of a nested generic
/// call before the ordinary bottom-up pass checks its arguments.
pub(super) fn call_expectations(
    syntax: &Expression,
    expected: Option<&SourceType>,
    resolver: &mut Resolver<'_>,
) -> Result<BTreeMap<usize, SourceType>, Diagnostic> {
    let mut calls = BTreeMap::new();
    if !syntax
        .nodes()
        .iter()
        .any(|node| call_needs_inference(node, resolver))
    {
        return Ok(calls);
    }
    let mut pending = Vec::new();
    let mut facts = Vec::with_capacity(syntax.nodes().len());
    for (index, node) in syntax.nodes().iter().enumerate() {
        facts.push(expression_type_fact(syntax, &node.kind, &facts, resolver));
        match &node.kind {
            ExpressionKind::Conditional { branches, .. } => {
                pending.extend(
                    branches
                        .iter()
                        .map(|branch| (branch.condition, ValueType::Boolean.into())),
                );
                if let Some(kind) = &facts[index] {
                    pending.push((index, kind.clone()));
                }
            }
            ExpressionKind::Array { elements, .. } | ExpressionKind::List { elements, .. } => {
                if let Some(element) = shared_type(elements.iter().map(|&i| facts[i].as_ref())) {
                    pending.extend(elements.iter().map(|&i| (i, element.clone())));
                }
            }
            ExpressionKind::Map { entries, .. } => {
                // Keys and values are independent lanes. A known concrete
                // value type may guide siblings even without a known key.
                for lane in [MapLane::Key, MapLane::Value] {
                    let indices = entries.iter().map(|&entry| lane.index(entry));
                    if let Some(kind) = shared_type(indices.clone().map(|i| facts[i].as_ref())) {
                        pending.extend(indices.map(|i| (i, kind.clone())));
                    }
                }
            }
            ExpressionKind::Binary {
                left,
                right,
                operator,
                ..
            } => {
                let (left_hint, right_hint) = binary_operand_expectations(
                    *operator,
                    facts[*left].as_ref(),
                    facts[*right].as_ref(),
                    None,
                );
                if let Some(kind) = left_hint {
                    pending.push((*left, kind));
                }
                if let Some(kind) = right_hint {
                    pending.push((*right, kind));
                }
            }
            ExpressionKind::Not { operand, .. } => {
                pending.push((*operand, ValueType::Boolean.into()));
            }
            ExpressionKind::Logical { left, right, .. } => {
                pending.push((*left, ValueType::Boolean.into()));
                pending.push((*right, ValueType::Boolean.into()));
            }
            // Every supported subscript requires an integer. Tuple access
            // still separately requires a *source literal*, not just its type.
            ExpressionKind::Index { index, .. } => {
                pending.push((*index, ValueType::Integer.into()));
            }
            // Unlike lists, fixed arrays, and maps, these literal kinds
            // supply their element type without a surrounding annotation.
            ExpressionKind::Vector { elements } | ExpressionKind::Tensor { elements, .. } => {
                pending.extend(
                    elements
                        .iter()
                        .map(|&element| (element, ValueType::Float.into())),
                );
            }
            ExpressionKind::Integers { elements } => {
                pending.extend(
                    elements
                        .iter()
                        .map(|&element| (element, ValueType::Integer.into())),
                );
            }
            ExpressionKind::Record { name, fields, .. } => {
                let Some(record) = resolver.layouts.get(name).and_then(SourceType::as_record)
                else {
                    continue;
                };
                for field in fields {
                    let (name, _) = field.label.as_ref().expect("record fields have names");
                    if let Some((_, kind)) = record.fields().iter().find(|(field, _)| field == name)
                    {
                        pending.push((field.expression, kind.clone()));
                    }
                }
            }
            ExpressionKind::Variant(constructor) => {
                let Some(payload) = constructor.payload else {
                    continue;
                };
                let kind = resolver.variant_constructor_type(constructor)?;
                let variant = kind.as_variant().expect("variant constructor type");
                if let Some((_, Some(kind))) = variant
                    .cases()
                    .iter()
                    .find(|(case, _)| case == &constructor.tag)
                {
                    pending.push((payload, kind.clone()));
                }
            }
            ExpressionKind::UserCall { .. } => {
                pending.extend(parameter_expectations(
                    syntax, index, None, &facts, resolver,
                ));
            }
            _ => {}
        }
    }
    if let Some(kind) = expected {
        pending.push((syntax.root(), kind.clone()));
    }
    // An outer expectation and the local peer facts can both reach the
    // same subtree. Keep the first (outer contexts are queued last) and
    // do not revisit a nested chain for every ancestor.
    let mut propagated = vec![false; syntax.nodes().len()];
    while let Some((index, kind)) = pending.pop() {
        if std::mem::replace(&mut propagated[index], true) {
            continue;
        }
        match (&syntax.nodes()[index].kind, &kind) {
            (ExpressionKind::UserCall { .. }, _) => {
                pending.extend(parameter_expectations(
                    syntax,
                    index,
                    Some(&kind),
                    &facts,
                    resolver,
                ));
                calls.insert(index, kind);
            }
            (ExpressionKind::Group { expression }, _) => pending.push((*expression, kind)),
            (ExpressionKind::Negate { operand, .. }, _) if kind.is_numeric() => {
                pending.push((*operand, kind));
            }
            (ExpressionKind::BitNot { operand, .. }, _) if kind.is_bitwise() => {
                pending.push((*operand, kind));
            }
            (
                ExpressionKind::Binary {
                    left,
                    right,
                    operator,
                    ..
                },
                _,
            ) => {
                let (left_hint, right_hint) = binary_operand_expectations(
                    *operator,
                    facts[*left].as_ref(),
                    facts[*right].as_ref(),
                    Some(&kind),
                );
                if let Some(kind) = left_hint {
                    pending.push((*left, kind));
                }
                if let Some(kind) = right_hint {
                    pending.push((*right, kind));
                }
            }
            (
                ExpressionKind::Conditional {
                    branches,
                    otherwise,
                },
                _,
            ) => {
                pending.extend(branches.iter().map(|b| (b.result, kind.clone())));
                pending.push((*otherwise, kind));
            }
            (ExpressionKind::Tuple { elements }, SourceType::Tuple(tuple))
                if elements.len() == tuple.elements().len() =>
            {
                pending.extend(
                    elements
                        .iter()
                        .copied()
                        .zip(tuple.elements().iter().cloned()),
                );
            }
            (ExpressionKind::List { elements, .. }, SourceType::List(list)) => {
                pending.extend(elements.iter().map(|&i| (i, list.element().clone())));
            }
            (ExpressionKind::Array { elements, .. }, SourceType::Array(array))
                if elements.len() == array.len() =>
            {
                pending.extend(elements.iter().map(|&i| (i, array.element().clone())));
            }
            (ExpressionKind::Map { entries, .. }, SourceType::Map(map)) => {
                for &(key, value) in entries {
                    pending.push((key, map.key().clone()));
                    pending.push((value, map.value().clone()));
                }
            }
            _ => {}
        }
    }
    Ok(calls)
}

// Use explicit type arguments or contextual result bindings to guide
// nested calls. The ordinary call pass still checks all argument types
// and constraints, including disagreements with context.
fn parameter_expectations(
    syntax: &Expression,
    index: usize,
    expected: Option<&SourceType>,
    facts: &[Option<SourceType>],
    resolver: &mut Resolver<'_>,
) -> Vec<(usize, SourceType)> {
    let ExpressionKind::UserCall {
        name,
        arguments,
        type_arguments,
        function_span,
    } = &syntax.nodes()[index].kind
    else {
        return Vec::new();
    };
    let Some(&id) = resolver.names.get(name) else {
        // Match normal call resolution: the intrinsic only exists here
        // when no source declaration shadows its name.
        if type_arguments.is_some() || arguments.iter().any(|arg| arg.label.is_some()) {
            return Vec::new();
        }
        let arity = arguments.len();
        let exact = if let Some(input) = crate::input::IoBuiltin::from_name(name) {
            (input.arity() == arity).then_some(ValueType::String)
        } else if let Some(operation) = BigIntTupleIntrinsic::named(name) {
            (operation.arity() == arity).then_some(ValueType::BigInt)
        } else {
            None
        };
        if let Some(kind) = exact {
            return arguments
                .iter()
                .map(|argument| (argument.expression, kind.into()))
                .collect();
        }
        if let Some(builtin) = Builtin::from_name(name) {
            return primitive_builtin_expectations(name, builtin, arguments);
        }
        let mut context = expected.map_or_else(Vec::new, |kind| {
            collection_expectations(name, arguments, kind)
        });
        let inferred = collection_operand_projections(name, arguments, facts, expected, &context);
        context.extend(inferred);
        let receiver = arguments.first().and_then(|argument| {
            facts[argument.expression].as_ref().or_else(|| {
                context
                    .iter()
                    .find_map(|(index, kind)| (*index == argument.expression).then_some(kind))
            })
        });
        let operands = collection_receiver_expectations(name, arguments, receiver);
        context.extend(operands);
        return context;
    };
    let function = &resolver.functions[id];
    let parameter_lookup = CallParameterLookup::new(&function.parameters, arguments);
    let parameter_for = |index, argument: &crate::ast::CallArgument| {
        let index = match &argument.label {
            Some((label, _)) => parameter_lookup.named(label)?,
            None => index,
        };
        function.parameters.get(index)
    };
    let bindings = if function.type_parameters.is_empty() {
        None
    } else {
        let explicit = type_arguments.as_deref().map_or(&[][..], Vec::as_slice);
        let inferred = Inference::new(
            function,
            explicit,
            |annotation| {
                resolve_type(
                    resolver.layouts,
                    &annotation.kind,
                    resolver.type_bindings,
                    resolver.registry,
                    annotation.span,
                )
            },
            *function_span,
        );
        inferred
            .and_then(|mut inference| {
                // Concrete siblings constrain the call before an enclosing result
                // hint fills any remaining parameters. This does not reorder
                // argument evaluation; these facts are syntax- and scope-only.
                if explicit.is_empty() {
                    for (index, argument) in arguments.iter().enumerate() {
                        let Some(parameter) = parameter_for(index, argument)
                            .filter(|parameter| parameter.kind.has_parameter())
                        else {
                            continue;
                        };
                        if let Some(kind) = &facts[argument.expression] {
                            let span = syntax.nodes()[argument.expression].span;
                            inference.infer_argument(parameter, kind, span)?;
                        }
                    }
                }
                inference.contextual_bindings(expected, *function_span)
            })
            .ok()
    };
    arguments
        .iter()
        .enumerate()
        .filter_map(|(index, argument)| {
            let parameter = parameter_for(index, argument)?;
            let kind = if !parameter.kind.has_parameter() {
                parameter.kind.clone()
            } else {
                let bindings = bindings.as_deref()?;
                substitute_from(
                    &parameter.kind,
                    |index| bindings.get(index).cloned().flatten(),
                    resolver.registry,
                    parameter.span,
                )
                .ok()?
            };
            Some((argument.expression, kind))
        })
        .collect()
}

#[derive(Clone, Copy)]
enum MapLane {
    Key,
    Value,
}

impl MapLane {
    fn index(self, (key, value): (usize, usize)) -> usize {
        match self {
            Self::Key => key,
            Self::Value => value,
        }
    }
}

// Record only types already determined by syntax, a lexical declaration, or
// agreeing conditional peers. No implicit coercions, overload resolution,
// contextual parameter binding, or expression evaluation happens here.
fn expression_type_fact(
    syntax: &Expression,
    node: &ExpressionKind,
    facts: &[Option<SourceType>],
    resolver: &Resolver<'_>,
) -> Option<SourceType> {
    let child = |index: usize| facts[index].as_ref();
    match node {
        ExpressionKind::Group { expression } => child(*expression).cloned(),
        ExpressionKind::Name(name) => {
            lookup(&resolver.scopes, name).map(|value| value.kind.clone())
        }
        ExpressionKind::Record { name, .. } => resolver.layouts.get(name).cloned(),
        ExpressionKind::Field { receiver, name, .. } => {
            let record = child(*receiver)?.as_record()?;
            record
                .fields()
                .iter()
                .find(|(field, _)| field == name)
                .map(|(_, kind)| kind.clone())
        }
        ExpressionKind::Index {
            vector,
            index,
            source_literal,
            ..
        } => {
            let receiver = child(*vector)?;
            if let Some(fields) = receiver.tuple_elements() {
                let position = source_literal
                    .then(|| super::integer_literal_under_groups(syntax, *index))
                    .flatten()
                    .and_then(|position| usize::try_from(position).ok())?;
                return fields.get(position).cloned();
            }
            if child(*index).is_some_and(|kind| *kind != ValueType::Integer) {
                return None;
            }
            if let Some(array) = receiver.as_array() {
                return Some(array.element().clone());
            }
            if let Some(list) = receiver.as_list() {
                return Some(list.element().clone());
            }
            if let Some(tensor) = receiver.as_tensor() {
                let (_, rest) = tensor.dimensions().split_first()?;
                return if rest.is_empty() {
                    Some(ValueType::Float.into())
                } else {
                    SourceType::tensor(rest)
                };
            }
            match receiver.as_primitive() {
                Some(ValueType::Integers) => Some(ValueType::Integer.into()),
                Some(ValueType::Vector) => Some(ValueType::Float.into()),
                _ => None,
            }
        }
        ExpressionKind::Integer(_) => Some(ValueType::Integer.into()),
        ExpressionKind::Float(_) => Some(ValueType::Float.into()),
        ExpressionKind::Decimal(_) => Some(ValueType::Decimal.into()),
        ExpressionKind::Boolean(_) => Some(ValueType::Boolean.into()),
        ExpressionKind::String(_) => Some(ValueType::String.into()),
        ExpressionKind::Vector { .. } => Some(ValueType::Vector.into()),
        ExpressionKind::Integers { .. } => Some(ValueType::Integers.into()),
        ExpressionKind::Tensor { kind, .. } => Some(kind.clone()),
        ExpressionKind::Tuple { elements } => SourceType::tuple(
            elements
                .iter()
                .map(|&i| child(i).cloned())
                .collect::<Option<_>>()?,
        ),
        ExpressionKind::Array {
            elements,
            empty_element_type,
        }
        | ExpressionKind::List {
            elements,
            empty_element_type,
        } => {
            let element = if let Some(annotation) = empty_element_type {
                closed_structural_fact(annotation).then_some(annotation)?
            } else {
                shared_type(elements.iter().map(|&i| child(i)))?
            };
            if matches!(node, ExpressionKind::Array { .. }) {
                SourceType::array(element.clone(), elements.len())
            } else {
                SourceType::list(element.clone())
            }
        }
        ExpressionKind::Map {
            empty_types: Some((key, value)),
            ..
        } => {
            if closed_structural_fact(key) && closed_structural_fact(value) {
                SourceType::map(key.clone(), value.clone())
            } else {
                None
            }
        }
        ExpressionKind::Map { entries, .. } => {
            let key = shared_type(entries.iter().map(|&(i, _)| child(i)))?;
            let value = shared_type(entries.iter().map(|&(_, i)| child(i)))?;
            SourceType::map(key.clone(), value.clone())
        }
        ExpressionKind::Negate { operand, .. } => {
            child(*operand).filter(|kind| kind.is_numeric()).cloned()
        }
        ExpressionKind::BitNot { operand, .. } => {
            child(*operand).filter(|kind| kind.is_bitwise()).cloned()
        }
        ExpressionKind::Binary {
            left,
            right,
            operator,
            ..
        } => {
            let (left_hint, right_hint) =
                binary_operand_expectations(*operator, child(*left), child(*right), None);
            // Treat only consistent operand evidence as a type fact.
            let left_kind = child(*left).or(left_hint.as_ref())?;
            let right_kind = child(*right).or(right_hint.as_ref())?;
            if !valid_left_operand(*operator, left_kind)
                || expected_right_operand(*operator, left_kind) != *right_kind
            {
                return None;
            }
            Some(if operator.is_comparison() {
                ValueType::Boolean.into()
            } else {
                left_kind.clone()
            })
        }
        ExpressionKind::Conditional {
            branches,
            otherwise,
        } => shared_type(
            branches
                .iter()
                .map(|branch| child(branch.result))
                .chain(std::iter::once(child(*otherwise))),
        )
        .cloned(),
        ExpressionKind::UserCall {
            name,
            arguments,
            type_arguments: None,
            ..
        } => {
            if let Some(&id) = resolver.names.get(name) {
                let function = &resolver.functions[id];
                return function
                    .type_parameters
                    .is_empty()
                    .then(|| function.result.clone());
            }
            if arguments.iter().any(|argument| argument.label.is_some()) {
                return None;
            }
            let arity = arguments.len();
            if let Some(target) = crate::value::fixed_integer::named_cast(name) {
                return (arity == 1).then_some(target.into());
            }
            if let Some(operation) = BigIntTupleIntrinsic::named(name) {
                return (arity == operation.arity())
                    .then(|| {
                        SourceType::tuple(vec![ValueType::BigInt.into(); operation.result_arity()])
                    })
                    .flatten();
            }
            let builtin = Builtin::from_name(name)?;
            strict_primitive_builtin(name, builtin, arity).then_some(builtin.result_type().into())
        }
        _ => None,
    }
}

// Source annotations can be used as facts only if they require neither
// type substitution nor interning of a nominal or applied variant. Avoid
// changing registry admission or error ordering in the pre-pass.
fn closed_structural_fact(kind: &SourceType) -> bool {
    match kind {
        SourceType::Primitive(_) | SourceType::Tensor(_) => true,
        SourceType::Tuple(tuple) => tuple.elements().iter().all(closed_structural_fact),
        SourceType::Array(array) => closed_structural_fact(array.element()),
        SourceType::List(list) => closed_structural_fact(list.element()),
        SourceType::Map(map) => {
            closed_structural_fact(map.key()) && closed_structural_fact(map.value())
        }
        _ => false,
    }
}

// Most scalar operators are exact same-type operations. Do not treat a
// Boolean comparison result as an operand type or infer a tensor's shape
// from one broadcast operand. For asymmetric operators the left operand
// determines the right one, but an integer right operand can be ambiguous.
fn binary_operand_expectations(
    operator: BinaryOperator,
    left: Option<&SourceType>,
    right: Option<&SourceType>,
    result: Option<&SourceType>,
) -> (Option<SourceType>, Option<SourceType>) {
    let result_left =
        result.filter(|kind| !operator.is_comparison() && valid_left_operand(operator, kind));
    let right_as_left = right.filter(|kind| {
        let counts_ambiguous = **kind == ValueType::Integer
            && (operator == BinaryOperator::Multiply
                || crate::value::fixed_integer::is_shift(operator));
        !counts_ambiguous
            && valid_left_operand(operator, kind)
            && expected_right_operand(operator, kind) == **kind
    });
    let Some(left_kind) = left.or(result_left).or(right_as_left) else {
        return (None, None);
    };
    if !valid_left_operand(operator, left_kind) {
        return (None, None);
    }
    let right_kind = expected_right_operand(operator, left_kind);
    if right.is_some_and(|actual| actual != &right_kind) {
        return (None, None);
    }
    (Some(left_kind.clone()), Some(right_kind))
}

fn valid_left_operand(operator: BinaryOperator, kind: &SourceType) -> bool {
    use BinaryOperator::*;
    match operator {
        Equal | NotEqual => *kind != ValueType::Unit,
        Less | LessEqual | Greater | GreaterEqual => kind.is_ordered(),
        Remainder => kind.is_integral(),
        operator if operator.is_integer_only() => kind.is_bitwise(),
        Add | Multiply if *kind == ValueType::String => true,
        _ => kind.is_numeric(),
    }
}

fn expected_right_operand(operator: BinaryOperator, left: &SourceType) -> SourceType {
    if (operator == BinaryOperator::Multiply && *left == ValueType::String)
        || super::uses_integer_count(left, operator)
    {
        ValueType::Integer.into()
    } else {
        left.clone()
    }
}

fn shared_type<'a>(kinds: impl Iterator<Item = Option<&'a SourceType>>) -> Option<&'a SourceType> {
    let mut known = None;
    for kind in kinds {
        let Some(kind) = kind else {
            continue;
        };
        if known.is_some_and(|previous| previous != kind) {
            return None;
        }
        known = Some(kind);
    }
    known
}

// The primitive registry is authoritative only for non-overloaded calls.
fn primitive_builtin_expectations(
    name: &str,
    builtin: Builtin,
    arguments: &[crate::ast::CallArgument],
) -> Vec<(usize, SourceType)> {
    if !strict_primitive_builtin(name, builtin, arguments.len()) {
        return Vec::new();
    }
    arguments
        .iter()
        .enumerate()
        .map(|(index, argument)| {
            let expected = builtin.parameter_type_at(index).expect("validated arity");
            (argument.expression, expected.into())
        })
        .collect()
}

fn strict_primitive_builtin(name: &str, builtin: Builtin, arity: usize) -> bool {
    use crate::{numeric::source_tensor::TensorCall, value::fixed_integer::intrinsics};

    builtin.accepts_arity(arity)
        && !matches!(builtin, Builtin::ToInteger)
        && intrinsics::Intrinsic::named(name).is_none()
        && TensorCall::overloaded(builtin).is_none()
}

// A receiver whose type is already fixed supplies exact operands where
// the collection intrinsic's signature determines them. No collection
// element or fixed array length is guessed; in particular concat has no
// unique right-hand length. Named and shadowed calls never reach here.
fn collection_receiver_expectations(
    name: &str,
    arguments: &[crate::ast::CallArgument],
    receiver: Option<&SourceType>,
) -> Vec<(usize, SourceType)> {
    let Some(receiver) = receiver else {
        return Vec::new();
    };
    let mut hints = Vec::new();
    let integer = SourceType::from(ValueType::Integer);
    let mut add = |position: usize, kind: &SourceType| {
        hints.push((arguments[position].expression, kind.clone()));
    };
    if let Some(operation) = ArrayIntrinsic::from_name(name) {
        if let Some(array) = receiver
            .as_array()
            .filter(|_| arguments.len() == operation.arity())
        {
            match operation {
                ArrayIntrinsic::Get => add(1, &integer),
                ArrayIntrinsic::GetOr | ArrayIntrinsic::Set => {
                    add(1, &integer);
                    add(2, array.element());
                }
                ArrayIntrinsic::Swap => {
                    add(1, &integer);
                    add(2, &integer);
                }
                ArrayIntrinsic::Fill
                | ArrayIntrinsic::Len
                | ArrayIntrinsic::Concat
                | ArrayIntrinsic::Reverse => {}
            }
        }
    } else if let Some(operation) = ListIntrinsic::from_name(name) {
        if let Some(list) = receiver
            .as_list()
            .filter(|_| arguments.len() == operation.arity())
        {
            match operation {
                ListIntrinsic::Push => add(1, list.element()),
                ListIntrinsic::Set => {
                    add(1, &integer);
                    add(2, list.element());
                }
                ListIntrinsic::Get | ListIntrinsic::Remove => add(1, &integer),
                ListIntrinsic::Swap => {
                    add(1, &integer);
                    add(2, &integer);
                }
                ListIntrinsic::Len | ListIntrinsic::Reverse => {}
            }
        }
    } else if let Some(operation) = MapIntrinsic::from_name(name) {
        if let Some(map) = receiver
            .as_map()
            .filter(|_| arguments.len() == operation.arity())
        {
            match operation {
                MapIntrinsic::Contains | MapIntrinsic::Get | MapIntrinsic::Remove => {
                    add(1, map.key());
                }
                MapIntrinsic::GetOr | MapIntrinsic::Set => {
                    add(1, map.key());
                    add(2, map.value());
                }
                MapIntrinsic::Len | MapIntrinsic::Keys | MapIntrinsic::Values => {}
            }
        }
    }
    hints
}

// Inferring the receiver from siblings is safe only when their known
// types determine every element or key/value parameter. A fixed array
// requires its exact length as well, so concat uses both a known operand
// and the expected output array, never an arbitrary length partition.
fn collection_operand_projections(
    name: &str,
    arguments: &[crate::ast::CallArgument],
    facts: &[Option<SourceType>],
    expected: Option<&SourceType>,
    given: &[(usize, SourceType)],
) -> Option<(usize, SourceType)> {
    let fact = |position: usize| facts[arguments[position].expression].as_ref();
    if matches!(
        (ArrayIntrinsic::from_name(name), arguments.len()),
        (Some(ArrayIntrinsic::Concat), 2)
    ) {
        let result = expected?.as_array()?;
        let (missing, known) = match (fact(0), fact(1)) {
            (None, Some(right)) => (0, right.as_array()?),
            (Some(left), None) => (1, left.as_array()?),
            _ => return None,
        };
        if known.element() != result.element() {
            return None;
        }
        let missing_len = result.len().checked_sub(known.len())?;
        let kind = SourceType::array(result.element(), missing_len)?;
        return Some((arguments[missing].expression, kind));
    }

    let first = arguments.first()?.expression;
    if facts[first].is_some() || given.iter().any(|(node, _)| *node == first) {
        return None;
    }
    let kind = match (ListIntrinsic::from_name(name), arguments.len()) {
        (Some(ListIntrinsic::Push), 2) => SourceType::list(fact(1)?)?,
        (Some(ListIntrinsic::Set), 3) => SourceType::list(fact(2)?)?,
        _ => {
            let (operation, 3) = (MapIntrinsic::from_name(name)?, arguments.len()) else {
                return None;
            };
            let key = match operation {
                MapIntrinsic::Set | MapIntrinsic::GetOr => fact(1)?.clone(),
                _ => return None,
            };
            let value = fact(2).or(expected.filter(|_| operation == MapIntrinsic::GetOr))?;
            if !key.is_map_key() || *value == ValueType::Unit {
                return None;
            }
            SourceType::map(key, value.clone())?
        }
    };
    Some((first, kind))
}

// These intrinsic results uniquely determine the associated input collection
// and/or element types. Shape and legality of the call are still checked in
// collection resolution; this pre-pass does not admit or execute arguments.
fn collection_expectations(
    name: &str,
    arguments: &[crate::ast::CallArgument],
    expected: &SourceType,
) -> Vec<(usize, SourceType)> {
    let mut projections = Vec::new();
    let mut project = |index: usize, kind: &SourceType| {
        projections.push((arguments[index].expression, kind.clone()));
    };
    match expected {
        SourceType::Array(array) => {
            let Some(op) = ArrayIntrinsic::from_name(name) else {
                return projections;
            };
            if arguments.len() == op.arity() {
                match op {
                    ArrayIntrinsic::Fill => project(0, array.element()),
                    ArrayIntrinsic::Reverse | ArrayIntrinsic::Swap => project(0, expected),
                    ArrayIntrinsic::Set => {
                        project(0, expected);
                        project(2, array.element());
                    }
                    // A concatenated length does not identify its input lengths.
                    _ => {}
                }
            }
        }
        SourceType::List(list) => {
            let Some(op) = ListIntrinsic::from_name(name) else {
                return projections;
            };
            if arguments.len() == op.arity() {
                match op {
                    ListIntrinsic::Remove | ListIntrinsic::Reverse | ListIntrinsic::Swap => {
                        project(0, expected);
                    }
                    ListIntrinsic::Push => {
                        project(0, expected);
                        project(1, list.element());
                    }
                    ListIntrinsic::Set => {
                        project(0, expected);
                        project(2, list.element());
                    }
                    _ => {}
                }
            }
        }
        SourceType::Map(map) => {
            let Some(op) = MapIntrinsic::from_name(name) else {
                return projections;
            };
            if arguments.len() == op.arity() {
                match op {
                    MapIntrinsic::Set | MapIntrinsic::Remove => {
                        project(0, expected);
                        project(1, map.key());
                        if op == MapIntrinsic::Set {
                            project(2, map.value());
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    projections
}
