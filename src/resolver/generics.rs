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
    for (index, node) in syntax.nodes().iter().enumerate() {
        match &node.kind {
            ExpressionKind::Conditional { branches, .. } => {
                pending.extend(
                    branches
                        .iter()
                        .map(|branch| (branch.condition, ValueType::Boolean.into())),
                );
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
                pending.extend(parameter_expectations(syntax, index, None, resolver));
            }
            _ => {}
        }
    }
    if let Some(kind) = expected {
        pending.push((syntax.root(), kind.clone()));
    }
    while let Some((index, kind)) = pending.pop() {
        match (&syntax.nodes()[index].kind, &kind) {
            (ExpressionKind::UserCall { .. }, _) => {
                calls.entry(index).or_insert_with(|| {
                    pending.extend(parameter_expectations(syntax, index, Some(&kind), resolver));
                    kind
                });
            }
            (ExpressionKind::Group { expression }, _) => pending.push((*expression, kind)),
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
        if let Some(builtin) = Builtin::from_name(name) {
            return primitive_builtin_expectations(name, builtin, arguments);
        }
        return expected.map_or_else(Vec::new, |kind| {
            collection_expectations(name, arguments, kind)
        });
    };
    let function = &resolver.functions[id];
    let bindings = if !function.type_parameters.is_empty()
        && (type_arguments.is_some() || expected.is_some())
    {
        let explicit = type_arguments.as_deref().map_or(&[][..], Vec::as_slice);
        Inference::new(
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
        )
        .and_then(|inference| inference.contextual_bindings(expected, *function_span))
        .ok()
    } else {
        None
    };
    let parameter_lookup = CallParameterLookup::new(&function.parameters, arguments);
    arguments
        .iter()
        .enumerate()
        .filter_map(|(index, argument)| {
            let index = match &argument.label {
                Some((label, _)) => parameter_lookup.named(label)?,
                None => index,
            };
            let parameter = function.parameters.get(index)?;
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

// The primitive registry is authoritative only for non-overloaded calls.
fn primitive_builtin_expectations(
    name: &str,
    builtin: Builtin,
    arguments: &[crate::ast::CallArgument],
) -> Vec<(usize, SourceType)> {
    use crate::{numeric::source_tensor::TensorCall, value::fixed_integer::intrinsics};

    if !builtin.accepts_arity(arguments.len())
        || matches!(builtin, Builtin::ToInteger)
        || intrinsics::Intrinsic::named(name).is_some()
        || TensorCall::overloaded(builtin).is_some()
    {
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
