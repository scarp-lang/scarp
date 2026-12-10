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

/// A constructor or callee can supply the result type of a nested generic
/// call before the ordinary bottom-up pass checks its arguments.
pub(super) fn call_expectations(
    syntax: &Expression,
    expected: Option<&SourceType>,
    resolver: &mut Resolver<'_>,
) -> Result<BTreeMap<usize, SourceType>, Diagnostic> {
    let mut calls = BTreeMap::new();
    let needs_inference = syntax.nodes().iter().any(|node| {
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
    });
    if !needs_inference {
        return Ok(calls);
    }
    let mut pending = Vec::new();
    for (index, node) in syntax.nodes().iter().enumerate() {
        match &node.kind {
            ExpressionKind::Record {
                name, base, fields, ..
            } => {
                let Some(kind) = resolver.layouts.get(name) else {
                    continue;
                };
                let Some(record) = kind.as_record() else {
                    continue;
                };
                if let Some(base) = base {
                    pending.push((*base, kind.clone()));
                }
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
        return match (expected, type_arguments) {
            (Some(expected), None) => lookup_expectations(
                name,
                arguments,
                expected,
                syntax,
                resolver.scopes.as_slice(),
            ),
            _ => Vec::new(),
        };
    };
    let function = &resolver.functions[id];
    let bindings = if function.type_parameters.is_empty() {
        None
    } else {
        let explicit = type_arguments.as_deref().map_or(&[][..], Vec::as_slice);
        let mut new_inference = || {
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
        };
        if type_arguments.is_some() {
            new_inference()
                .and_then(|inference| inference.contextual_bindings(expected, *function_span))
                .ok()
        } else {
            let mut inference = Inference::new(function, &[], |_| unreachable!(), *function_span)
                .expect("no explicit arguments to resolve");
            // Like the checked call pass, infer from known supplied arguments
            // before using an expected result. Never guess the type of a
            // compound expression or turn a speculative error into a diagnostic.
            if !seed_known_arguments(&mut inference, arguments, syntax, &resolver.scopes) {
                inference = Inference::new(function, &[], |_| unreachable!(), *function_span)
                    .expect("no explicit arguments to resolve");
            }
            inference.contextual_bindings(expected, *function_span).ok()
        }
    };
    arguments
        .iter()
        .enumerate()
        .filter_map(|(index, argument)| {
            let parameter = match &argument.label {
                Some((label, _)) => function.parameters.iter().find(|p| &p.name == label),
                None => function.parameters.get(index),
            }?;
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

/// The lookup shares lexical shadowing and exact types with normal resolution.
/// A small leaf language keeps inference predictable and does not evaluate inputs.
fn known_argument_type(
    syntax: &Expression,
    mut index: usize,
    scopes: &[Scope],
) -> Option<SourceType> {
    loop {
        let primitive = match &syntax.nodes()[index].kind {
            ExpressionKind::Group { expression } => {
                index = *expression;
                continue;
            }
            ExpressionKind::Name(name) => {
                return lookup(scopes, name).map(|item| item.kind.clone())
            }
            ExpressionKind::Integer(_) => ValueType::Integer,
            ExpressionKind::Float(_) => ValueType::Float,
            ExpressionKind::Decimal(_) => ValueType::Decimal,
            ExpressionKind::Boolean(_) => ValueType::Boolean,
            ExpressionKind::String(_) => ValueType::String,
            _ => return None,
        };
        return Some(primitive.into());
    }
}

/// Walk the normal positional/named mapping and ignore incomplete or invalid
/// hints rather than hiding a normal call error. Missing defaults do not seed.
fn seed_known_arguments(
    inference: &mut Inference<'_>,
    arguments: &[crate::ast::CallArgument],
    syntax: &Expression,
    scopes: &[Scope],
) -> bool {
    let parameters = &inference.function.parameters;
    if arguments.len() > parameters.len() {
        return false;
    }
    let mut supplied = vec![false; parameters.len()];
    let mut named = false;
    for (index, arg) in arguments.iter().enumerate() {
        let parameter = if let Some((label, _)) = &arg.label {
            named = true;
            let Some(index) = parameters.iter().position(|p| &p.name == label) else {
                return false;
            };
            index
        } else if named {
            return false;
        } else {
            index
        };
        if std::mem::replace(&mut supplied[parameter], true) {
            return false;
        }
        let formal = &parameters[parameter];
        if formal.kind.has_parameter() {
            if let Some(actual) = known_argument_type(syntax, arg.expression, scopes) {
                if inference
                    .infer_argument(formal, &actual, syntax.nodes()[arg.expression].span)
                    .is_err()
                {
                    return false;
                }
            }
        }
    }
    true
}

/// A dynamic list lookup exposes its element in Option, and a map lookup
/// exposes its value. Only infer a map receiver when the key type is already
/// static. A fixed array length is never recoverable from a lookup result.
fn lookup_expectations(
    name: &str,
    arguments: &[crate::ast::CallArgument],
    expected: &SourceType,
    syntax: &Expression,
    scopes: &[Scope],
) -> Vec<(usize, SourceType)> {
    if arguments.iter().any(|argument| argument.label.is_some()) {
        return Vec::new();
    }
    let option_payload = || {
        let (family, value, _) = expected.as_variant()?.builtin_arguments()?;
        (family == BuiltinVariant::Option).then_some(value)
    };
    let map_receiver = |key_index: usize, value: &SourceType| {
        let key = known_argument_type(syntax, key_index, scopes)?;
        SourceType::map(&key, value)
    };
    match (name, arguments) {
        ("list_get", [list, index]) => match option_payload().and_then(SourceType::list) {
            Some(receiver) => vec![
                (list.expression, receiver),
                (index.expression, ValueType::Integer.into()),
            ],
            None => Vec::new(),
        },
        ("map_get", [map, key]) => {
            match option_payload().and_then(|payload| map_receiver(key.expression, payload)) {
                Some(receiver) => vec![(map.expression, receiver)],
                None => Vec::new(),
            }
        }
        ("map_get_or", [map, key, fallback]) => {
            // The explicit fallback itself must have the known result type,
            // even when the key is not statically known enough for the map.
            let fallback = (fallback.expression, expected.clone());
            match map_receiver(key.expression, expected) {
                Some(receiver) => vec![(map.expression, receiver), fallback],
                None => vec![fallback],
            }
        }
        _ => Vec::new(),
    }
}
