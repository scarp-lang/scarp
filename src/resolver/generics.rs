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
    syntax
        .nodes()
        .iter()
        .any(|node| call_needs_inference(node, resolver))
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
    let mut witnesses = WitnessCache::new(syntax.nodes().len());
    for (index, node) in syntax.nodes().iter().enumerate() {
        match &node.kind {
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
                    if let Some((_, kind)) =
                        record.field_offset(name).map(|slot| &record.fields()[slot])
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
                    .case_offset(&constructor.tag)
                    .map(|slot| &variant.cases()[slot])
                {
                    pending.push((payload, kind.clone()));
                }
            }
            ExpressionKind::Conditional {
                branches,
                otherwise,
            } => {
                pending.extend(
                    branches
                        .iter()
                        .map(|branch| (branch.condition, ValueType::Boolean.into())),
                );
                let results = || {
                    branches
                        .iter()
                        .map(|branch| branch.result)
                        .chain(std::iter::once(*otherwise))
                };
                seed_sibling_expectations(
                    syntax,
                    results(),
                    resolver,
                    &mut witnesses,
                    &mut pending,
                );
            }
            ExpressionKind::List { elements, .. } | ExpressionKind::Array { elements, .. } => {
                seed_sibling_expectations(
                    syntax,
                    elements.iter().copied(),
                    resolver,
                    &mut witnesses,
                    &mut pending,
                );
            }
            ExpressionKind::Map { entries, .. } => {
                seed_sibling_expectations(
                    syntax,
                    entries.iter().map(|&(key, _)| key),
                    resolver,
                    &mut witnesses,
                    &mut pending,
                );
                seed_sibling_expectations(
                    syntax,
                    entries.iter().map(|&(_, value)| value),
                    resolver,
                    &mut witnesses,
                    &mut pending,
                );
            }
            ExpressionKind::UserCall { .. } => {
                seed_repeated_parameter_siblings(
                    syntax,
                    index,
                    resolver,
                    &mut witnesses,
                    &mut pending,
                );
                pending.extend(parameter_expectations(
                    syntax,
                    index,
                    None,
                    resolver,
                    &mut witnesses,
                ));
            }
            _ => {}
        }
    }
    if let Some(kind) = expected {
        pending.push((syntax.root(), kind.clone()));
    }
    while let Some((index, kind)) = pending.pop() {
        let node = &syntax.nodes()[index].kind;
        if matches!(node, ExpressionKind::UserCall { .. }) {
            calls.entry(index).or_insert_with(|| {
                pending.extend(parameter_expectations(
                    syntax,
                    index,
                    Some(&kind),
                    resolver,
                    &mut witnesses,
                ));
                kind
            });
        } else {
            project_context(node, &kind, |index, kind| {
                pending.push((index, kind.clone()))
            });
        }
    }
    Ok(calls)
}

/// Context-free witness cache shared by the argument and sibling passes.
struct WitnessCache {
    types: Vec<Option<Option<SourceType>>>,
    // True only for witnesses available before projected/explicit-result
    // inference, including aggregate witnesses composed entirely of those
    // ordinary components. Do not let new hints erase an established one.
    ordinary: Vec<bool>,
}

impl WitnessCache {
    fn new(nodes: usize) -> Self {
        Self {
            types: vec![None; nodes],
            ordinary: vec![false; nodes],
        }
    }
}

/// Agreement among independently known siblings can guide unresolved calls.
/// Ordinary witnesses retain their established diagnostic precedence:
/// conflicting supplemental hints must not hide a concrete type mismatch.
/// If no ordinary witness exists, use supplemental witnesses only if they
/// agree. In all cases the ordinary bottom-up pass still checks every value.
fn seed_sibling_expectations(
    syntax: &Expression,
    indexes: impl Iterator<Item = usize> + Clone,
    resolver: &mut Resolver<'_>,
    witnesses: &mut WitnessCache,
    pending: &mut Vec<(usize, SourceType)>,
) {
    if indexes.clone().nth(1).is_none() {
        return;
    }

    // Keep the previously fast path allocation-free when a complete
    // ordinary or supplemental witness is available.
    let mut groups = Vec::new();
    match complete_sibling_witness(syntax, indexes.clone(), resolver, witnesses) {
        SiblingWitness::Known(kind) => {
            pending.extend(indexes.map(|index| (index, kind.clone())));
            return;
        }
        SiblingWitness::Conflict => return,
        SiblingWitness::Partial => {
            project_partial_siblings(syntax, indexes.collect(), &mut groups);
        }
    }

    // An aggregate may have no complete witness even when its individual
    // members collectively establish the required type. Walk aligned
    // groups rather than inventing a partial SourceType with holes: such
    // a value could accidentally be interned or used during specialization.
    // The AST's bounded depth and disjoint child groups bound this walk.
    while let Some(indexes) = groups.pop() {
        match complete_sibling_witness(syntax, indexes.iter().copied(), resolver, witnesses) {
            SiblingWitness::Known(kind) => {
                pending.extend(indexes.into_iter().map(|index| (index, kind.clone())));
            }
            SiblingWitness::Conflict => {}
            SiblingWitness::Partial => project_partial_siblings(syntax, indexes, &mut groups),
        }
    }
}

enum SiblingWitness {
    Known(SourceType),
    Conflict,
    Partial,
}

fn complete_sibling_witness(
    syntax: &Expression,
    indexes: impl Iterator<Item = usize>,
    resolver: &mut Resolver<'_>,
    witnesses: &mut WitnessCache,
) -> SiblingWitness {
    let mut ordinary = None;
    let mut supplemental = None;
    let mut supplemental_conflict = false;
    for index in indexes {
        let Some(kind) = sibling_type_witness(syntax, index, resolver, witnesses)
            .filter(|kind| !kind.has_parameter())
            .cloned()
        else {
            continue;
        };
        if witnesses.ordinary[index] {
            if ordinary.as_ref().is_some_and(|previous| previous != &kind) {
                return SiblingWitness::Conflict;
            }
            ordinary = Some(kind);
        } else {
            if supplemental
                .as_ref()
                .is_some_and(|previous| previous != &kind)
            {
                supplemental_conflict = true;
            }
            supplemental = Some(kind);
        }
    }
    // Do not descend through contradictory complete witnesses. That
    // would choose a component in one type even though the enclosing
    // types disagree, masking an established diagnostic.
    if let Some(kind) = ordinary {
        SiblingWitness::Known(kind)
    } else if supplemental_conflict {
        SiblingWitness::Conflict
    } else if let Some(kind) = supplemental {
        SiblingWitness::Known(kind)
    } else {
        SiblingWitness::Partial
    }
}

/// Decompose only syntactically compatible shapes when no complete
/// sibling witness was available. Tuple positions are independent;
/// collections constrain their homogeneous element/key/value groups.
/// Grouping and conditional branch wrappers impose no extra type
/// boundary and can be exposed without inspecting conditions or invoking
/// the expression resolver. Do not match through opaque calls or different
/// aggregate constructors: every emitted hint must have an exact structural
/// justification even before ordinary validation.
fn project_partial_siblings(
    syntax: &Expression,
    indexes: Vec<usize>,
    groups: &mut Vec<Vec<usize>>,
) {
    let mut exposed = Vec::new();
    let mut work = indexes.iter().rev().copied().collect::<Vec<_>>();
    while let Some(index) = work.pop() {
        match &syntax.nodes()[index].kind {
            ExpressionKind::Group { expression } => work.push(*expression),
            ExpressionKind::Conditional {
                branches,
                otherwise,
            } => {
                work.push(*otherwise);
                work.extend(branches.iter().rev().map(|branch| branch.result));
            }
            _ => exposed.push(index),
        }
    }
    if exposed != indexes {
        // A newly exposed branch may itself have a complete witness.
        // Re-enter the ordinary precedence logic once before projecting
        // positions, so diagnostics remain consistent with unwrapped code.
        groups.push(exposed);
        return;
    }

    let Some(&first) = indexes.first() else {
        return;
    };
    if indexes.len() < 2 {
        return;
    }

    match &syntax.nodes()[first].kind {
        ExpressionKind::Tuple { elements } => {
            let arity = elements.len();
            // Check every shape before reserving arity × sibling count
            // slots. A wide tuple followed by an incompatible operand
            // must not inflate temporary allocation.
            if indexes.iter().any(|&index| {
                !matches!(
                    &syntax.nodes()[index].kind,
                    ExpressionKind::Tuple { elements } if elements.len() == arity
                )
            }) {
                return;
            }
            let mut members = vec![Vec::with_capacity(indexes.len()); arity];
            for index in indexes {
                let ExpressionKind::Tuple { elements } = &syntax.nodes()[index].kind else {
                    return;
                };
                if elements.len() != arity {
                    return;
                }
                for (group, &element) in members.iter_mut().zip(elements) {
                    group.push(element);
                }
            }
            // Process independent tuple positions left-to-right.
            groups.extend(members.into_iter().rev());
        }
        ExpressionKind::List { .. } => {
            let mut members = Vec::new();
            for index in indexes {
                let ExpressionKind::List { elements, .. } = &syntax.nodes()[index].kind else {
                    return;
                };
                // Typed empty literals already supply complete witnesses.
                // If annotation resolution failed, leave that to validation
                // instead of treating the invalid empty list as evidence.
                if elements.is_empty() {
                    return;
                }
                members.extend(elements.iter().copied());
            }
            groups.push(members);
        }
        ExpressionKind::Array { elements, .. } => {
            let length = elements.len();
            let mut members = Vec::new();
            for index in indexes {
                let ExpressionKind::Array { elements, .. } = &syntax.nodes()[index].kind else {
                    return;
                };
                // An array of a different length is an incompatible type.
                if elements.len() != length || elements.is_empty() {
                    return;
                }
                members.extend(elements.iter().copied());
            }
            groups.push(members);
        }
        ExpressionKind::Map { .. } => {
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for index in indexes {
                let ExpressionKind::Map { entries, .. } = &syntax.nodes()[index].kind else {
                    return;
                };
                if entries.is_empty() {
                    return;
                }
                for &(key, value) in entries {
                    keys.push(key);
                    values.push(value);
                }
            }
            groups.push(values);
            groups.push(keys);
        }
        _ => {}
    }
}

/// Bare repeated callee type parameters impose equality but provide no
/// structural shape to project into their arguments. Complementary literal
/// arguments can still guide each other, just as members of one collection
/// can. Limit this pass to groups without any complete evidence: established
/// argument/result-context inference remains authoritative when it exists.
/// Named arguments are associated with the declared parameter before grouping;
/// the normal binding pass remains responsible for missing or duplicate names.
fn seed_repeated_parameter_siblings(
    syntax: &Expression,
    index: usize,
    resolver: &mut Resolver<'_>,
    witnesses: &mut WitnessCache,
    pending: &mut Vec<(usize, SourceType)>,
) {
    let ExpressionKind::UserCall {
        name,
        arguments,
        type_arguments: None,
        ..
    } = &syntax.nodes()[index].kind
    else {
        return;
    };
    let Some(function) = resolver.names.get(name).map(|&id| &resolver.functions[id]) else {
        return;
    };
    if function.type_parameters.is_empty() {
        return;
    }
    let mut groups = vec![Vec::new(); function.type_parameters.len()];
    let parameter_lookup = CallParameterLookup::new(&function.parameters, arguments);
    for (index, argument) in arguments.iter().enumerate() {
        let parameter = match &argument.label {
            Some((label, _)) => parameter_lookup
                .named(label)
                .and_then(|slot| function.parameters.get(slot)),
            None => function.parameters.get(index),
        };
        let Some(SourceType::Parameter(kind)) = parameter.map(|p| &p.kind) else {
            continue;
        };
        groups[kind.index].push(argument.expression);
    }
    for group in groups {
        if group.len() < 2 {
            continue;
        }
        match complete_sibling_witness(syntax, group.iter().copied(), resolver, witnesses) {
            SiblingWitness::Partial => {
                // No whole argument can guide another yet. Structural
                // decomposition still has to find concrete leaf witnesses.
                seed_sibling_expectations(
                    syntax,
                    group.iter().copied(),
                    resolver,
                    witnesses,
                    pending,
                );
            }
            SiblingWitness::Known(_) | SiblingWitness::Conflict => {}
        }
    }
}

/// Structural projection never guesses the shape of a call or an unrelated
/// expression. It is also used with unresolved templates: each projected
/// child can receive its own context without needing its siblings to be known.
fn project_context<'a>(
    node: &ExpressionKind,
    kind: &'a SourceType,
    mut push: impl FnMut(usize, &'a SourceType),
) {
    match (node, kind) {
        (ExpressionKind::Group { expression }, _) => push(*expression, kind),
        (
            ExpressionKind::Conditional {
                branches,
                otherwise,
            },
            _,
        ) => {
            for branch in branches {
                push(branch.result, kind);
            }
            push(*otherwise, kind);
        }
        (ExpressionKind::Tuple { elements }, SourceType::Tuple(tuple))
            if elements.len() == tuple.elements().len() =>
        {
            for (&index, kind) in elements.iter().zip(tuple.elements()) {
                push(index, kind);
            }
        }
        (ExpressionKind::List { elements, .. }, SourceType::List(list)) => {
            for &index in elements {
                push(index, list.element());
            }
        }
        (ExpressionKind::Array { elements, .. }, SourceType::Array(array))
            if elements.len() == array.len() =>
        {
            for &index in elements {
                push(index, array.element());
            }
        }
        (ExpressionKind::Map { entries, .. }, SourceType::Map(map)) => {
            for &(key, value) in entries {
                push(key, map.key());
                push(value, map.value());
            }
        }
        _ => {}
    }
}

// Use explicit type arguments or contextual result bindings to guide
// nested calls. The ordinary call pass still checks all argument types
// and constraints, including disagreements with context.
fn parameter_expectations(
    syntax: &Expression,
    index: usize,
    expected: Option<&SourceType>,
    resolver: &mut Resolver<'_>,
    witnesses: &mut WitnessCache,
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
    if !resolver.names.contains_key(name)
        && ArrayIntrinsic::from_name(name) == Some(ArrayIntrinsic::Fill)
    {
        // Like a fixed array literal, fill can guide its value only when
        // the result context and the syntactic length describe the same shape.
        if let (Some(SourceType::Array(array)), [seed, count], None) =
            (expected, arguments.as_slice(), type_arguments)
        {
            if seed.label.is_none()
                && count.label.is_none()
                && integer_literal_under_groups(syntax, count.expression)
                    .and_then(|length| usize::try_from(length).ok())
                    == Some(array.len())
            {
                return vec![(seed.expression, array.element().clone())];
            }
        }
        return Vec::new();
    }
    let Some(&id) = resolver.names.get(name) else {
        if type_arguments.is_some() || arguments.iter().any(|arg| arg.label.is_some()) {
            return Vec::new();
        }
        if let Some(builtin) = Builtin::from_name(name) {
            return primitive_builtin_expectations(name, builtin, arguments);
        }
        let mut hints: Vec<_> = collection_expectations(
            syntax,
            name,
            arguments,
            type_arguments.is_some(),
            expected,
            resolver,
            witnesses,
        )
        .into_iter()
        .collect();
        if hints.is_empty() {
            if let Some(kind) = expected {
                hints.extend(collection_result_expectations(name, arguments, kind));
            }
        }
        return hints;
    };
    let function = &resolver.functions[id];
    let mut pending = Vec::with_capacity(arguments.len());
    let parameter_lookup = CallParameterLookup::new(&function.parameters, arguments);
    for (index, argument) in arguments.iter().enumerate() {
        let parameter = match &argument.label {
            Some((label, _)) => parameter_lookup
                .named(label)
                .and_then(|slot| function.parameters.get(slot)),
            None => function.parameters.get(index),
        };
        if let Some(parameter) = parameter {
            pending.push((argument.expression, &parameter.kind, parameter.span));
        }
    }

    let bindings = if function.type_parameters.is_empty() {
        None
    } else {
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
        .and_then(|mut inference| {
            // Preserve existing explicit types and outer result context. A
            // context-independent argument can fill only a remaining hole.
            inference.apply_context(expected, *function_span)?;
            if !inference.explicit {
                infer_syntax_witnesses(syntax, &pending, resolver, witnesses, &mut inference)?;
            }
            inference.contextual_bindings(None, *function_span)
        })
        .ok()
    };

    let mut known = Vec::new();
    // Retain the original left-to-right discovery order while walking the
    // literal structure iteratively, just as the outer expression pass does.
    let mut cursor = 0;
    while let Some(&(index, kind, span)) = pending.get(cursor) {
        cursor += 1;
        if !kind.has_parameter() {
            known.push((index, kind.clone()));
            continue;
        }
        let concrete = bindings.as_deref().and_then(|bindings| {
            substitute_from(
                kind,
                |index| bindings.get(index).cloned().flatten(),
                resolver.registry,
                span,
            )
            .ok()
        });
        if let Some(concrete) = concrete {
            known.push((index, concrete));
        } else {
            project_context(&syntax.nodes()[index].kind, kind, |child, kind| {
                pending.push((child, kind, span));
            });
        }
    }
    known
}

/// Checked collection operations carry structural information between inputs
/// and their result. Restrict these hints to exact declared shapes. A receiver
/// witnessed independently always wins over an enclosing result hint, and
/// ordinary resolution still checks each index, key and value.
fn collection_expectations(
    syntax: &Expression,
    name: &str,
    args: &[crate::ast::CallArgument],
    explicit: bool,
    expected: Option<&SourceType>,
    resolver: &mut Resolver<'_>,
    witnesses: &mut WitnessCache,
) -> Vec<(usize, SourceType)> {
    if explicit || args.iter().any(|arg| arg.label.is_some()) {
        return Vec::new();
    }
    let array_operation = ArrayIntrinsic::from_name(name);
    let list_operation = ListIntrinsic::from_name(name);
    let map_operation = MapIntrinsic::from_name(name);
    let arity = array_operation
        .map(|op| op.arity())
        .or_else(|| list_operation.map(|op| op.arity()))
        .or_else(|| map_operation.map(|op| op.arity()));
    if arity != Some(args.len()) {
        return Vec::new();
    }
    let Some(receiver) = args.first() else {
        return Vec::new();
    };
    let receiver_witness =
        sibling_type_witness(syntax, receiver.expression, resolver, witnesses).cloned();
    let mut hints = Vec::new();

    if let Some(op) = array_operation {
        let preserves_receiver = matches!(
            op,
            ArrayIntrinsic::Reverse | ArrayIntrinsic::Set | ArrayIntrinsic::Swap
        );
        let array_ty = receiver_witness
            .as_ref()
            .or_else(|| preserves_receiver.then_some(expected).flatten());
        if let Some((kind, array)) =
            array_ty.and_then(|kind| kind.as_array().map(|array| (kind, array)))
        {
            if preserves_receiver {
                hints.push((receiver.expression, kind.clone()));
            }
            if matches!(op, ArrayIntrinsic::Set | ArrayIntrinsic::GetOr) {
                hints.push((args[2].expression, array.element().clone()));
            }
        } else if receiver_witness.is_none() && op == ArrayIntrinsic::GetOr {
            if let Some(kind) = expected {
                hints.push((args[2].expression, kind.clone()));
            }
        }
        // A result element type cannot tell us the length of a fixed array.
        return hints;
    }

    if let Some(op) = list_operation {
        let preserves_receiver = !matches!(op, ListIntrinsic::Len | ListIntrinsic::Get);
        let value = match op {
            ListIntrinsic::Push => Some(args[1].expression),
            ListIntrinsic::Set => Some(args[2].expression),
            _ => None,
        };
        let independent_value = value
            .and_then(|index| sibling_type_witness(syntax, index, resolver, witnesses).cloned());
        let list_ty = receiver_witness.clone().or_else(|| {
            // A separately witnessed inserted value can establish the
            // element type even when no outer context exists.
            independent_value
                .as_ref()
                .and_then(SourceType::list)
                .or_else(|| preserves_receiver.then_some(expected).flatten().cloned())
        });
        if let Some((kind, list)) = list_ty
            .as_ref()
            .and_then(|kind| kind.as_list().map(|list| (kind, list)))
        {
            if preserves_receiver {
                hints.push((receiver.expression, kind.clone()));
            }
            if let Some(index) = value {
                hints.push((index, list.element().clone()));
            }
        }
        return hints;
    }

    if let Some(op) = map_operation {
        let preserves_receiver = matches!(op, MapIntrinsic::Set | MapIntrinsic::Remove);
        let has_key = !matches!(
            op,
            MapIntrinsic::Len | MapIntrinsic::Keys | MapIntrinsic::Values
        );
        let has_value = matches!(op, MapIntrinsic::Set | MapIntrinsic::GetOr);
        let independent_key = has_key
            .then(|| sibling_type_witness(syntax, args[1].expression, resolver, witnesses).cloned())
            .flatten();
        let independent_value = has_value
            .then(|| sibling_type_witness(syntax, args[2].expression, resolver, witnesses).cloned())
            .flatten();
        let map_ty = receiver_witness.clone().or_else(|| {
            let value = independent_value
                .as_ref()
                .or_else(|| (op == MapIntrinsic::GetOr).then_some(expected).flatten());
            independent_key
                .as_ref()
                .zip(value)
                .and_then(|(key, value)| SourceType::map(key, value))
                .or_else(|| preserves_receiver.then_some(expected).flatten().cloned())
        });
        if let Some((kind, map)) = map_ty
            .as_ref()
            .and_then(|kind| kind.as_map().map(|map| (kind, map)))
        {
            hints.push((receiver.expression, kind.clone()));
            if has_key {
                hints.push((args[1].expression, map.key().clone()));
            }
            if has_value {
                hints.push((args[2].expression, map.value().clone()));
            }
        } else if receiver_witness.is_none() && op == MapIntrinsic::GetOr {
            if let Some(kind) = expected {
                hints.push((args[2].expression, kind.clone()));
            }
        }
    }
    hints
}

/// Read structural evidence without evaluating calls. Cache both success and
/// failure by node so nested collections cannot repeatedly traverse a subtree.
/// A worklist keeps stack usage independent of the expression's depth.
fn sibling_type_witness<'a>(
    syntax: &Expression,
    index: usize,
    resolver: &mut Resolver<'_>,
    witnesses: &'a mut WitnessCache,
) -> Option<&'a SourceType> {
    enum Work {
        Visit(usize),
        Finish(usize),
    }
    let cached = |witnesses: &'a WitnessCache, index: usize| {
        witnesses.types[index].as_ref().and_then(Option::as_ref)
    };
    let mut work = vec![Work::Visit(index)];
    while let Some(item) = work.pop() {
        match item {
            Work::Visit(index) if witnesses.types[index].is_some() => {}
            Work::Visit(index) => {
                let node = &syntax.nodes()[index].kind;
                work.push(Work::Finish(index));
                match node {
                    ExpressionKind::Group { expression } => work.push(Work::Visit(*expression)),
                    ExpressionKind::Conditional {
                        branches,
                        otherwise,
                    } => {
                        work.push(Work::Visit(*otherwise));
                        work.extend(
                            branches
                                .iter()
                                .rev()
                                .map(|branch| Work::Visit(branch.result)),
                        );
                    }
                    ExpressionKind::UserCall {
                        name,
                        arguments,
                        type_arguments: None,
                        ..
                    } if resolver
                        .names
                        .get(name)
                        .is_some_and(|&id| !resolver.functions[id].type_parameters.is_empty()) =>
                    {
                        work.extend(
                            arguments
                                .iter()
                                .rev()
                                .map(|argument| Work::Visit(argument.expression)),
                        );
                    }
                    ExpressionKind::Field { receiver, .. } => work.push(Work::Visit(*receiver)),
                    ExpressionKind::Index { vector, .. } => work.push(Work::Visit(*vector)),
                    ExpressionKind::Tuple { elements }
                    | ExpressionKind::Array { elements, .. }
                    | ExpressionKind::List { elements, .. } => {
                        work.extend(elements.iter().rev().copied().map(Work::Visit));
                    }
                    ExpressionKind::Map { entries, .. } => {
                        for &(key, value) in entries.iter().rev() {
                            work.push(Work::Visit(value));
                            work.push(Work::Visit(key));
                        }
                    }
                    _ => {}
                }
            }
            Work::Finish(index) => {
                let get = |child: usize| witnesses.types[child].as_ref().and_then(Option::as_ref);
                let homogeneous = |elements: &[usize]| {
                    let (&first, rest) = elements.split_first()?;
                    let first = get(first)?;
                    rest.iter()
                        .all(|&child| get(child) == Some(first))
                        .then_some(first)
                };
                let kind = match &syntax.nodes()[index].kind {
                    ExpressionKind::Group { expression } => get(*expression).cloned(),
                    ExpressionKind::Conditional {
                        branches,
                        otherwise,
                    } => {
                        let fallback = get(*otherwise);
                        fallback
                            .filter(|kind| {
                                branches
                                    .iter()
                                    .all(|branch| get(branch.result) == Some(*kind))
                            })
                            .cloned()
                    }
                    ExpressionKind::UserCall {
                        name,
                        arguments,
                        type_arguments: None,
                        function_span,
                    } if resolver
                        .names
                        .get(name)
                        .is_some_and(|&id| !resolver.functions[id].type_parameters.is_empty()) =>
                    {
                        let function = &resolver.functions[resolver.names[name]];
                        inferred_call_result(
                            function,
                            arguments,
                            get,
                            resolver.registry,
                            *function_span,
                        )
                    }
                    ExpressionKind::Field { receiver, name, .. } => {
                        get(*receiver).and_then(|kind| {
                            kind.as_record()?
                                .fields()
                                .iter()
                                .find(|(field, _)| field == name)
                                .map(|(_, kind)| kind.clone())
                        })
                    }
                    ExpressionKind::Index {
                        vector,
                        index,
                        operator_span,
                        source_literal,
                    } => get(*vector).and_then(|kind| {
                        index_witness(syntax, *index, kind, *operator_span, *source_literal)
                    }),
                    ExpressionKind::Tuple { elements } => elements
                        .iter()
                        .map(|&child| get(child).cloned())
                        .collect::<Option<Vec<_>>>()
                        .and_then(SourceType::tuple),
                    ExpressionKind::Array { elements, .. } if !elements.is_empty() => {
                        homogeneous(elements)
                            .and_then(|member| SourceType::array(member, elements.len()))
                    }
                    ExpressionKind::List { elements, .. } if !elements.is_empty() => {
                        homogeneous(elements).and_then(SourceType::list)
                    }
                    ExpressionKind::Map { entries, .. } if !entries.is_empty() => {
                        let ((key, value), rest) = entries.split_first().expect("nonempty map");
                        get(*key).zip(get(*value)).and_then(|(key, value)| {
                            if rest
                                .iter()
                                .all(|&(k, v)| get(k) == Some(key) && get(v) == Some(value))
                            {
                                SourceType::map(key, value)
                            } else {
                                None
                            }
                        })
                    }
                    _ => direct_syntax_witness(syntax, index, resolver),
                };
                let ordinary = kind.is_some()
                    && match &syntax.nodes()[index].kind {
                        ExpressionKind::Group { expression } => witnesses.ordinary[*expression],
                        ExpressionKind::Tuple { elements }
                        | ExpressionKind::Array { elements, .. }
                        | ExpressionKind::List { elements, .. } => {
                            elements.iter().all(|&child| witnesses.ordinary[child])
                        }
                        ExpressionKind::Map { entries, .. } => {
                            entries.iter().all(|&(key, value)| {
                                witnesses.ordinary[key] && witnesses.ordinary[value]
                            })
                        }
                        ExpressionKind::Field { .. }
                        | ExpressionKind::Index { .. }
                        | ExpressionKind::Conditional { .. }
                        | ExpressionKind::Integers { .. }
                        | ExpressionKind::Vector { .. }
                        | ExpressionKind::Tensor { .. }
                        | ExpressionKind::UserCall {
                            type_arguments: Some(_),
                            ..
                        } => false,
                        ExpressionKind::UserCall { name, .. } => resolver
                            .names
                            .get(name)
                            .is_some_and(|&id| resolver.functions[id].type_parameters.is_empty()),
                        _ => true,
                    };
                witnesses.ordinary[index] = ordinary;
                witnesses.types[index] = Some(kind);
            }
        }
    }
    cached(witnesses, index)
}

/// An implicitly specialized call is a contextual witness only when every
/// argument can be independently typed and the association with the callee's
/// parameters is unambiguous. Do not request a specialization here: this is
/// evidence for the enclosing call, not ordinary call validation.
fn inferred_call_result<'a>(
    function: &FunctionInfo,
    arguments: &[crate::ast::CallArgument],
    mut witness: impl FnMut(usize) -> Option<&'a SourceType>,
    registry: &mut TypeRegistryBuilder,
    span: Span,
) -> Option<SourceType> {
    if arguments.len() != function.parameters.len() {
        // Default arguments require ordinary binding and validation. Do not
        // treat an omitted parameter as a source of independent evidence.
        return None;
    }
    let mut ordered = vec![None; function.parameters.len()];
    let mut named = false;
    for (position, argument) in arguments.iter().enumerate() {
        let index = match &argument.label {
            Some((label, _)) => {
                named = true;
                function.parameters.iter().position(|p| &p.name == label)?
            }
            None if !named => position,
            None => return None,
        };
        if ordered[index].is_some() {
            return None;
        }
        ordered[index] = Some(witness(argument.expression)?);
    }
    let mut inference = Inference::new(function, &[], |_| unreachable!(), span).ok()?;
    for (parameter, actual) in function.parameters.iter().zip(&ordered) {
        inference.infer_argument(parameter, (*actual)?, span).ok()?;
    }
    let bindings = inference.finish(None, span).ok()?;
    // A mismatch in a concrete part of a signature is not checked by
    // generic unification alone. Require exact argument agreement before
    // allowing the speculative result to influence another expression.
    registry.speculate(|registry| {
        for (parameter, actual) in function.parameters.iter().zip(ordered) {
            let expected = substitute(&parameter.kind, &bindings, registry, span).ok()?;
            if &expected != actual? {
                return None;
            }
        }
        substitute(&function.result, &bindings, registry, span).ok()
    })
}

/// A statically known indexed receiver exposes its selected element type even
/// when the index itself needs ordinary type checking. Tuple indices are
/// different: the source must name an in-range literal to establish a field.
fn index_witness(
    syntax: &Expression,
    mut index: usize,
    receiver: &SourceType,
    span: Span,
    source_literal: bool,
) -> Option<SourceType> {
    if let Some(array) = receiver.as_array() {
        return Some(array.element().clone());
    }
    if let Some(list) = receiver.as_list() {
        return Some(list.element().clone());
    }
    if let Some(elements) = receiver.tuple_elements() {
        if !source_literal {
            return None;
        }
        while let ExpressionKind::Group { expression } = syntax.nodes()[index].kind {
            index = expression;
        }
        return match syntax.nodes()[index].kind {
            ExpressionKind::Integer(n) => usize::try_from(n)
                .ok()
                .and_then(|n| elements.get(n))
                .cloned(),
            _ => None,
        };
    }
    if let Some(tensor) = receiver.as_tensor() {
        let (_, inner) = tensor.dimensions().split_first()?;
        return if inner.is_empty() {
            Some(ValueType::Float.into())
        } else {
            crate::numeric::source_tensor::source_shape(inner, span).ok()
        };
    }
    match receiver.as_primitive() {
        Some(ValueType::Integers) => Some(ValueType::Integer.into()),
        Some(ValueType::Vector) => Some(ValueType::Float.into()),
        _ => None,
    }
}

fn direct_syntax_witness(
    syntax: &Expression,
    index: usize,
    resolver: &mut Resolver<'_>,
) -> Option<SourceType> {
    let node = &syntax.nodes()[index];
    match &node.kind {
        ExpressionKind::Integer(_) => Some(ValueType::Integer.into()),
        ExpressionKind::Float(_) => Some(ValueType::Float.into()),
        ExpressionKind::Decimal(_) => Some(ValueType::Decimal.into()),
        ExpressionKind::Boolean(_) => Some(ValueType::Boolean.into()),
        ExpressionKind::String(_) => Some(ValueType::String.into()),
        ExpressionKind::Integers { .. } => Some(ValueType::Integers.into()),
        ExpressionKind::Vector { .. } => Some(ValueType::Vector.into()),
        ExpressionKind::Tensor { kind, .. } => resolver.annotation(kind, node.span).ok(),
        ExpressionKind::Name(name) => lookup(&resolver.scopes, name).map(|b| b.kind.clone()),
        // The explicit annotations on empty literals are independent
        // witnesses even though there is no element node to inspect.
        ExpressionKind::Array {
            empty_element_type: Some(element),
            ..
        } => resolver
            .annotation(element, node.span)
            .ok()
            .and_then(|element| SourceType::array(element, 0)),
        ExpressionKind::List {
            empty_element_type: Some(element),
            ..
        } => resolver
            .annotation(element, node.span)
            .ok()
            .and_then(SourceType::list),
        ExpressionKind::Map {
            empty_types: Some((key, value)),
            ..
        } => resolver
            .annotation(key, node.span)
            .ok()
            .zip(resolver.annotation(value, node.span).ok())
            .and_then(|(key, value)| SourceType::map(key, value)),
        ExpressionKind::Record { name, .. } => resolver
            .layouts
            .get(name)
            .filter(|kind| kind.as_record().is_some())
            .cloned(),
        ExpressionKind::Variant(constructor) => resolver.variant_constructor_type(constructor).ok(),
        ExpressionKind::UserCall {
            name,
            type_arguments,
            function_span,
            ..
        } => {
            let function = &resolver.functions[*resolver.names.get(name)?];
            match type_arguments {
                None if function.type_parameters.is_empty() => Some(function.result.clone()),
                Some(explicit)
                    if !explicit.is_empty() && explicit.len() == function.type_parameters.len() =>
                {
                    // Explicit type annotations and the declared result are a
                    // complete witness without inspecting argument expressions,
                    // resolving a function body or instantiating a specialization.
                    let bindings = explicit
                        .iter()
                        .zip(&function.type_parameters)
                        .map(|(annotation, parameter)| {
                            let kind = resolve_type(
                                resolver.layouts,
                                &annotation.kind,
                                resolver.type_bindings,
                                resolver.registry,
                                annotation.span,
                            )
                            .ok()?;
                            checked_binding(parameter, kind, annotation.span).ok()
                        })
                        .collect::<Option<Vec<_>>>()?;
                    substitute(
                        &function.result,
                        &bindings,
                        resolver.registry,
                        *function_span,
                    )
                    .ok()
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// A literal, resolved binding, or fully declared nominal/call result is a
/// type witness without first specializing another unknown generic call. This
/// pass supplies context, not validation: the ordinary pass still checks
/// every argument, constructor payload, condition and constraint bottom-up.
fn infer_syntax_witnesses(
    syntax: &Expression,
    arguments: &[(usize, &SourceType, Span)],
    resolver: &mut Resolver<'_>,
    witnesses: &mut WitnessCache,
    inference: &mut Inference<'_>,
) -> Result<(), Diagnostic> {
    let mut pending = arguments.to_vec();
    let mut cursor = 0;
    while let Some(&(index, template, span)) = pending.get(cursor) {
        cursor += 1;
        if !template.has_parameter() {
            continue;
        }
        let node = &syntax.nodes()[index];
        // Preserve the previous left-to-right structural projection order.
        // Fully formed argument containers are walked child by child rather
        // than selecting a later witness over earlier contextual evidence.
        let actual = match (&node.kind, template) {
            // A bare type parameter can stand for the complete aggregate.
            // Structural projection cannot infer it from individual child
            // positions, because there is no corresponding template shape.
            (_, SourceType::Parameter(_)) => {
                sibling_type_witness(syntax, index, resolver, witnesses)
            }
            (
                ExpressionKind::Group { .. }
                | ExpressionKind::Conditional { .. }
                | ExpressionKind::Tuple { .. },
                _,
            ) => None,
            (ExpressionKind::List { elements, .. } | ExpressionKind::Array { elements, .. }, _)
                if !elements.is_empty() =>
            {
                None
            }
            (ExpressionKind::Map { entries, .. }, _) if !entries.is_empty() => None,
            _ => sibling_type_witness(syntax, index, resolver, witnesses),
        };
        if let Some(actual) = actual {
            // A later context-free witness cannot replace an earlier hint.
            // Inference of actual arguments still diagnoses all conflicts.
            inference.unify(template, actual, node.span, true)?;
        } else {
            project_context(&node.kind, template, |child, kind| {
                pending.push((child, kind, span));
            });
        }
        if inference.inferred.iter().all(Option::is_some) {
            break;
        }
    }
    Ok(())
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
fn collection_result_expectations(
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
                    ArrayIntrinsic::Fill => {}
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
