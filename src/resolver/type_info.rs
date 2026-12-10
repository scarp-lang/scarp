use super::*;
use crate::types::{
    FunctionEffect, TypeKind, TypeRegistry, TypeRegistryBuilder, TypeRegistryError,
};
use std::collections::{hash_map::Entry as HashEntry, BTreeMap, HashMap};

#[derive(Debug, Default, Clone)]
pub(super) struct ProgramTypes {
    registry: TypeRegistry,
    bindings: Vec<TypeId>,
    functions: Vec<TypeId>,
    builtins: BTreeMap<(Builtin, usize), TypeId>,
    inline_calls: HashMap<InlineSignature, TypeId>,
    numeric_calls: HashMap<Box<[TypeId]>, TypeId>,
    bigint_tuples: BTreeMap<BigIntTupleIntrinsic, TypeId>,
    input: BTreeMap<crate::input::IoBuiltin, TypeId>,
}

/// Overloaded fixed-width and immutable collection calls use the exact
/// argument and result shapes, not the intrinsic's name, as their signature.
/// The inline key avoids repeated allocation for the common small arities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct InlineSignature {
    first: TypeId,
    second: Option<TypeId>,
    third: Option<TypeId>,
    result: TypeId,
}

impl InlineSignature {
    fn resolved(expression: &ResolvedExpression, index: usize) -> Self {
        let ExpressionKind::UserCall { arguments, .. } = &expression.syntax.nodes()[index].kind
        else {
            unreachable!("resolved inline intrinsic must be a call");
        };
        let (first, second, third) = match arguments.as_slice() {
            [first] => (first, None, None),
            [first, second] => (first, Some(second), None),
            [first, second, third] => (first, Some(second), Some(third)),
            _ => unreachable!("fixed and collection intrinsics have one to three arguments"),
        };
        Self {
            first: expression.types[first.expression],
            second: second.map(|arg| expression.types[arg.expression]),
            third: third.map(|arg| expression.types[arg.expression]),
            result: expression.types[index],
        }
    }

    fn into_kind(self) -> TypeKind {
        TypeKind::Function {
            parameters: std::iter::once(self.first)
                .chain(self.second)
                .chain(self.third)
                .collect(),
            result: self.result,
            effect: FunctionEffect::Pure,
        }
    }
}

/// The key starts with the result and retains argument order and arity. All
/// current numeric calls fit the stack buffer (conv2d backward uses eleven
/// operands). Admit future wider calls without hard-coding a type-system cap.
fn with_numeric_signature<R>(
    expression: &ResolvedExpression,
    index: usize,
    arguments: &[crate::ast::CallArgument],
    use_key: impl FnOnce(&[TypeId]) -> R,
) -> R {
    const INLINE_TYPES: usize = 12;
    let types = || {
        std::iter::once(expression.types[index]).chain(
            arguments
                .iter()
                .map(|argument| expression.types[argument.expression]),
        )
    };
    if arguments.len() < INLINE_TYPES {
        let mut key = [ValueType::Unit.id(); INLINE_TYPES];
        for (slot, kind) in key.iter_mut().zip(types()) {
            *slot = kind;
        }
        use_key(&key[..arguments.len() + 1])
    } else {
        use_key(&types().collect::<Vec<_>>())
    }
}

/// Tensor operators share the resolved kernel representation but are not
/// named calls. Graph forms also stay distinct: they capture source
/// expressions rather than passing ordinary evaluated arguments.
fn numeric_arguments<'a>(
    call: Option<&ResolvedCall>,
    syntax: &'a ExpressionKind,
) -> Option<&'a [crate::ast::CallArgument]> {
    match (call, syntax) {
        (
            Some(
                ResolvedCall::Tensor(_)
                | ResolvedCall::TensorOptimizer(_)
                | ResolvedCall::ScalarUnary(_),
            ),
            ExpressionKind::UserCall { arguments, .. },
        ) => Some(arguments),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpressionContext {
    Entry,
    FunctionBody {
        function: usize,
    },
    ParameterDefault {
        function: usize,
        parameter: usize,
    },
    Contract {
        function: usize,
        contract: usize,
        postcondition: bool,
    },
}

#[derive(Clone, Copy)]
pub struct TypedExpression<'a> {
    expression: &'a ResolvedExpression,
    types: &'a ProgramTypes,
    context: ExpressionContext,
}
#[derive(Debug, Clone, Copy)]
pub struct TypedNode<'a> {
    pub index: usize,
    pub syntax: &'a ExpressionKind,
    pub span: Span,
    pub kind: TypeId,
    pub call_signature: Option<TypeId>,
}
impl TypedExpression<'_> {
    pub fn context(&self) -> ExpressionContext {
        self.context
    }
    pub fn span(&self) -> Span {
        self.expression.syntax.nodes()[self.expression.syntax.root()].span
    }
    pub fn root_type(&self) -> TypeId {
        self.expression.types[self.expression.syntax.root()]
    }
    pub fn nodes(&self) -> impl Iterator<Item = TypedNode<'_>> {
        self.expression
            .syntax
            .nodes()
            .iter()
            .enumerate()
            .map(|(index, node)| {
                let call_signature = match self.expression.calls[index] {
                    Some(ResolvedCall::User { function, .. }) => {
                        if let Some(NodeMetadata::GenericCall(signature)) =
                            self.expression.node_metadata.get(&index)
                        {
                            Some(*signature)
                        } else {
                            self.types.functions.get(function).copied()
                        }
                    }
                    Some(ResolvedCall::Builtin(builtin)) => {
                        let ExpressionKind::UserCall { arguments, .. } = &node.kind else {
                            unreachable!("resolved builtin must be a call");
                        };
                        self.types
                            .builtins
                            .get(&(builtin, arguments.len()))
                            .copied()
                    }
                    Some(ResolvedCall::Io(input)) => self.types.input.get(&input).copied(),
                    Some(ResolvedCall::BigIntTuple(op)) => {
                        self.types.bigint_tuples.get(&op).copied()
                    }
                    Some(
                        ResolvedCall::FixedCast(_)
                        | ResolvedCall::FixedIntrinsic(_)
                        | ResolvedCall::Array(_)
                        | ResolvedCall::List(_)
                        | ResolvedCall::Map(_),
                    ) => self
                        .types
                        .inline_calls
                        .get(&InlineSignature::resolved(self.expression, index))
                        .copied(),
                    Some(
                        ResolvedCall::Tensor(_)
                        | ResolvedCall::TensorOptimizer(_)
                        | ResolvedCall::ScalarUnary(_),
                    ) => numeric_arguments(self.expression.calls[index].as_ref(), &node.kind)
                        .and_then(|arguments| {
                            with_numeric_signature(self.expression, index, arguments, |key| {
                                self.types.numeric_calls.get(key).copied()
                            })
                        }),
                    Some(
                        ResolvedCall::ScalarGraph(_)
                        | ResolvedCall::TensorGraph(_)
                        | ResolvedCall::Native(_),
                    ) => None,
                    None => None,
                };
                TypedNode {
                    index,
                    syntax: &node.kind,
                    span: node.span,
                    kind: self.expression.types[index],
                    call_signature,
                }
            })
    }
}

/// The expression operands shared by typed inspection, type interning,
/// generic expansion accounting, and call-graph discovery. List expressionless
/// operations explicitly so a new operation cannot silently skip those passes.
pub(super) fn operation_expressions(
    operation: &ResolvedOperation,
) -> impl Iterator<Item = &ResolvedExpression> {
    let (direct, arguments): ([Option<&ResolvedExpression>; 2], &[ResolvedArgument]) =
        match &operation.kind {
            ResolvedStatement::Return { value } => ([value.as_ref(), None], &[]),
            ResolvedStatement::Call { expression } => ([Some(expression), None], &[]),
            ResolvedStatement::RepeatInit { count, .. } => ([Some(count), None], &[]),
            ResolvedStatement::Assert { condition, .. }
            | ResolvedStatement::JumpIfFalse { condition, .. } => ([Some(condition), None], &[]),
            ResolvedStatement::Store { value, .. }
            | ResolvedStatement::Propagate { value, .. }
            | ResolvedStatement::Destructure { value, .. }
            | ResolvedStatement::Match { value, .. }
            | ResolvedStatement::MatchLiteral { value, .. }
            | ResolvedStatement::Update { value, .. }
            | ResolvedStatement::TupleSet { value, .. } => ([Some(value), None], &[]),
            ResolvedStatement::ArraySet { index, value, .. } => {
                ([Some(index.as_ref()), Some(value)], &[])
            }
            ResolvedStatement::Output { arguments, .. } => ([None, None], arguments),
            ResolvedStatement::RepeatGuard { .. }
            | ResolvedStatement::RepeatNext { .. }
            | ResolvedStatement::LoopControl { .. }
            | ResolvedStatement::Retire { .. }
            | ResolvedStatement::Jump { .. } => ([None, None], &[]),
        };
    direct
        .into_iter()
        .flatten()
        .chain(arguments.iter().filter_map(|argument| match argument {
            ResolvedArgument::Expression(expression) => Some(expression),
            _ => None,
        }))
}

fn expressions(
    program: &ResolvedProgram,
    function_count: usize,
) -> impl Iterator<Item = (ExpressionContext, &ResolvedExpression)> {
    let entry = program
        .statements
        .iter()
        .flat_map(operation_expressions)
        .map(|expression| (ExpressionContext::Entry, expression));
    entry.chain(
        program.functions[..function_count]
            .iter()
            .enumerate()
            .flat_map(|(function, body)| {
                let defaults =
                    body.defaults
                        .iter()
                        .enumerate()
                        .filter_map(move |(parameter, expression)| {
                            expression.as_ref().map(|expression| {
                                (
                                    ExpressionContext::ParameterDefault {
                                        function,
                                        parameter,
                                    },
                                    expression,
                                )
                            })
                        });
                let contracts = body
                    .contracts
                    .iter()
                    .enumerate()
                    .map(move |(contract, value)| {
                        (
                            ExpressionContext::Contract {
                                function,
                                contract,
                                postcondition: value.postcondition,
                            },
                            &value.expression,
                        )
                    });
                let statements =
                    body.statements
                        .iter()
                        .flat_map(operation_expressions)
                        .map(move |expression| {
                            (ExpressionContext::FunctionBody { function }, expression)
                        });
                defaults.chain(contracts).chain(statements)
            }),
    )
}

impl ResolvedProgram {
    pub fn type_registry(&self) -> &TypeRegistry {
        &self.type_info.registry
    }
    pub fn binding_type_ids(&self) -> &[TypeId] {
        &self.type_info.bindings
    }
    pub fn function_type_id(&self, function: usize) -> Option<TypeId> {
        self.type_info.functions[..self.source_function_count]
            .get(function)
            .copied()
    }
    pub fn function_binding_type_ids(&self, function: usize) -> Option<&[TypeId]> {
        self.functions[..self.source_function_count]
            .get(function)
            .map(|body| body.slot_types.as_slice())
    }
    /// Return the signature of the smallest observed arity of this builtin.
    /// Fixed-arity builtins always have at most one signature.
    pub fn builtin_type_id(&self, builtin: Builtin) -> Option<TypeId> {
        self.type_info
            .builtins
            .range((builtin, 0)..=(builtin, usize::MAX))
            .next()
            .map(|(_, &id)| id)
    }

    /// Return the concrete signature for a builtin call of the given arity.
    pub fn builtin_type_id_for_arity(&self, builtin: Builtin, arity: usize) -> Option<TypeId> {
        self.type_info.builtins.get(&(builtin, arity)).copied()
    }
    // Plan order: entry operations, then each function's defaults, contracts and
    // body. Node indices are local postorder indices within one expression.
    pub fn typed_expressions(&self) -> impl Iterator<Item = TypedExpression<'_>> {
        expressions(self, self.source_function_count).map(|(context, expression)| TypedExpression {
            expression,
            types: &self.type_info,
            context,
        })
    }
}

pub(super) fn failure(error: TypeRegistryError, span: Span) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::TypeComplexity, span, error.to_string()).with_help(
        "reduce semantic type/signature complexity or adjust TypeLimits in the embedding compiler",
    )
}

pub(super) fn build(
    program: &ResolvedProgram,
    mut registry: TypeRegistryBuilder,
) -> Result<ProgramTypes, Diagnostic> {
    let mut functions = Vec::with_capacity(program.metadata.len());
    for function in &program.metadata {
        let signature = TypeKind::Function {
            parameters: function
                .parameters
                .iter()
                .map(|parameter| {
                    parameter
                        .kind
                        .intern(&mut registry)
                        .map_err(|e| failure(e, parameter.span))
                })
                .collect::<Result<Vec<_>, _>>()?
                .into(),
            result: function
                .result
                .intern(&mut registry)
                .map_err(|e| failure(e, function.span))?,
            effect: if function.pure {
                FunctionEffect::Pure
            } else {
                FunctionEffect::Impure
            },
        };
        let id = registry
            .intern(signature)
            .map_err(|error| failure(error, function.span))?;
        functions.push(id);
    }
    let mut builtins = BTreeMap::new();
    let mut inline_calls = HashMap::new();
    let mut numeric_calls = HashMap::<Box<[TypeId]>, TypeId>::new();
    let mut bigint_tuples = BTreeMap::new();
    let mut input = BTreeMap::new();
    for (_, expression) in expressions(program, program.functions.len()) {
        for (index, call) in expression.calls.iter().enumerate() {
            let node = &expression.syntax.nodes()[index];
            let span = node.span;
            if let Some(arguments) = numeric_arguments(call.as_ref(), &node.kind) {
                with_numeric_signature(expression, index, arguments, |key| {
                    if !numeric_calls.contains_key(key) {
                        let id = registry
                            .intern(TypeKind::Function {
                                parameters: key[1..].into(),
                                result: key[0],
                                effect: FunctionEffect::Pure,
                            })
                            .map_err(|error| failure(error, span))?;
                        numeric_calls.insert(key.into(), id);
                    }
                    Ok(())
                })?;
                continue;
            }
            match call {
                Some(ResolvedCall::Io(builtin)) => {
                    if let std::collections::btree_map::Entry::Vacant(entry) = input.entry(*builtin)
                    {
                        let id = registry
                            .intern(TypeKind::Function {
                                parameters: vec![ValueType::String.id(); builtin.arity()].into(),
                                result: expression.types[index],
                                effect: FunctionEffect::Impure,
                            })
                            .map_err(|error| failure(error, span))?;
                        entry.insert(id);
                    }
                }
                Some(ResolvedCall::BigIntTuple(op)) => {
                    if let std::collections::btree_map::Entry::Vacant(entry) =
                        bigint_tuples.entry(*op)
                    {
                        let id = registry
                            .intern(TypeKind::Function {
                                parameters: vec![ValueType::BigInt.id(); op.arity()].into(),
                                result: expression.types[index],
                                effect: FunctionEffect::Pure,
                            })
                            .map_err(|error| failure(error, span))?;
                        entry.insert(id);
                    }
                }
                Some(ResolvedCall::Builtin(builtin)) => {
                    let ExpressionKind::UserCall { arguments, .. } =
                        &expression.syntax.nodes()[index].kind
                    else {
                        unreachable!("resolved builtin must be a call");
                    };
                    let arity = arguments.len();
                    if let std::collections::btree_map::Entry::Vacant(entry) =
                        builtins.entry((*builtin, arity))
                    {
                        let id = builtin
                            .intern_signature_for_arity(&mut registry, arity)
                            .map_err(|error| failure(error, span))?;
                        entry.insert(id);
                    }
                }
                Some(
                    ResolvedCall::FixedCast(_)
                    | ResolvedCall::FixedIntrinsic(_)
                    | ResolvedCall::Array(_)
                    | ResolvedCall::List(_)
                    | ResolvedCall::Map(_),
                ) => {
                    let signature = InlineSignature::resolved(expression, index);
                    if let HashEntry::Vacant(entry) = inline_calls.entry(signature) {
                        let id = registry
                            .intern(signature.into_kind())
                            .map_err(|error| failure(error, span))?;
                        entry.insert(id);
                    }
                }
                _ => {}
            }
        }
    }
    let bindings = program
        .slot_types
        .iter()
        .map(|kind| {
            kind.intern(&mut registry)
                .map_err(|e| failure(e, Span::default()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ProgramTypes {
        registry: registry.finish(),
        bindings,
        functions,
        builtins,
        inline_calls,
        numeric_calls,
        bigint_tuples,
        input,
    })
}
