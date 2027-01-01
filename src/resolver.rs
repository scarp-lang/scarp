//! Resolve lexical names into an immutable, flat execution plan.

use std::collections::HashMap;

mod argument_lookup;
mod callable;
mod functions;
mod generics;
mod nominal;
mod patterns;
mod records;
pub(crate) mod retirement;
mod variants;
pub(crate) use variants::MatchTarget;
mod type_info;
mod unevaluated;

use crate::types::{SourceType, TypeConstraint, TypeId, TypeLimits, TypeRegistryBuilder};
pub use callable::{
    CallableBindError, CallableCatalog, CallableSlot, CallableSlotError, CallableSlotInvokeError,
    HostArguments, NamedCallableRef,
};
pub use type_info::{ExpressionContext, TypedExpression, TypedNode};
#[cfg(test)]
mod retirement_audit;
use argument_lookup::CallParameterLookup;
use functions::{build_call_graph, resolve_function};

use crate::{
    ast::{
        AssignmentOperator, BinaryOperator, BindingPattern, Expression, ExpressionKind,
        FunctionDeclaration, OutputTarget, PatternKind, PrintArgument, Program, Statement,
        MAX_FUNCTION_PARAMETERS,
    },
    diagnostics::{Diagnostic, DiagnosticKind, Span},
    native_platform::{NativeIntrinsic, NativeProfile, NativeValueOp},
    numeric::Builtin,
    parser::MAX_BLOCK_DEPTH,
    value::{type_mismatch, ValueType},
};

/// An immutable executable program produced by name resolution.
/// Its private storage plan cannot be changed independently of its expressions.
#[derive(Debug, Clone)]
pub struct ResolvedProgram {
    pub(crate) statements: Vec<ResolvedOperation>,
    pub(crate) retirement: Option<std::sync::Arc<retirement::RetirementPlan>>,
    slot_types: Vec<SourceType>,
    statement_count: usize,
    pub(crate) functions: Vec<ResolvedFunction>,
    metadata: Vec<FunctionInfo>,
    source_function_count: usize,
    type_info: type_info::ProgramTypes,
}

impl ResolvedProgram {
    /// Source-ordered function metadata, produced without executing user code.
    pub fn functions(&self) -> &[FunctionInfo] {
        &self.metadata[..self.source_function_count]
    }

    pub(crate) fn function_metadata(&self, id: usize) -> &FunctionInfo {
        &self.metadata[id]
    }
    /// Number of private, concrete generic function bodies retained for execution.
    pub fn generic_specialization_count(&self) -> usize {
        self.functions.len() - self.source_function_count
    }

    /// Number of executable operations, including branch guards and declarations,
    /// excluding block containers and unconditional bookkeeping jumps.
    pub fn statement_count(&self) -> usize {
        self.statement_count
    }

    /// Number of distinct storage slots required by one execution.
    pub fn binding_count(&self) -> usize {
        self.slot_types.len()
    }

    /// Inferred types in declaration/slot order, including declarations in blocks.
    pub fn binding_types(&self) -> &[SourceType] {
        &self.slot_types
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedOperation {
    pub kind: ResolvedStatement,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub(crate) enum ResolvedStatement {
    Return {
        value: Option<ResolvedExpression>,
    },
    Call {
        expression: ResolvedExpression,
    },
    Assert {
        condition: ResolvedExpression,
        message: Option<String>,
    },
    RepeatInit {
        count: ResolvedExpression,
        count_slot: usize,
        index_slot: usize,
    },
    RepeatGuard {
        count_slot: usize,
        index_slot: usize,
        target: usize,
    },
    RepeatNext {
        index_slot: usize,
    },
    LoopControl {
        target: usize,
        // Slots belonging to scopes exited by this control transfer.
        retire: Vec<usize>,
    },
    // Compiler-planned retirement: no source syntax or runtime graph traversal.
    Retire {
        slots: Vec<usize>,
    },
    JumpIfFalse {
        condition: ResolvedExpression,
        target: usize,
    },
    Jump {
        target: usize,
    },
    Store {
        slot: usize,
        value: ResolvedExpression,
    },
    /// Evaluate a checked Option/Result once, binding its success payload or
    /// returning a typed absence/error through the normal function completion.
    Propagate {
        slot: usize,
        value: ResolvedExpression,
        plan: PropagationPlan,
    },
    Match {
        value: ResolvedExpression,
        dispatch: Box<[MatchTarget]>,
    },
    /// Bounded exact integer/text cases with a mandatory fallback for an
    /// open-ended scalar domain. No unchecked payload or pattern evaluation.
    MatchLiteral {
        value: ResolvedExpression,
        cases: Box<[(crate::ast::MatchLiteral, usize)]>,
        otherwise: usize,
    },
    /// Compiler-verified tuple/array shape with one initializer evaluation.
    Destructure {
        steps: Vec<DestructureStep>,
        value: ResolvedExpression,
    },
    Update {
        slot: usize,
        operator: BinaryOperator,
        value: ResolvedExpression,
        operator_span: Span,
    },
    /// Replace one member of a var tuple by constructing a new immutable tuple.
    TupleSet {
        slot: usize,
        index: usize,
        value: ResolvedExpression,
        index_span: Span,
    },
    Output {
        arguments: Vec<ResolvedArgument>,
        target: OutputTarget,
        newline: bool,
    },
}

#[derive(Debug, Clone)]
pub(crate) enum DestructureStep {
    Tuple(usize),
    Array(usize),
    Record(Box<[usize]>),
    Bind(usize),
    Discard,
}

#[derive(Debug, Clone)]
pub(crate) enum ResolvedArgument {
    String(String),
    Expression(ResolvedExpression),
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedExpression {
    pub syntax: Expression,
    pub slots: Vec<Option<usize>>,
    // Only present when a compile-time-only operand can differ from slots.
    runtime_reads: Option<Box<[usize]>>,
    pub kind: SourceType,
    pub types: Vec<TypeId>,
    pub calls: Vec<Option<ResolvedCall>>,
    pub node_metadata: std::collections::BTreeMap<usize, NodeMetadata>,
}

impl ResolvedExpression {
    fn runtime_read_slots(&self) -> impl Iterator<Item = usize> + '_ {
        let (syntax_slots, filtered) = match self.runtime_reads.as_deref() {
            Some(reads) => (&[][..], reads),
            None => (self.slots.as_slice(), &[][..]),
        };
        syntax_slots.iter().flatten().chain(filtered).copied()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PropagationPlan {
    pub outer: SourceType,
    pub success_tag: u8,
    pub failure_tag: u8,
}

#[derive(Debug, Clone)]
pub(crate) enum NodeMetadata {
    /// Substituted signature for calls in an abstract generic body.
    GenericCall(TypeId),
    Record {
        kind: SourceType,
        order: Box<[usize]>,
    },
    Field(usize),
    Variant {
        kind: SourceType,
        tag: u8,
    },
    /// Canonical Option result type for a collection lookup.
    CollectionOption(SourceType),
}

/// Pure queries on immutable fixed-size arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArrayIntrinsic {
    Fill,
    Len,
    Concat,
    Get,
    GetOr,
    Set,
    Reverse,
    Swap,
}

impl ArrayIntrinsic {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "array_fill" => Some(Self::Fill),
            "array_len" => Some(Self::Len),
            "array_concat" => Some(Self::Concat),
            "array_get" => Some(Self::Get),
            "array_get_or" => Some(Self::GetOr),
            "array_set" => Some(Self::Set),
            "array_reverse" => Some(Self::Reverse),
            "array_swap" => Some(Self::Swap),
            _ => None,
        }
    }

    pub(crate) fn arity(self) -> usize {
        match self {
            Self::Len | Self::Reverse => 1,
            Self::Fill | Self::Concat | Self::Get => 2,
            Self::GetOr | Self::Set | Self::Swap => 3,
        }
    }
}

/// Pure persistent-list operations. All update forms return a fresh typed
/// snapshot, preserving any aliases to the original immutable list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ListIntrinsic {
    Push,
    Get,
    Set,
    Remove,
    Len,
    Reverse,
    Swap,
}
impl ListIntrinsic {
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "list_push" => Self::Push,
            "list_get" => Self::Get,
            "list_set" => Self::Set,
            "list_remove" => Self::Remove,
            "list_len" => Self::Len,
            "list_reverse" => Self::Reverse,
            "list_swap" => Self::Swap,
            _ => return None,
        })
    }
    pub(crate) fn arity(self) -> usize {
        match self {
            Self::Push | Self::Get | Self::Remove => 2,
            Self::Set | Self::Swap => 3,
            Self::Len | Self::Reverse => 1,
        }
    }
}

/// Bounded pure map operations; mutation always produces a new snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MapIntrinsic {
    Len,
    Keys,
    Values,
    Contains,
    Get,
    GetOr,
    Set,
    Remove,
}
impl MapIntrinsic {
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "map_len" => Self::Len,
            "map_keys" => Self::Keys,
            "map_values" => Self::Values,
            "map_contains" => Self::Contains,
            "map_get" => Self::Get,
            "map_get_or" => Self::GetOr,
            "map_set" => Self::Set,
            "map_remove" => Self::Remove,
            _ => return None,
        })
    }

    pub(crate) fn arity(self) -> usize {
        match self {
            Self::Len | Self::Keys | Self::Values => 1,
            Self::Contains | Self::Get | Self::Remove => 2,
            Self::GetOr | Self::Set => 3,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum ResolvedCall {
    User {
        function: usize,
        /// Parameter indices in the original explicit-argument order.
        parameters: Vec<usize>,
    },
    Builtin(Builtin),
    /// Canonical static type text; the operand is never evaluated.
    TypeOf {
        text: String,
        signature: TypeId,
    },
    BigIntTuple(BigIntTupleIntrinsic),
    Array(ArrayIntrinsic),
    List(ListIntrinsic),
    Tensor(crate::numeric::source_tensor::TensorCall),
    TensorOptimizer(crate::numeric::source_optimizer::TensorOptimizer),
    ScalarUnary(crate::numeric::autodiff::Unary),
    FixedCast(ValueType),
    FixedIntrinsic(crate::value::fixed_integer::intrinsics::Intrinsic),
    ScalarGraph(std::sync::Arc<crate::numeric::source_autodiff::ScalarGraph>),
    TensorGraph(std::sync::Arc<crate::numeric::tensor_graph::TensorGraph>),
    Map(MapIntrinsic),
    Io(crate::input::IoBuiltin),
    Native(NativeIntrinsic),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BigIntTupleIntrinsic {
    DivMod,
    ExtendedGcd,
    Crt,
}

impl BigIntTupleIntrinsic {
    fn named(name: &str) -> Option<Self> {
        Some(match name {
            "bigint_divmod" => Self::DivMod,
            "bigint_extended_gcd" => Self::ExtendedGcd,
            "bigint_crt" => Self::Crt,
            _ => return None,
        })
    }

    pub(crate) fn arity(self) -> usize {
        match self {
            Self::DivMod | Self::ExtendedGcd => 2,
            Self::Crt => 4,
        }
    }

    fn result_arity(self) -> usize {
        match self {
            Self::DivMod | Self::Crt => 2,
            Self::ExtendedGcd => 3,
        }
    }
}

pub(crate) fn is_builtin_name(name: &str) -> bool {
    use crate::numeric::source_autodiff;
    name == "type_of"
        || name == "address_of"
        || BigIntTupleIntrinsic::named(name).is_some()
        || crate::value::fixed_integer::named_cast(name).is_some()
        || crate::value::fixed_integer::intrinsics::Intrinsic::named(name).is_some()
        || name == source_autodiff::VALUE_GRAD
        || name == source_autodiff::VALUE_GRAD_MANY
        || crate::numeric::tensor_graph::GradientCall::named(name).is_some()
        || crate::numeric::source_optimizer::TensorOptimizer::named(name).is_some()
        || source_autodiff::named_unary(name).is_some()
        || ArrayIntrinsic::from_name(name).is_some()
        || ListIntrinsic::from_name(name).is_some()
        || MapIntrinsic::from_name(name).is_some()
        || crate::input::IoBuiltin::from_name(name).is_some()
        || Builtin::from_name(name).is_some()
        || crate::numeric::source_tensor::TensorCall::named(name).is_some()
}

/// Static function signature and call-graph information. Spans are source bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionInfo {
    pub name: String,
    pub span: Span,
    pub type_parameters: Vec<crate::ast::GenericParameter>,
    pub parameters: Vec<ParameterInfo>,
    pub result: SourceType,
    pub pure: bool,
    pub contracts: Vec<ContractInfo>,
    pub callees: Vec<String>,
    pub recursive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParameterInfo {
    pub name: String,
    pub kind: SourceType,
    pub span: Span,
    pub default: Option<Span>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractInfo {
    pub postcondition: bool,
    pub span: Span,
}

pub(crate) fn write_type_parameters(
    output: &mut impl std::io::Write,
    parameters: &[crate::ast::GenericParameter],
) -> std::io::Result<()> {
    if parameters.is_empty() {
        return Ok(());
    }
    write!(output, "<")?;
    for (index, parameter) in parameters.iter().enumerate() {
        if index != 0 {
            write!(output, ", ")?;
        }
        write!(output, "{}", parameter.name)?;
        if let Some(constraint) = parameter.constraint {
            write!(output, ": {constraint}")?;
        }
    }
    write!(output, ">")
}

/// Deterministic human-readable static function information. Does not execute.
pub fn write_function_insight(
    program: &ResolvedProgram,
    output: &mut impl std::io::Write,
) -> std::io::Result<()> {
    writeln!(output, "Scarp function insight 1")?;
    for function in program.functions() {
        write!(
            output,
            "{} funcra {}",
            if function.pure { "pure" } else { "impure" },
            function.name
        )?;
        write_type_parameters(output, &function.type_parameters)?;
        write!(output, "(")?;
        for (index, parameter) in function.parameters.iter().enumerate() {
            if index > 0 {
                write!(output, ", ")?;
            }
            write!(output, "{}: {}", parameter.name, parameter.kind)?;
            if let Some(span) = parameter.default {
                write!(output, " = default@{}..{}", span.start, span.end)?;
            }
        }
        writeln!(
            output,
            ") -> {} [{}..{}]",
            function.result, function.span.start, function.span.end
        )?;
        for parameter in &function.parameters {
            writeln!(
                output,
                "  parameter {} [{}..{}]",
                parameter.name, parameter.span.start, parameter.span.end
            )?;
        }
        for contract in &function.contracts {
            writeln!(
                output,
                "  {} [{}..{}]",
                if contract.postcondition {
                    "ensures"
                } else {
                    "needs"
                },
                contract.span.start,
                contract.span.end
            )?;
        }
        writeln!(
            output,
            "  callees: {}",
            if function.callees.is_empty() {
                "-".into()
            } else {
                function.callees.join(", ")
            }
        )?;
        writeln!(output, "  recursive: {}", function.recursive)?;
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedFunction {
    pub statements: Vec<ResolvedOperation>,
    pub retirement: Option<std::sync::Arc<retirement::RetirementPlan>>,
    pub slots: usize,
    pub slot_types: Vec<TypeId>,
    pub defaults: Vec<Option<ResolvedExpression>>,
    pub contracts: Vec<ResolvedContract>,
    pub result_slot: Option<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedContract {
    pub postcondition: bool,
    pub expression: ResolvedExpression,
    pub span: Span,
}

struct Binding {
    slot: usize,
    declaration: Span,
    mutable: bool,
    kind: SourceType,
    repeat_index: bool,
    parameter: bool,
}
type Scope = HashMap<String, Binding>;

/// Resolve a syntax tree. Inner declarations can shadow outer names, but never
/// reuse a slot, and never escape their lexical block.
pub fn resolve(program: Program) -> Result<ResolvedProgram, Diagnostic> {
    resolve_with_type_limits(program, TypeLimits::default())
}

pub fn resolve_with_type_limits(
    program: Program,
    limits: TypeLimits,
) -> Result<ResolvedProgram, Diagnostic> {
    let mut resolved = resolve_for_target(program, limits, NativeProfile::Scalar)?;
    retirement::plan(&mut resolved);
    Ok(resolved)
}

pub(crate) fn resolve_native(
    program: Program,
    profile: NativeProfile,
) -> Result<ResolvedProgram, Diagnostic> {
    resolve_for_target(program, TypeLimits::default(), profile)
}

fn resolve_for_target(
    program: Program,
    limits: TypeLimits,
    profile: NativeProfile,
) -> Result<ResolvedProgram, Diagnostic> {
    let mut registry =
        TypeRegistryBuilder::new(limits).map_err(|e| type_info::failure(e, Span::default()))?;
    let mut declarations = Vec::new();
    let mut generic_bindings = Vec::new();
    let mut statements = Vec::new();
    let mut metadata: Vec<FunctionInfo> = Vec::new();
    let mut names: HashMap<String, usize> = HashMap::new();
    let layouts = nominal::collect(&program.statements, &mut registry)?;
    for statement in program.statements {
        if matches!(
            statement,
            Statement::Import { .. } | Statement::Export { .. }
        ) {
            return Err(Diagnostic::new(
                DiagnosticKind::ModuleSyntax,
                statement.span(),
                "module declarations require an explicit source loader",
            )
            .with_help("use modules::compile_with_loader or modules::compile_file"));
        }
        if let Statement::Function(function) = statement {
            check_name(&function.name, function.name_span)?;
            if function.name == "repeat" {
                return Err(Diagnostic::new(
                    DiagnosticKind::FunctionDefinition,
                    function.name_span,
                    "repeat cannot name a function because it starts a loop statement",
                ));
            }
            if let Some(&previous) = names.get(&function.name) {
                return Err(Diagnostic::new(
                    DiagnosticKind::FunctionDefinition,
                    function.name_span,
                    format!("function {:?} is already declared", function.name),
                )
                .with_related(metadata[previous].span, "the first definition is here"));
            }
            if metadata.len() >= 4096 || function.parameters.len() > MAX_FUNCTION_PARAMETERS {
                return Err(Diagnostic::new(
                    DiagnosticKind::FunctionDefinition,
                    function.span,
                    format!("function declarations exceed 4096 functions or {MAX_FUNCTION_PARAMETERS} parameters per function"),
                ));
            }
            let bindings = generics::declare(
                metadata.len(),
                &function.type_parameters,
                &mut registry,
                function.name_span,
            )?;
            let result = generics::resolve_type(
                &layouts,
                &function.result,
                &bindings,
                &mut registry,
                function.name_span,
            )?;
            names.insert(function.name.clone(), metadata.len());
            metadata.push(FunctionInfo {
                name: function.name.clone(),
                span: function.span,
                type_parameters: function.type_parameters.clone(),
                parameters: function
                    .parameters
                    .iter()
                    .map(|p| {
                        Ok(ParameterInfo {
                            name: p.name.clone(),
                            kind: generics::resolve_type(
                                &layouts,
                                &p.kind,
                                &bindings,
                                &mut registry,
                                p.span,
                            )?,
                            span: p.span,
                            default: p.default.as_ref().map(|e| e.nodes()[e.root()].span),
                        })
                    })
                    .collect::<Result<_, Diagnostic>>()?,
                result,
                pure: function.pure,
                contracts: function
                    .contracts
                    .iter()
                    .map(|c| ContractInfo {
                        postcondition: c.postcondition,
                        span: c.span,
                    })
                    .collect(),
                callees: Vec::new(),
                recursive: false,
            });
            declarations.push(Some(function));
            generic_bindings.push(bindings);
        } else if !matches!(statement, Statement::Record(_) | Statement::Variant(_)) {
            statements.push(statement);
        }
    }
    let source_function_count = metadata.len();
    let has_generics = generic_bindings
        .iter()
        .any(|parameters| !parameters.is_empty());
    let mut instances = generics::Instances::new(source_function_count);
    let mut functions = Vec::with_capacity(source_function_count);
    for (id, (declaration, bindings)) in declarations.iter_mut().zip(&generic_bindings).enumerate()
    {
        let mut resolver = Resolver::new(&metadata, &names, &layouts, &mut registry);
        resolver.native_profile = profile;
        resolver.type_bindings = bindings;
        resolver.has_generics = has_generics;
        let function = if bindings.is_empty() {
            resolver.instances = Some(&mut instances);
            declaration.take().expect("source declaration")
        } else {
            declaration.as_ref().expect("generic declaration").clone()
        };
        functions.push(resolve_function(*function, &metadata[id], resolver)?);
    }
    let (entry, slot_types) = {
        let mut resolver = Resolver::new(&metadata, &names, &layouts, &mut registry);
        resolver.native_profile = profile;
        resolver.instances = Some(&mut instances);
        resolver.has_generics = has_generics;
        resolver.statement_list(statements)?;
        (resolver.statements, resolver.slot_types)
    };
    let mut instance_metadata = Vec::new();
    let mut instance_origins = Vec::new();
    while let Some(instance) = instances.next() {
        let original = &metadata[instance.declaration];
        instances.charge(original, &functions[instance.declaration], instance.span)?;
        let mut signature = original.clone();
        signature.type_parameters.clear();
        signature.result = generics::substitute(
            &signature.result,
            &instance.bindings,
            &mut registry,
            instance.span,
        )?;
        for parameter in &mut signature.parameters {
            parameter.kind = generics::substitute(
                &parameter.kind,
                &instance.bindings,
                &mut registry,
                instance.span,
            )?;
        }
        let mut resolver = Resolver::new(&metadata, &names, &layouts, &mut registry);
        resolver.native_profile = profile;
        resolver.type_bindings = &instance.bindings;
        resolver.has_generics = true;
        resolver.instances = Some(&mut instances);
        let template = declarations[instance.declaration]
            .as_ref()
            .expect("generic declaration");
        let body = resolve_function(*template.clone(), &signature, resolver).map_err(|error| {
            error.with_related(instance.span, "generic specialization requested here")
        })?;
        functions.push(body);
        instance_metadata.push(signature);
        instance_origins.push(instance.declaration);
    }
    metadata.extend(instance_metadata);
    let statement_count = entry
        .iter()
        .filter(|statement| {
            !matches!(
                statement.kind,
                ResolvedStatement::Jump { .. } | ResolvedStatement::Retire { .. }
            )
        })
        .count();
    let mut result = ResolvedProgram {
        statements: entry,
        retirement: None,
        slot_types,
        statement_count,
        functions,
        metadata,
        source_function_count,
        type_info: type_info::ProgramTypes::default(),
    };
    result.type_info = type_info::build(&result, registry)?;
    build_call_graph(&mut result, &instance_origins);
    #[cfg(test)]
    if let Err(error) = retirement_audit::audit(&result) {
        panic!("resolved storage plan is invalid: {error}");
    }
    Ok(result)
}

struct Resolver<'a> {
    registry: &'a mut TypeRegistryBuilder,
    scopes: Vec<Scope>,
    statements: Vec<ResolvedOperation>,
    slot_types: Vec<SourceType>,
    loops: Vec<LoopContext>,
    functions: &'a [FunctionInfo],
    names: &'a HashMap<String, usize>,
    layouts: &'a nominal::Layouts,
    result: Option<(SourceType, Span)>,
    pure: bool,
    native_profile: NativeProfile,
    has_generics: bool,
    type_bindings: &'a [SourceType],
    instances: Option<&'a mut generics::Instances>,
}

struct LoopContext {
    breaks: Vec<usize>,
    continues: Vec<usize>,
    // Scopes created inside this loop must retire before break/continue.
    scope_depth: usize,
}

impl<'a> Resolver<'a> {
    fn new(
        functions: &'a [FunctionInfo],
        names: &'a HashMap<String, usize>,
        layouts: &'a nominal::Layouts,
        registry: &'a mut TypeRegistryBuilder,
    ) -> Self {
        Self {
            registry,
            scopes: vec![HashMap::new()],
            statements: Vec::new(),
            slot_types: Vec::new(),
            loops: Vec::new(),
            functions,
            names,
            layouts,
            result: None,
            pure: false,
            native_profile: NativeProfile::Scalar,
            has_generics: false,
            type_bindings: &[],
            instances: None,
        }
    }

    fn variant_constructor_type(
        &mut self,
        constructor: &crate::ast::VariantConstructor,
    ) -> Result<SourceType, Diagnostic> {
        if let Some(application) = &constructor.application {
            self.annotation(application, constructor.name_span)
        } else {
            nominal::lookup(
                self.layouts,
                crate::types::NominalKind::Variant,
                &constructor.name,
                constructor.name_span,
            )
        }
    }

    fn annotation(&mut self, kind: &SourceType, span: Span) -> Result<SourceType, Diagnostic> {
        generics::resolve_type(self.layouts, kind, self.type_bindings, self.registry, span)
    }

    fn expression(&mut self, syntax: Expression) -> Result<ResolvedExpression, Diagnostic> {
        self.expression_with_expected(syntax, None)
    }

    fn expression_with_expected(
        &mut self,
        syntax: Expression,
        expected: Option<&SourceType>,
    ) -> Result<ResolvedExpression, Diagnostic> {
        resolve_expression(syntax, self, expected)
    }

    fn condition_expression(
        &mut self,
        syntax: Expression,
    ) -> Result<ResolvedExpression, Diagnostic> {
        self.expression_with_expected(syntax, Some(&SourceType::from(ValueType::Boolean)))
    }

    /// A propagation binding annotates the successful value, not the entire
    /// initializer. Reconstruct only the operand shape justified by both that
    /// annotation and the enclosing function's declared failure channel.
    fn propagation_operand_context(
        &mut self,
        success: &SourceType,
        span: Span,
    ) -> Result<Option<SourceType>, Diagnostic> {
        let Some((family, _, failure)) = self
            .result
            .as_ref()
            .and_then(|(outer, _)| outer.as_variant())
            .and_then(|variant| variant.builtin_arguments())
        else {
            return Ok(None);
        };
        if *success == ValueType::Unit {
            // Leave an invalid annotation to the ordinary binding checks.
            return Ok(None);
        }
        generics::resolve_builtin_variant(
            family,
            success.clone(),
            failure.cloned(),
            self.registry,
            span,
        )
        .map(Some)
    }

    fn binding_name(&self, name: &str, span: Span) -> Result<(), Diagnostic> {
        check_name(name, span)?;
        if let Some(&function) = self.names.get(name) {
            return Err(Diagnostic::new(
                DiagnosticKind::FunctionDefinition,
                span,
                format!("binding {name:?} collides with a function"),
            )
            .with_related(self.functions[function].span, "function declared here"));
        }
        Ok(())
    }
    // Only the dispatch frame survives while recursively lowering a nested
    // block. Per-statement temporaries can be large in debug builds.
    #[inline(never)]
    fn statement_list(&mut self, statements: Vec<Statement>) -> Result<(), Diagnostic> {
        for statement in statements {
            match statement {
                Statement::Match(statement) => self.resolve_match(*statement),
                Statement::Block { statements, span } => self.scoped_statements(statements, span),
                Statement::Repeat {
                    count,
                    index,
                    index_span,
                    statements,
                    span,
                } => self.lower_repeat(count, index, index_span, statements, span),
                Statement::While {
                    condition,
                    statements,
                    span,
                } => self.lower_while(condition, statements, span),
                Statement::If {
                    branches,
                    otherwise,
                    span,
                } => self.lower_if(branches, otherwise, span),
                statement => self.lower_leaf(statement),
            }?;
        }
        Ok(())
    }

    #[inline(never)]
    fn lower_leaf(&mut self, statement: Statement) -> Result<(), Diagnostic> {
        let span = statement.span();
        match statement {
            Statement::Import { .. } | Statement::Export { .. } => {
                return Err(Diagnostic::new(
                    DiagnosticKind::ModuleSyntax,
                    span,
                    "module declarations require an explicit source loader",
                )
                .with_help("use modules::compile_with_loader or modules::compile_file"));
            }
            Statement::Record(record) => {
                return Err(nominal::definition_error(
                    crate::types::NominalKind::Record,
                    record.span,
                    "record declarations are allowed only at file scope",
                ));
            }
            Statement::Variant(variant) => {
                return Err(nominal::definition_error(
                    crate::types::NominalKind::Variant,
                    variant.span,
                    "variant declarations are allowed only at file scope",
                ));
            }
            Statement::Function(function) => {
                return Err(Diagnostic::new(
                    DiagnosticKind::FunctionUnsupported,
                    function.span,
                    "function declarations are allowed only at file scope",
                ))
            }
            Statement::Return { value, span } => {
                let (expected, declaration) = self.result.clone().ok_or_else(|| {
                    Diagnostic::new(
                        DiagnosticKind::InvalidReturn,
                        span,
                        "return is only valid inside funcra",
                    )
                })?;
                let value = value
                    .map(|v| self.expression_with_expected(v, Some(&expected)))
                    .transpose()?;
                match (&value, &expected) {
                    (None, kind) if *kind == ValueType::Unit => {}
                    (Some(value), kind) if *kind != ValueType::Unit && &value.kind == kind => {}
                    _ => {
                        let mut error = Diagnostic::new(
                            DiagnosticKind::InvalidReturn,
                            span,
                            format!(
                                "return must {}",
                                if expected == ValueType::Unit {
                                    "be bare for a unit function".into()
                                } else {
                                    format!("produce {expected}")
                                }
                            ),
                        )
                        .with_related(declaration, crate::diagnostics::RETURN_FUNCTION_NOTE);
                        if let Some(value) = &value {
                            error = error.with_related(
                                value.syntax.nodes()[value.syntax.root()].span,
                                format!("returned expression has type {}", value.kind),
                            );
                        }
                        return Err(error.with_help(if expected == ValueType::Unit {
                            "use a bare return in a unit function".into()
                        } else {
                            format!("return an expression of type {expected}")
                        }));
                    }
                }
                self.emit(ResolvedStatement::Return { value }, span);
            }
            Statement::Call { expression, span } => {
                if !matches!(
                    expression.nodes()[expression.root()].kind,
                    ExpressionKind::UserCall { .. }
                ) {
                    return Err(Diagnostic::new(
                        DiagnosticKind::CallArguments,
                        span,
                        "a call statement requires a call expression",
                    ));
                }
                let expression = self.expression(expression)?;
                self.emit(ResolvedStatement::Call { expression }, span);
            }
            Statement::Assert {
                condition,
                message,
                span,
            } => {
                // Public AST clients can bypass text parsing, so enforce
                // this diagnostic-size bound again at the semantic gate.
                if message
                    .as_ref()
                    .is_some_and(|text| text.len() > crate::ast::MAX_ASSERT_MESSAGE_BYTES)
                {
                    return Err(Diagnostic::new(
                        DiagnosticKind::CallArguments,
                        span,
                        "assertion message exceeds 256 UTF-8 bytes",
                    ));
                }
                let condition = self.condition_expression(condition)?;
                let condition_span = condition.syntax.nodes()[condition.syntax.root()].span;
                require_type(&condition.kind, ValueType::Boolean, condition_span)?;
                self.emit(ResolvedStatement::Assert { condition, message }, span);
            }
            Statement::Break { span } => {
                if self.loops.is_empty() {
                    return Err(loop_control(span));
                }
                let depth = self.loops.last().unwrap().scope_depth;
                let retire = self.retirement_slots(depth);
                let index = self.emit(ResolvedStatement::LoopControl { target: 0, retire }, span);
                self.loops.last_mut().unwrap().breaks.push(index);
            }
            Statement::Continue { span } => {
                if self.loops.is_empty() {
                    return Err(loop_control(span));
                }
                let depth = self.loops.last().unwrap().scope_depth;
                let retire = self.retirement_slots(depth);
                let index = self.emit(ResolvedStatement::LoopControl { target: 0, retire }, span);
                self.loops.last_mut().unwrap().continues.push(index);
            }
            Statement::Declaration {
                name,
                name_span,
                initializer,
                mutable,
                annotation,
                propagate,
                ..
            } => {
                self.binding_name(&name, name_span)?;
                let current = self.scopes.last().expect("a file scope always exists");
                if let Some(previous) = current.get(&name) {
                    return Err(Diagnostic::new(
                        DiagnosticKind::DuplicateBinding,
                        name_span,
                        format!("binding {name:?} is already declared in this scope"),
                    )
                    .with_related(previous.declaration, "the previous declaration is here")
                    .with_help("choose a different name or introduce a nested scope"));
                }
                let annotation = annotation
                    .map(|mut annotation| {
                        annotation.kind = self.annotation(&annotation.kind, annotation.span)?;
                        Ok(annotation)
                    })
                    .transpose()?;
                // Resolve before insertion: a shadowing initializer sees the outer name.
                let expected = annotation.as_ref().map(|a| &a.kind);
                let operand_context = match (expected, propagate) {
                    (Some(success), Some(marker))
                        if !mutable
                            && self.has_generics
                            && generics::needs_result_inference(&initializer, self) =>
                    {
                        self.propagation_operand_context(success, marker)?
                    }
                    _ => None,
                };
                let expected = if propagate.is_none() {
                    expected
                } else {
                    operand_context.as_ref()
                };
                let value = self.expression_with_expected(initializer, expected)?;
                let (kind, propagation) = if let Some(marker) = propagate {
                    if mutable {
                        return Err(Diagnostic::new(
                            DiagnosticKind::InvalidReturn,
                            marker,
                            "propagation requires an immutable bind",
                        ));
                    }
                    let (outer, declared) = self.result.as_ref().ok_or_else(|| {
                        Diagnostic::new(
                            DiagnosticKind::InvalidReturn,
                            marker,
                            "propagation is only valid inside funcra",
                        )
                    })?;
                    let input = value.kind.as_variant().ok_or_else(|| {
                        Diagnostic::new(
                            DiagnosticKind::InvalidReturn,
                            marker,
                            format!(
                                "propagation requires option or result, found {}",
                                value.kind
                            ),
                        )
                    })?;
                    let output = outer.as_variant().ok_or_else(|| {
                        Diagnostic::new(
                            DiagnosticKind::InvalidReturn,
                            marker,
                            format!("enclosing funcra must return option or result, found {outer}"),
                        )
                        .with_related(*declared, crate::diagnostics::RETURN_FUNCTION_NOTE)
                    })?;
                    let (success_tag, failure_tag) = if input.name().starts_with("option<")
                        && output.name().starts_with("option<")
                    {
                        (1, 0)
                    } else if input.name().starts_with("result<")
                        && output.name().starts_with("result<")
                        && input.cases()[1].1 == output.cases()[1].1
                    {
                        (0, 1)
                    } else {
                        return Err(Diagnostic::new(
                            DiagnosticKind::InvalidReturn,
                            marker,
                            format!("cannot propagate {} from a funcra returning {outer}", value.kind),
                        )
                        .with_related(*declared, crate::diagnostics::RETURN_FUNCTION_NOTE)
                        .with_help("use option-to-option propagation or result-to-result with an identical error type"));
                    };
                    let success = input.cases()[success_tag].1.as_ref().expect("payload case");
                    (
                        success.clone(),
                        Some(PropagationPlan {
                            outer: outer.clone(),
                            success_tag: success_tag as u8,
                            failure_tag: failure_tag as u8,
                        }),
                    )
                } else {
                    (value.kind.clone(), None)
                };
                require_value(&kind, span)?;
                require_annotation(
                    annotation,
                    &kind,
                    value.syntax.nodes()[value.syntax.root()].span,
                )?;
                let slot = self.slot_types.len();
                self.slot_types.push(kind.clone());
                self.scopes
                    .last_mut()
                    .expect("a file scope always exists")
                    .insert(
                        name,
                        Binding {
                            slot,
                            declaration: name_span,
                            mutable,
                            kind,
                            repeat_index: false,
                            parameter: false,
                        },
                    );
                let operation = match propagation {
                    Some(plan) => ResolvedStatement::Propagate { slot, value, plan },
                    None => ResolvedStatement::Store { slot, value },
                };
                self.emit(operation, span);
            }
            Statement::Destructure {
                pattern,
                mutable,
                initializer,
                span,
            } => {
                self.resolve_destructure(pattern, mutable, initializer, span)?;
            }
            Statement::Println { argument, .. } => {
                self.output(vec![argument], OutputTarget::Stdout, true, span)?;
            }
            Statement::Output {
                arguments,
                target,
                newline,
                ..
            } => {
                self.output(arguments, target, newline, span)?;
            }
            assignment @ Statement::Assign { .. } => self.lower_assignment(assignment)?,
            Statement::Match(_)
            | Statement::Block { .. }
            | Statement::Repeat { .. }
            | Statement::While { .. }
            | Statement::If { .. } => unreachable!("container statement"),
        }
        Ok(())
    }

    // Compound expression and assignment temporaries should not enlarge the
    // frame held by every leaf of a maximally nested block.
    #[inline(never)]
    fn lower_assignment(&mut self, statement: Statement) -> Result<(), Diagnostic> {
        let Statement::Assign {
            name,
            name_span,
            index,
            operator,
            operator_span,
            value,
            span,
        } = statement
        else {
            unreachable!("assignment lowering requires an assignment");
        };
        if let AssignmentOperator::Compound(operator) = operator {
            if operator.is_comparison() {
                return Err(Diagnostic::new(
                    DiagnosticKind::UnexpectedToken,
                    operator_span,
                    "compound assignment requires an arithmetic operator",
                ));
            }
        }
        check_name(&name, name_span)?;
        let binding = lookup(&self.scopes, &name)
            .ok_or_else(|| unknown_scoped_name(&self.scopes, &name, name_span, true))?;
        if !binding.mutable {
            return Err(Diagnostic::new(
                    DiagnosticKind::ImmutableAssignment,
                    name_span,
                    format!("cannot assign to immutable binding {name:?}"),
                )
                .with_related(
                    binding.declaration,
                    "the immutable binding is declared here",
                )
                .with_help(if binding.repeat_index {
                    "repeat indices are read-only; copy the index into a separate var variable to change a local value"
                } else if binding.parameter { "parameters are immutable; copy the parameter into a local var to change a local value" } else { "declare this binding with var to allow assignment" }));
        }
        let slot = binding.slot;
        let expected_type = binding.kind.clone();
        let declaration = binding.declaration;
        if let Some(index_expression) = index {
            let index_span = index_expression.nodes()[index_expression.root()].span;
            let members = expected_type.tuple_elements().ok_or_else(|| {
                Diagnostic::new(
                    DiagnosticKind::TypeMismatch,
                    index_span,
                    "indexed assignment currently supports tuple bindings only",
                )
                .with_help("use var tuple = (...); or replace a non-tuple collection as a whole")
            })?;
            let element = integer_literal_under_groups(&index_expression, index_expression.root())
                .and_then(|n| usize::try_from(n).ok())
                .and_then(|n| members.get(n).map(|member| (n, member.clone())))
                .ok_or_else(|| {
                    Diagnostic::new(
                    DiagnosticKind::TupleIndex,
                    index_span,
                    "tuple assignment index must be a nonnegative integer literal within its arity",
                )
                .with_help("use tuple[0] = value; dynamic and computed indices are not supported")
                })?;
            let value = self.expression_with_expected(value, Some(&element.1))?;
            if value.kind != element.1 {
                let span = value.syntax.nodes()[value.syntax.root()].span;
                return Err(type_mismatch(span, element.1, value.kind)
                    .with_related(declaration, "the tuple's type is established here"));
            }
            self.emit(
                ResolvedStatement::TupleSet {
                    slot,
                    index: element.0,
                    value,
                    index_span,
                },
                span,
            );
            return Ok(());
        }
        let integer_count = matches!(operator, AssignmentOperator::Compound(op)
            if uses_integer_count(&expected_type, op));
        let rhs = if integer_count {
            ValueType::Integer.into()
        } else {
            expected_type.clone()
        };
        let value = self.expression_with_expected(value, Some(&rhs))?;
        let value_span = value.syntax.nodes()[value.syntax.root()].span;
        match operator {
            AssignmentOperator::Compound(_) if integer_count => {
                require_type(&value.kind, ValueType::Integer, value_span).map_err(|error| {
                    error.with_related(declaration, "the target binding is declared here")
                })?;
            }
            AssignmentOperator::Compound(op) if expected_type.as_tensor().is_some() => {
                use crate::numeric::source_tensor::{tensor_shape, TensorCall};
                let operation = TensorCall::operator(op).ok_or_else(|| {
                    Diagnostic::new(
                        DiagnosticKind::TypeMismatch,
                        operator_span,
                        "unsupported tensor compound operator",
                    )
                })?;
                let left = tensor_shape(&expected_type, operator_span)?;
                let right =
                    tensor_shape(&value.kind, value.syntax.nodes()[value.syntax.root()].span)?;
                let result = operation.infer_binary(left, right, operator_span)?;
                require_type(&result, &expected_type, operator_span)?;
            }
            AssignmentOperator::Compound(operator)
                if expected_type == ValueType::String
                    && matches!(operator, BinaryOperator::Add | BinaryOperator::Multiply) =>
            {
                let right_type = if operator == BinaryOperator::Add {
                    ValueType::String
                } else {
                    ValueType::Integer
                };
                require_type(&value.kind, right_type, value_span).map_err(|error| {
                    error.with_related(declaration, "the target binding is declared here")
                })?;
            }
            AssignmentOperator::Compound(operator) if operator.is_integer_only() => {
                require_integer_operation(&expected_type, operator, operator_span)
                    .and_then(|_| require_type(&value.kind, &expected_type, value_span))
                    .map_err(|error| {
                        error.with_related(declaration, "the target binding is declared here")
                    })?;
            }
            AssignmentOperator::Set if value.kind != expected_type => {
                return Err(type_mismatch(value_span, expected_type, value.kind)
                    .with_related(declaration, "the binding's type is established here"));
            }
            AssignmentOperator::Compound(_)
                if !expected_type.is_numeric() || value.kind != expected_type =>
            {
                let (span, expected, found) = if expected_type.is_numeric() {
                    (value_span, expected_type, value.kind)
                } else {
                    (operator_span, ValueType::Integer.into(), expected_type)
                };
                return Err(type_mismatch(span, expected, found)
                    .with_related(declaration, "the target binding is declared here"));
            }
            _ => {}
        }
        self.emit(
            match operator {
                AssignmentOperator::Set => ResolvedStatement::Store { slot, value },
                AssignmentOperator::Compound(operator) => ResolvedStatement::Update {
                    slot,
                    operator,
                    value,
                    operator_span,
                },
            },
            span,
        );
        Ok(())
    }

    #[inline(never)]
    fn lower_repeat(
        &mut self,
        count: Expression,
        index: String,
        index_span: Span,
        statements: Vec<Statement>,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let count =
            self.expression_with_expected(count, Some(&SourceType::from(ValueType::Integer)))?;
        let count_span = count.syntax.nodes()[count.syntax.root()].span;
        require_type(&count.kind, ValueType::Integer, count_span).map_err(|error| {
            error.with_help("repeat needs an integer count: repeat 5 as index { statements }")
        })?;
        self.binding_name(&index, index_span)?;
        let count_slot = self.slot_types.len();
        let index_slot = count_slot + 1;
        self.slot_types.extend([
            SourceType::from(ValueType::Integer),
            SourceType::from(ValueType::Integer),
        ]);
        self.emit(
            ResolvedStatement::RepeatInit {
                count,
                count_slot,
                index_slot,
            },
            count_span,
        );
        let start = self.emit(
            ResolvedStatement::RepeatGuard {
                count_slot,
                index_slot,
                target: 0,
            },
            count_span,
        );
        self.loops.push(LoopContext {
            breaks: Vec::new(),
            continues: Vec::new(),
            scope_depth: self.scopes.len(),
        });
        self.enter_scope(span)?;
        self.scopes.last_mut().unwrap().insert(
            index,
            Binding {
                slot: index_slot,
                declaration: index_span,
                mutable: false,
                kind: ValueType::Integer.into(),
                repeat_index: true,
                parameter: false,
            },
        );
        self.statement_list(statements)?;
        self.retire_scope(span);
        self.scopes.pop();
        let next = self.emit(ResolvedStatement::RepeatNext { index_slot }, index_span);
        self.emit(ResolvedStatement::Jump { target: start }, count_span);
        // Both normal exhaustion and break end the lifetime of the hidden
        // count and the index. Continue still needs both on the backedge.
        let end = self.emit(
            ResolvedStatement::Retire {
                slots: vec![count_slot, index_slot],
            },
            span,
        );
        if let ResolvedStatement::RepeatGuard { target, .. } = &mut self.statements[start].kind {
            *target = end;
        }
        let context = self.loops.pop().unwrap();
        self.finish_loop(context, next, end);
        Ok(())
    }

    #[inline(never)]
    fn lower_while(
        &mut self,
        condition: Expression,
        statements: Vec<Statement>,
        span: Span,
    ) -> Result<(), Diagnostic> {
        let condition = self.condition_expression(condition)?;
        let condition_span = condition.syntax.nodes()[condition.syntax.root()].span;
        require_type(&condition.kind, ValueType::Boolean, condition_span).map_err(|error|
            error.with_help("while needs a boolean guard; compare values, for example while index < count { statements }"))?;
        let start = self.emit(
            ResolvedStatement::JumpIfFalse {
                condition,
                target: 0,
            },
            condition_span,
        );
        self.loops.push(LoopContext {
            breaks: Vec::new(),
            continues: Vec::new(),
            scope_depth: self.scopes.len(),
        });
        self.scoped_statements(statements, span)?;
        let context = self.loops.pop().unwrap();
        self.emit(ResolvedStatement::Jump { target: start }, span);
        let end = self.statements.len();
        if let ResolvedStatement::JumpIfFalse { target, .. } = &mut self.statements[start].kind {
            *target = end;
        }
        self.finish_loop(context, start, end);
        Ok(())
    }

    #[inline(never)]
    fn lower_if(
        &mut self,
        branches: Vec<crate::ast::ConditionalBranch>,
        otherwise: Vec<Statement>,
        span: Span,
    ) -> Result<(), Diagnostic> {
        if branches.is_empty() {
            return Err(Diagnostic::new(
                DiagnosticKind::UnexpectedToken,
                span,
                "an if statement requires a condition and body",
            ));
        }
        let mut exits = Vec::new();
        for branch in branches {
            let condition = self.condition_expression(branch.condition)?;
            let condition_span = condition.syntax.nodes()[condition.syntax.root()].span;
            require_conditional_guard(&condition.kind, condition_span)?;
            let guard = self.emit(
                ResolvedStatement::JumpIfFalse {
                    condition,
                    target: 0,
                },
                condition_span,
            );
            self.scoped_statements(branch.statements, branch.span)?;
            exits.push(self.emit(ResolvedStatement::Jump { target: 0 }, span));
            let next = self.statements.len();
            if let ResolvedStatement::JumpIfFalse { target, .. } = &mut self.statements[guard].kind
            {
                *target = next;
            }
        }
        self.scoped_statements(otherwise, span)?;
        let end = self.statements.len();
        for exit in exits {
            if let ResolvedStatement::Jump { target } = &mut self.statements[exit].kind {
                *target = end;
            }
        }
        Ok(())
    }

    fn scoped_statements(
        &mut self,
        statements: Vec<Statement>,
        span: Span,
    ) -> Result<(), Diagnostic> {
        self.enter_scope(span)?;
        self.statement_list(statements)?;
        self.retire_scope(span);
        self.scopes.pop();
        Ok(())
    }

    // Every declaration has a unique resolver-assigned slot. Lexical retirement
    // can therefore be planned once and executed without tracing live objects.
    // Repeat indices survive body exit for RepeatNext. The repeat exit retires
    // the index together with the hidden count.
    fn retirement_slots(&self, from_depth: usize) -> Vec<usize> {
        let mut slots: Vec<usize> = self.scopes[from_depth..]
            .iter()
            .flat_map(|scope| scope.values())
            .filter(|binding| !binding.repeat_index && !binding.parameter)
            .map(|binding| binding.slot)
            .collect();
        slots.sort_unstable();
        slots
    }

    fn retire_scope(&mut self, span: Span) {
        let slots = self.retirement_slots(self.scopes.len() - 1);
        if !slots.is_empty() {
            self.emit(ResolvedStatement::Retire { slots }, span);
        }
    }

    fn enter_scope(&mut self, span: Span) -> Result<(), Diagnostic> {
        if self.scopes.len() > MAX_BLOCK_DEPTH {
            return Err(Diagnostic::new(
                DiagnosticKind::BlockNesting,
                Span::new(span.start, span.start.saturating_add(1)),
                format!("block nesting exceeds {MAX_BLOCK_DEPTH} levels"),
            )
            .with_help("reduce the number of nested statement blocks"));
        }
        self.scopes.push(HashMap::new());
        Ok(())
    }

    fn finish_loop(&mut self, context: LoopContext, next: usize, end: usize) {
        for (indices, destination) in [(context.breaks, end), (context.continues, next)] {
            for index in indices {
                if let ResolvedStatement::LoopControl { target, .. } =
                    &mut self.statements[index].kind
                {
                    *target = destination;
                }
            }
        }
    }

    fn output(
        &mut self,
        arguments: Vec<PrintArgument>,
        target: OutputTarget,
        newline: bool,
        span: Span,
    ) -> Result<(), Diagnostic> {
        if self.pure {
            return Err(Diagnostic::new(
                DiagnosticKind::ImpureFunction,
                span,
                "pure functions cannot perform output",
            ));
        }
        let arguments = arguments
            .into_iter()
            .map(|argument| match argument {
                PrintArgument::String(value) => Ok(ResolvedArgument::String(value)),
                PrintArgument::Expression(expression) => {
                    let expression = self.expression(expression)?;
                    require_value(
                        &expression.kind,
                        expression.syntax.nodes()[expression.syntax.root()].span,
                    )?;
                    Ok(ResolvedArgument::Expression(expression))
                }
            })
            .collect::<Result<_, _>>()?;
        self.emit(
            ResolvedStatement::Output {
                arguments,
                target,
                newline,
            },
            span,
        );
        Ok(())
    }

    fn emit(&mut self, kind: ResolvedStatement, span: Span) -> usize {
        let index = self.statements.len();
        self.statements.push(ResolvedOperation { kind, span });
        index
    }
}

fn lookup<'a>(scopes: &'a [Scope], name: &str) -> Option<&'a Binding> {
    scopes.iter().rev().find_map(|scope| scope.get(name))
}

// Keep graph construction and shape dispatch out of ordinary expression
// resolution, which can run under the maximum allowed block nesting.
#[inline(never)]
fn resolve_numeric_call(
    name: &str,
    span: Span,
    syntax: &Expression,
    arguments: &[crate::ast::CallArgument],
    types: &[SourceType],
    slots: &[Option<usize>],
    calls: &[Option<ResolvedCall>],
) -> Result<Option<(SourceType, ResolvedCall)>, Diagnostic> {
    use crate::numeric::{
        source_autodiff::{self, ScalarGraph},
        source_optimizer::TensorOptimizer,
        source_tensor::TensorCall,
        tensor_graph::{GradientCall, TensorGraph},
    };
    use crate::value::fixed_integer;

    let target = fixed_integer::named_cast(name).or_else(|| {
        (name == "to_integer"
            && arguments
                .first()
                .is_some_and(|arg| fixed_type(&types[arg.expression])))
        .then_some(ValueType::Integer)
    });
    if let Some(target) = target {
        if arguments.len() != 1 || arguments[0].label.is_some() {
            return Err(Diagnostic::new(
                DiagnosticKind::CallArguments,
                span,
                "integer conversion requires one positional argument",
            ));
        }
        let input = arguments[0].expression;
        if !fixed_integer::can_cast(target, &types[input]) {
            return Err(Diagnostic::new(
                DiagnosticKind::TypeMismatch,
                syntax.nodes()[input].span,
                format!(
                    "cannot convert {} to {target}; supply an integer, fixed-width value or bigint",
                    types[input]
                ),
            ));
        }
        return Ok(Some((target.into(), ResolvedCall::FixedCast(target))));
    }
    if let Some(operation) = fixed_integer::intrinsics::Intrinsic::named(name).filter(|op| {
        !op.is_bit_operation()
            || arguments
                .first()
                .is_some_and(|argument| fixed_type(&types[argument.expression]))
    }) {
        if arguments.len() != operation.arity() || arguments.iter().any(|arg| arg.label.is_some()) {
            return Err(Diagnostic::new(
                DiagnosticKind::CallArguments,
                span,
                format!("{name} requires {} positional arguments", operation.arity()),
            ));
        }
        let first = arguments[0].expression;
        let kind = types[first]
            .as_primitive()
            .filter(|kind| kind.fixed_integer_width().is_some())
            .ok_or_else(|| {
                Diagnostic::new(
                    DiagnosticKind::TypeMismatch,
                    syntax.nodes()[first].span,
                    format!("{name} requires an explicitly sized integer operand"),
                )
            })?;
        if let Some(argument) = arguments.get(1) {
            let expected = if operation.takes_count() {
                ValueType::Integer
            } else {
                kind
            };
            require_type(
                &types[argument.expression],
                expected,
                syntax.nodes()[argument.expression].span,
            )?;
        }
        let result = if operation.reports_overflow() {
            SourceType::tuple(vec![kind.into(), ValueType::Boolean.into()])
                .expect("overflow tuple type")
        } else if operation.returns_count() {
            ValueType::Integer.into()
        } else {
            kind.into()
        };
        return Ok(Some((result, ResolvedCall::FixedIntrinsic(operation))));
    }
    if let Some(call) = GradientCall::named(name) {
        let (graph, kind) =
            TensorGraph::compile(call, syntax, arguments, types, slots, calls, span)?;
        return Ok(Some((
            kind,
            ResolvedCall::TensorGraph(std::sync::Arc::new(graph)),
        )));
    }
    let scalar = ValueType::Float;
    if name == source_autodiff::VALUE_GRAD || name == source_autodiff::VALUE_GRAD_MANY {
        let many = name == source_autodiff::VALUE_GRAD_MANY;
        let graph = ScalarGraph::compile(syntax, arguments, types, slots, calls, span, many)?;
        let gradient = if many { ValueType::Vector } else { scalar };
        let pair =
            SourceType::tuple(vec![scalar.into(), gradient.into()]).expect("gradient pair type");
        return Ok(Some((
            pair,
            ResolvedCall::ScalarGraph(std::sync::Arc::new(graph)),
        )));
    }
    if let Some(operation) = source_autodiff::named_unary(name) {
        match arguments {
            [argument] if argument.label.is_none() => require_type(
                &types[argument.expression],
                scalar,
                syntax.nodes()[argument.expression].span,
            )?,
            _ => {
                return Err(Diagnostic::new(
                    DiagnosticKind::CallArguments,
                    span,
                    "scalar activation requires one positional float argument",
                ))
            }
        }
        return Ok(Some((scalar.into(), ResolvedCall::ScalarUnary(operation))));
    }
    if let Some(optimizer) = TensorOptimizer::named(name) {
        let kind = optimizer.infer(syntax, arguments, types, span)?;
        return Ok(Some((kind, ResolvedCall::TensorOptimizer(optimizer))));
    }
    let operation = TensorCall::named(name).or_else(|| {
        let uses_tensor = arguments
            .iter()
            .any(|arg| types[arg.expression].as_tensor().is_some());
        if uses_tensor {
            Builtin::from_name(name).and_then(TensorCall::overloaded)
        } else {
            None
        }
    });
    operation
        .map(|op| {
            op.infer(syntax, arguments, types, span)
                .map(|kind| (kind, ResolvedCall::Tensor(op)))
        })
        .transpose()
}

fn uses_integer_count(kind: &SourceType, operation: BinaryOperator) -> bool {
    crate::value::fixed_integer::is_shift(operation)
        && (fixed_type(kind) || kind.has_constraint(TypeConstraint::Bitwise))
}

fn integer_operator_requirement(
    kind: &SourceType,
    constraint: TypeConstraint,
    supported: bool,
    span: Span,
) -> Result<(), Diagnostic> {
    if supported {
        return Ok(());
    }
    match kind {
        SourceType::Parameter(parameter) => Err(generics::operation(parameter, constraint, span)),
        _ => Err(type_mismatch(span, ValueType::Integer, kind)),
    }
}

fn require_integer_operation(
    kind: &SourceType,
    operation: BinaryOperator,
    span: Span,
) -> Result<(), Diagnostic> {
    let (bound, supported) = if operation == BinaryOperator::Remainder {
        (TypeConstraint::Integral, kind.is_integral())
    } else {
        (TypeConstraint::Bitwise, kind.is_bitwise())
    };
    integer_operator_requirement(kind, bound, supported, span)
}

/// Parentheses do not turn a literal into a computed value. This deliberately
/// does not walk arithmetic, variables, or other constant-looking syntax.
fn integer_literal_under_groups(syntax: &Expression, mut index: usize) -> Option<i64> {
    loop {
        match syntax.nodes()[index].kind {
            ExpressionKind::Group { expression } => index = expression,
            ExpressionKind::Integer(value) => return Some(value),
            _ => return None,
        }
    }
}

// Keep collection-specific type resolution out of the general expression
// frame. Deeply nested match blocks have a bounded host stack in debug builds.
#[inline(never)]
fn resolve_collection_call(
    syntax: &Expression,
    index: usize,
    types: &[SourceType],
    registry: &mut TypeRegistryBuilder,
    node_metadata: &mut std::collections::BTreeMap<usize, NodeMetadata>,
) -> Result<Option<(SourceType, ResolvedCall)>, Diagnostic> {
    let node = &syntax.nodes()[index];
    let ExpressionKind::UserCall {
        name,
        arguments,
        function_span,
        ..
    } = &node.kind
    else {
        return Ok(None);
    };
    if let Some(operation) = ArrayIntrinsic::from_name(name) {
        if arguments.len() != operation.arity()
            || arguments.iter().any(|argument| argument.label.is_some())
        {
            return Err(Diagnostic::new(
                DiagnosticKind::CallArguments,
                *function_span,
                format!("{name} requires {} positional arguments", operation.arity()),
            ));
        }
        let first = arguments[0].expression;
        if operation == ArrayIntrinsic::Fill {
            let count = arguments[1].expression;
            let count_node = &syntax.nodes()[count];
            require_type(&types[count], ValueType::Integer, count_node.span)?;
            let literal = integer_literal_under_groups(syntax, count).ok_or_else(|| {
                Diagnostic::new(
                    DiagnosticKind::ArrayLimit,
                    count_node.span,
                    "array_fill requires a nonnegative integer literal length",
                )
            })?;
            let length = usize::try_from(literal)
                .ok()
                .filter(|&length| length <= crate::types::MAX_ARRAY_LENGTH)
                .ok_or_else(|| {
                    Diagnostic::new(
                        DiagnosticKind::ArrayLimit,
                        count_node.span,
                        format!(
                            "array_fill length must be between 0 and {}",
                            crate::types::MAX_ARRAY_LENGTH
                        ),
                    )
                })?;
            let seed_span = syntax.nodes()[first].span;
            require_value(&types[first], seed_span)?;
            let kind = SourceType::array(&types[first], length).ok_or_else(|| {
                Diagnostic::new(
                    DiagnosticKind::ArrayLimit,
                    node.span,
                    "array_fill result exceeds fixed array shape limits",
                )
                .with_related(
                    seed_span,
                    "this value's type is repeated in the resulting array",
                )
            })?;
            return Ok(Some((kind, ResolvedCall::Array(operation))));
        }
        let array = types[first].as_array().ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::TypeMismatch,
                syntax.nodes()[first].span,
                format!("{name} requires array<T, N> as its first argument"),
            )
        })?;
        let result = match operation {
            ArrayIntrinsic::Fill => unreachable!("array_fill checked separately"),
            ArrayIntrinsic::Len => ValueType::Integer.into(),
            ArrayIntrinsic::Reverse => types[first].clone(),
            ArrayIntrinsic::Concat => {
                let second = arguments[1].expression;
                let second_span = syntax.nodes()[second].span;
                let right = types[second].as_array().ok_or_else(|| {
                    Diagnostic::new(
                        DiagnosticKind::TypeMismatch,
                        second_span,
                        "array_concat requires a fixed array as its second argument",
                    )
                })?;
                require_type(right.element(), array.element(), second_span)?;
                SourceType::array(array.element(), array.len() + right.len()).ok_or_else(|| {
                    Diagnostic::new(
                        DiagnosticKind::ArrayLimit,
                        node.span,
                        "concatenated array exceeds fixed length or expanded shape limits",
                    )
                })?
            }
            ArrayIntrinsic::Get => {
                let position = arguments[1].expression;
                require_type(
                    &types[position],
                    ValueType::Integer,
                    syntax.nodes()[position].span,
                )?;
                let kind = generics::resolve_builtin_variant(
                    crate::types::BuiltinVariant::Option,
                    array.element().clone(),
                    None,
                    registry,
                    *function_span,
                )?;
                node_metadata.insert(index, NodeMetadata::CollectionOption(kind.clone()));
                kind
            }
            ArrayIntrinsic::Swap => {
                for argument in &arguments[1..] {
                    require_type(
                        &types[argument.expression],
                        ValueType::Integer,
                        syntax.nodes()[argument.expression].span,
                    )?;
                }
                types[first].clone()
            }
            ArrayIntrinsic::GetOr | ArrayIntrinsic::Set => {
                let index = arguments[1].expression;
                let value = arguments[2].expression;
                require_type(
                    &types[index],
                    ValueType::Integer,
                    syntax.nodes()[index].span,
                )?;
                require_type(&types[value], array.element(), syntax.nodes()[value].span)?;
                if operation == ArrayIntrinsic::Set {
                    types[first].clone()
                } else {
                    array.element().clone()
                }
            }
        };
        return Ok(Some((result, ResolvedCall::Array(operation))));
    }
    if let Some(operation) = ListIntrinsic::from_name(name) {
        if arguments.len() != operation.arity()
            || arguments.iter().any(|argument| argument.label.is_some())
        {
            return Err(Diagnostic::new(
                DiagnosticKind::CallArguments,
                *function_span,
                format!("{name} requires {} positional arguments", operation.arity()),
            ));
        }
        let first = arguments[0].expression;
        let list = types[first].as_list().ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::TypeMismatch,
                syntax.nodes()[first].span,
                format!("{name} requires list<T> as its first argument"),
            )
        })?;
        match operation {
            ListIntrinsic::Push => {
                let value = arguments[1].expression;
                require_type(&types[value], list.element(), syntax.nodes()[value].span)?;
            }
            ListIntrinsic::Set => {
                let position = arguments[1].expression;
                let value = arguments[2].expression;
                require_type(
                    &types[position],
                    ValueType::Integer,
                    syntax.nodes()[position].span,
                )?;
                require_type(&types[value], list.element(), syntax.nodes()[value].span)?;
            }
            ListIntrinsic::Get | ListIntrinsic::Remove => {
                let position = arguments[1].expression;
                require_type(
                    &types[position],
                    ValueType::Integer,
                    syntax.nodes()[position].span,
                )?;
            }
            ListIntrinsic::Swap => {
                for argument in &arguments[1..] {
                    require_type(
                        &types[argument.expression],
                        ValueType::Integer,
                        syntax.nodes()[argument.expression].span,
                    )?;
                }
            }
            ListIntrinsic::Len | ListIntrinsic::Reverse => {}
        }
        let result = match operation {
            ListIntrinsic::Len => ValueType::Integer.into(),
            ListIntrinsic::Get => {
                let kind = generics::resolve_builtin_variant(
                    crate::types::BuiltinVariant::Option,
                    list.element().clone(),
                    None,
                    registry,
                    *function_span,
                )?;
                node_metadata.insert(index, NodeMetadata::CollectionOption(kind.clone()));
                kind
            }
            _ => types[first].clone(),
        };
        return Ok(Some((result, ResolvedCall::List(operation))));
    }
    if let Some(operation) = MapIntrinsic::from_name(name) {
        if arguments.len() != operation.arity()
            || arguments.iter().any(|argument| argument.label.is_some())
        {
            return Err(Diagnostic::new(
                DiagnosticKind::CallArguments,
                *function_span,
                format!("{name} requires {} positional arguments", operation.arity()),
            ));
        }
        let first = arguments[0].expression;
        let map = types[first].as_map().ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::TypeMismatch,
                syntax.nodes()[first].span,
                format!("{name} requires map<K, V> as the first argument"),
            )
        })?;
        if !matches!(
            operation,
            MapIntrinsic::Len | MapIntrinsic::Keys | MapIntrinsic::Values
        ) {
            let key = arguments[1].expression;
            require_type(&types[key], map.key(), syntax.nodes()[key].span)?;
        }
        if matches!(operation, MapIntrinsic::GetOr | MapIntrinsic::Set) {
            let value = arguments[2].expression;
            require_type(&types[value], map.value(), syntax.nodes()[value].span)?;
        }
        let result = match operation {
            MapIntrinsic::Len => ValueType::Integer.into(),
            MapIntrinsic::Keys => SourceType::list(map.key()).ok_or_else(|| {
                Diagnostic::new(
                    DiagnosticKind::ListLimit,
                    *function_span,
                    "map key projection exceeds list type shape limits",
                )
            })?,
            MapIntrinsic::Values => SourceType::list(map.value()).ok_or_else(|| {
                Diagnostic::new(
                    DiagnosticKind::ListLimit,
                    *function_span,
                    "map value projection exceeds list type shape limits",
                )
            })?,
            MapIntrinsic::Contains => ValueType::Boolean.into(),
            MapIntrinsic::Get => {
                let kind = generics::resolve_builtin_variant(
                    crate::types::BuiltinVariant::Option,
                    map.value().clone(),
                    None,
                    registry,
                    *function_span,
                )?;
                node_metadata.insert(index, NodeMetadata::CollectionOption(kind.clone()));
                kind
            }
            MapIntrinsic::GetOr => map.value().clone(),
            MapIntrinsic::Set | MapIntrinsic::Remove => types[first].clone(),
        };
        return Ok(Some((result, ResolvedCall::Map(operation))));
    }
    Ok(None)
}

fn resolve_expression(
    mut syntax: Expression,
    resolver: &mut Resolver<'_>,
    expected: Option<&SourceType>,
) -> Result<ResolvedExpression, Diagnostic> {
    let expectations = if resolver.has_generics {
        generics::call_expectations(&syntax, expected, resolver)?
    } else {
        std::collections::BTreeMap::new()
    };
    let mut slots: Vec<Option<usize>> = Vec::with_capacity(syntax.nodes().len());
    let mut calls = Vec::with_capacity(syntax.nodes().len());
    let mut has_type_query = false;
    let mut types: Vec<SourceType> = Vec::with_capacity(syntax.nodes().len());
    let mut node_metadata = std::collections::BTreeMap::new();
    for index in 0..syntax.nodes.len() {
        let node = &mut syntax.nodes[index];
        if let ExpressionKind::Array {
            empty_element_type: Some(kind),
            ..
        }
        | ExpressionKind::List {
            empty_element_type: Some(kind),
            ..
        } = &mut node.kind
        {
            if kind.has_nominal_ref() || kind.has_parameter() {
                *kind = resolver.annotation(kind, node.span)?;
            }
        }
        if let ExpressionKind::Map {
            empty_types: Some((key, value)),
            ..
        } = &mut node.kind
        {
            if key.has_nominal_ref() || key.has_parameter() {
                *key = resolver.annotation(key, node.span)?;
            }
            if value.has_nominal_ref() || value.has_parameter() {
                *value = resolver.annotation(value, node.span)?;
            }
        }
        let node = &syntax.nodes[index];
        let Resolver {
            names,
            layouts,
            functions,
            scopes,
            pure,
            ..
        } = &*resolver;
        let pure = *pure;
        let mut call = None;
        let (kind, slot) = match &node.kind {
            ExpressionKind::Variant(constructor) => {
                let kind = resolver.variant_constructor_type(constructor)?;
                let (kind, operation) = variants::constructor(kind, constructor, &types, &syntax)?;
                node_metadata.insert(index, operation);
                (kind, None)
            }
            ExpressionKind::Record {
                name,
                name_span,
                fields,
            } => {
                let kind =
                    nominal::lookup(layouts, crate::types::NominalKind::Record, name, *name_span)?;
                let operation = records::constructor(&kind, fields, &types, &syntax, node.span)?;
                node_metadata.insert(index, operation);
                (kind, None)
            }
            ExpressionKind::Field {
                receiver,
                name,
                name_span,
            } => {
                let kind = &types[*receiver];
                let record = kind.as_record().ok_or_else(|| {
                    records::field_error(
                        *name_span,
                        format!("field access requires a record, found {kind}"),
                    )
                })?;
                let index_in_layout = record.field_offset(name).ok_or_else(|| {
                    records::field_error(
                        *name_span,
                        format!("{} has no field {name:?}", record.name()),
                    )
                })?;
                node_metadata.insert(index, NodeMetadata::Field(index_in_layout));
                (record.fields()[index_in_layout].1.clone(), None)
            }
            ExpressionKind::Tuple { elements } => {
                let mut members = Vec::new();
                for &element in elements {
                    require_value(&types[element], syntax.nodes()[element].span)?;
                    members.push(types[element].clone());
                }
                let limit = if members.iter().any(SourceType::contains_array) {
                    DiagnosticKind::ArrayLimit
                } else {
                    DiagnosticKind::TupleLimit
                };
                let kind = SourceType::tuple(members).ok_or_else(|| {
                    Diagnostic::new(limit, node.span, "tuple exceeds structural shape limits")
                })?;
                (kind, None)
            }
            ExpressionKind::Array {
                elements,
                empty_element_type,
            } => {
                let element_type = if let Some((&first, rest)) = elements.split_first() {
                    let first_span = syntax.nodes()[first].span;
                    let kind = &types[first];
                    require_value(kind, first_span)?;
                    for &element in rest {
                        require_type(&types[element], kind, syntax.nodes()[element].span).map_err(
                            |error| {
                                error.with_related(
                                    first_span,
                                    "the first array element has this type",
                                )
                            },
                        )?;
                    }
                    kind
                } else {
                    empty_element_type
                        .as_ref()
                        .expect("parser supplied element type")
                };
                let kind = SourceType::array(element_type, elements.len()).ok_or_else(|| {
                    Diagnostic::new(
                        DiagnosticKind::ArrayLimit,
                        node.span,
                        "array exceeds structural or expanded shape limits",
                    )
                })?;
                (kind, None)
            }
            ExpressionKind::List {
                elements,
                empty_element_type,
            } => {
                let element_type = if let Some((&first, rest)) = elements.split_first() {
                    let first_span = syntax.nodes()[first].span;
                    let kind = &types[first];
                    require_value(kind, first_span)?;
                    for &element in rest {
                        require_type(&types[element], kind, syntax.nodes()[element].span).map_err(
                            |error| {
                                error.with_related(
                                    first_span,
                                    "the first list element has this type",
                                )
                            },
                        )?;
                    }
                    kind
                } else {
                    empty_element_type
                        .as_ref()
                        .expect("parser supplied empty list element type")
                };
                let kind = SourceType::list(element_type).ok_or_else(|| {
                    Diagnostic::new(
                        DiagnosticKind::ListLimit,
                        node.span,
                        "list element type exceeds structural shape limits",
                    )
                })?;
                (kind, None)
            }
            ExpressionKind::Map {
                entries,
                empty_types,
            } => {
                let (key, value) = if let Some((&(first_key, first_value), rest)) =
                    entries.split_first()
                {
                    let key = &types[first_key];
                    let value = &types[first_value];
                    let key_span = syntax.nodes()[first_key].span;
                    let value_span = syntax.nodes()[first_value].span;
                    require_value(key, key_span)?;
                    require_value(value, value_span)?;
                    for &(next_key, next_value) in rest {
                        require_type(&types[next_key], key, syntax.nodes()[next_key].span)
                            .map_err(|error| {
                                error.with_related(key_span, "the first map key has this type")
                            })?;
                        require_type(&types[next_value], value, syntax.nodes()[next_value].span)
                            .map_err(|error| {
                                error.with_related(value_span, "the first map value has this type")
                            })?;
                    }
                    (key, value)
                } else {
                    let (key, value) = empty_types
                        .as_ref()
                        .expect("parser supplied empty map key and value types");
                    (key, value)
                };
                let kind = SourceType::map(key, value).ok_or_else(|| {
                    Diagnostic::new(
                        DiagnosticKind::MapLimit,
                        node.span,
                        "map requires integer, bigint, boolean or string keys and a non-unit value",
                    )
                })?;
                (kind, None)
            }
            ExpressionKind::Integers { elements } => {
                for &element in elements {
                    require_type(
                        &types[element],
                        ValueType::Integer,
                        syntax.nodes()[element].span,
                    )?;
                }
                (SourceType::from(ValueType::Integers), None)
            }
            ExpressionKind::Tensor { kind, elements } => {
                if kind.as_tensor().map(|t| t.cell_count()) != Some(elements.len()) {
                    return Err(Diagnostic::new(
                        DiagnosticKind::TensorShape,
                        node.span,
                        "tensor literal payload does not match its shape",
                    ));
                }
                for &element in elements {
                    require_type(
                        &types[element],
                        ValueType::Float,
                        syntax.nodes()[element].span,
                    )?;
                }
                (kind.clone(), None)
            }
            ExpressionKind::Vector { elements } => {
                for &element in elements {
                    require_type(
                        &types[element],
                        ValueType::Float,
                        syntax.nodes()[element].span,
                    )?;
                }
                (SourceType::from(ValueType::Vector), None)
            }
            ExpressionKind::Index {
                vector,
                index,
                operator_span,
                source_literal,
            } => {
                if let Some(tensor) = types[*vector].as_tensor() {
                    require_type(
                        &types[*index],
                        ValueType::Integer,
                        syntax.nodes()[*index].span,
                    )?;
                    let (_, inner) = tensor.dimensions().split_first().ok_or_else(|| {
                        Diagnostic::new(
                            DiagnosticKind::TensorIndex,
                            *operator_span,
                            "cannot index rank-zero tensor; use tensor_item",
                        )
                    })?;
                    let kind = if inner.is_empty() {
                        ValueType::Float.into()
                    } else {
                        crate::numeric::source_tensor::source_shape(inner, *operator_span)?
                    };
                    slots.push(None);
                    calls.push(None);
                    types.push(kind);
                    continue;
                }
                if let Some(array) = types[*vector].as_array() {
                    require_type(
                        &types[*index],
                        ValueType::Integer,
                        syntax.nodes()[*index].span,
                    )?;
                    let element = array.element().clone();
                    slots.push(None);
                    calls.push(None);
                    types.push(element);
                    continue;
                }
                if let Some(list) = types[*vector].as_list() {
                    require_type(
                        &types[*index],
                        ValueType::Integer,
                        syntax.nodes()[*index].span,
                    )?;
                    let element = list.element().clone();
                    slots.push(None);
                    calls.push(None);
                    types.push(element);
                    continue;
                }
                if let Some(elements) = types[*vector].tuple_elements() {
                    let index_span = syntax.nodes()[*index].span;
                    let element = source_literal
                        .then(|| integer_literal_under_groups(&syntax, *index))
                        .flatten()
                        .and_then(|n| usize::try_from(n).ok())
                        .and_then(|n| elements.get(n))
                        .ok_or_else(|| {
                            Diagnostic::new(
                            DiagnosticKind::TupleIndex,
                            index_span,
                            "tuple index must be a nonnegative integer literal within its arity",
                        )
                        .with_help(
                            "use t[0], t[1], ...; dynamic and computed tuple indices are deferred",
                        )
                        })?;
                    slots.push(None);
                    calls.push(None);
                    types.push(element.clone());
                    continue;
                }
                if !matches!(
                    types[*vector].as_primitive(),
                    Some(ValueType::Vector | ValueType::Integers)
                ) {
                    return Err(crate::value::type_mismatch(
                        *operator_span,
                        ValueType::Vector,
                        &types[*vector],
                    ));
                }
                require_type(
                    &types[*index],
                    ValueType::Integer,
                    syntax.nodes()[*index].span,
                )?;
                (
                    if types[*vector] == ValueType::Integers {
                        SourceType::from(ValueType::Integer)
                    } else {
                        SourceType::from(ValueType::Float)
                    },
                    None,
                )
            }
            ExpressionKind::UserCall {
                name,
                type_arguments,
                arguments,
                function_span,
            } => {
                let type_arguments = type_arguments
                    .as_ref()
                    .map_or(&[][..], |types| types.as_slice());
                if !names.contains_key(name) {
                    if let Some(intrinsic) = NativeIntrinsic::named(name) {
                        check_native_intrinsic(
                            intrinsic,
                            resolver.native_profile,
                            pure,
                            *function_span,
                            type_arguments.is_empty(),
                            arguments,
                        )?;
                        let result = match intrinsic {
                            NativeIntrinsic::Statement(_) => ValueType::Unit,
                            NativeIntrinsic::Value(op) => {
                                if op == NativeValueOp::AddressOf {
                                    let operand = arguments[0].expression;
                                    if !matches!(
                                        &syntax.nodes()[operand].kind,
                                        ExpressionKind::Name(_)
                                    ) || slots[operand].is_none()
                                    {
                                        return Err(Diagnostic::new(
                                            DiagnosticKind::CallArguments,
                                            syntax.nodes()[operand].span,
                                            "address_of requires a named integer binding, not a temporary",
                                        ));
                                    }
                                }
                                for (index, argument) in arguments.iter().enumerate() {
                                    require_type(
                                        &types[argument.expression],
                                        op.parameter_type(index),
                                        syntax.nodes()[argument.expression].span,
                                    )?;
                                }
                                op.result_type()
                            }
                        };
                        slots.push(None);
                        calls.push(Some(ResolvedCall::Native(intrinsic)));
                        types.push(result.into());
                        continue;
                    }
                }
                if let Some(argument) = type_arguments
                    .first()
                    .filter(|_| !names.contains_key(name) && is_builtin_name(name))
                {
                    return Err(generics::arguments(
                        argument.span,
                        format!("builtin {name:?} does not accept explicit type arguments"),
                    ));
                }
                if name == "type_of" && !names.contains_key(name) {
                    if arguments.len() != 1 || arguments[0].label.is_some() {
                        return Err(Diagnostic::new(
                            DiagnosticKind::CallArguments,
                            *function_span,
                            "type_of requires exactly one positional expression",
                        ));
                    }
                    let operand = arguments[0].expression;
                    let operand_type = &types[operand];
                    let operand_span = syntax.nodes()[operand].span;
                    require_value(operand_type, operand_span)?;
                    let parameter = operand_type
                        .intern(resolver.registry)
                        .map_err(|error| type_info::failure(error, operand_span))?;
                    let signature = resolver
                        .registry
                        .intern(crate::types::TypeKind::Function {
                            parameters: vec![parameter].into(),
                            result: ValueType::String.id(),
                            effect: crate::types::FunctionEffect::Pure,
                        })
                        .map_err(|error| type_info::failure(error, *function_span))?;
                    slots.push(None);
                    has_type_query = true;
                    calls.push(Some(ResolvedCall::TypeOf {
                        text: operand_type.to_string(),
                        signature,
                    }));
                    types.push(ValueType::String.into());
                    continue;
                }
                // Preserve existing user function names; kernels occupy call
                // position only when no user declaration has this name.
                if let Some(input) =
                    crate::input::IoBuiltin::from_name(name).filter(|_| !names.contains_key(name))
                {
                    let expected = input.arity();
                    if arguments.len() != expected
                        || arguments.iter().any(|argument| argument.label.is_some())
                    {
                        let qualifier = if input.prompts() { " string" } else { "" };
                        return Err(Diagnostic::new(
                            DiagnosticKind::CallArguments,
                            *function_span,
                            format!("{name} requires {expected} positional{qualifier} arguments"),
                        ));
                    }
                    for argument in arguments {
                        require_type(
                            &types[argument.expression],
                            ValueType::String,
                            syntax.nodes()[argument.expression].span,
                        )?;
                    }
                    if pure {
                        let message = if input.output_target().is_some() {
                            "pure expressions cannot flush program output"
                        } else if input.prompts() {
                            "pure expressions cannot prompt for program input"
                        } else {
                            "pure expressions cannot read program input"
                        };
                        return Err(Diagnostic::new(
                            DiagnosticKind::ImpureFunction,
                            *function_span,
                            message,
                        ));
                    }
                    slots.push(None);
                    calls.push(Some(ResolvedCall::Io(input)));
                    types.push(input.result_type());
                    continue;
                }
                // Composite numerical intrinsic: its result is a structural tuple,
                // not a primitive Builtin. User-declared functions can shadow it.
                if let Some(operation) =
                    BigIntTupleIntrinsic::named(name).filter(|_| !names.contains_key(name))
                {
                    if arguments.len() != operation.arity()
                        || arguments.iter().any(|a| a.label.is_some())
                    {
                        let arity = match operation {
                            BigIntTupleIntrinsic::DivMod | BigIntTupleIntrinsic::ExtendedGcd => {
                                "two"
                            }
                            BigIntTupleIntrinsic::Crt => "four",
                        };
                        return Err(Diagnostic::new(
                            DiagnosticKind::CallArguments,
                            *function_span,
                            format!("{name} requires {arity} positional bigint arguments"),
                        ));
                    }
                    for argument in arguments {
                        require_type(
                            &types[argument.expression],
                            ValueType::BigInt,
                            syntax.nodes()[argument.expression].span,
                        )?;
                    }
                    let kind =
                        SourceType::tuple(vec![ValueType::BigInt.into(); operation.result_arity()])
                            .expect("primitive members form a valid source tuple");
                    slots.push(None);
                    calls.push(Some(ResolvedCall::BigIntTuple(operation)));
                    types.push(kind);
                    continue;
                }
                if !names.contains_key(name)
                    && (ArrayIntrinsic::from_name(name).is_some()
                        || ListIntrinsic::from_name(name).is_some()
                        || MapIntrinsic::from_name(name).is_some())
                {
                    let (kind, operation) = resolve_collection_call(
                        &syntax,
                        index,
                        &types,
                        resolver.registry,
                        &mut node_metadata,
                    )?
                    .expect("known collection intrinsic");
                    slots.push(None);
                    calls.push(Some(operation));
                    types.push(kind);
                    continue;
                }
                if !names.contains_key(name) {
                    if let Some((kind, operation)) = resolve_numeric_call(
                        name,
                        *function_span,
                        &syntax,
                        arguments,
                        &types,
                        &slots,
                        &calls,
                    )? {
                        slots.push(None);
                        calls.push(Some(operation));
                        types.push(kind);
                        continue;
                    }
                }
                if let Some(builtin) =
                    Builtin::from_name(name).filter(|_| !names.contains_key(name))
                {
                    if !builtin.accepts_arity(arguments.len())
                        || arguments.iter().any(|a| a.label.is_some())
                    {
                        return Err(Diagnostic::new(
                            DiagnosticKind::CallArguments,
                            *function_span,
                            format!(
                                "{name} requires {} positional arguments",
                                builtin.arity_description()
                            ),
                        ));
                    }
                    for (position, argument) in arguments.iter().enumerate() {
                        let expected = builtin
                            .parameter_type_at(position)
                            .expect("validated arity");
                        require_type(
                            &types[argument.expression],
                            expected,
                            syntax.nodes()[argument.expression].span,
                        )
                        .map_err(|error| {
                            if builtin.is_tile() {
                                error.with_related(
                                    *function_span,
                                    format!(
                                        "argument {} of {name} requires {expected}",
                                        position + 1
                                    ),
                                )
                            } else {
                                error
                            }
                        })?;
                    }
                    slots.push(None);
                    calls.push(Some(ResolvedCall::Builtin(builtin)));
                    types.push(builtin.result_type().into());
                    continue;
                }
                let &id = names.get(name).ok_or_else(|| {
                    Diagnostic::new(
                        DiagnosticKind::UnknownFunction,
                        *function_span,
                        if lookup(scopes, name).is_some() {
                            format!("binding {name:?} is not callable")
                        } else {
                            format!("unknown function {name:?}")
                        },
                    )
                    .with_help("declare a funcra; output forms such as print are statements")
                })?;
                let function = &functions[id];
                if pure && !function.pure {
                    return Err(Diagnostic::new(
                        DiagnosticKind::ImpureFunction,
                        *function_span,
                        format!("pure expressions cannot call impure function {name:?}"),
                    ));
                }
                let mut inference = (!function.type_parameters.is_empty()
                    || !type_arguments.is_empty())
                .then(|| {
                    generics::Inference::new(
                        function,
                        type_arguments,
                        |annotation| {
                            generics::resolve_type(
                                layouts,
                                &annotation.kind,
                                resolver.type_bindings,
                                resolver.registry,
                                annotation.span,
                            )
                        },
                        *function_span,
                    )
                })
                .transpose()?;
                let mut parameters = Vec::new();
                let mut supplied = vec![false; function.parameters.len()];
                let parameter_lookup = CallParameterLookup::new(&function.parameters, arguments);
                let mut first_named = None;
                for (position, argument) in arguments.iter().enumerate() {
                    let parameter = if let Some((label, span)) = &argument.label {
                        first_named.get_or_insert(*span);
                        parameter_lookup.named(label).ok_or_else(|| {
                            Diagnostic::new(
                                DiagnosticKind::CallArguments,
                                *span,
                                format!("unknown parameter {label:?} in {name:?}"),
                            )
                        })?
                    } else {
                        let span = syntax.nodes()[argument.expression].span;
                        if let Some(first) = first_named {
                            return Err(Diagnostic::new(
                                DiagnosticKind::CallArguments,
                                span,
                                "positional arguments must precede named arguments",
                            )
                            .with_related(first, "the first named argument is here"));
                        }
                        if position >= supplied.len() {
                            return Err(Diagnostic::new(
                                DiagnosticKind::CallArguments,
                                span,
                                format!(
                                    "too many positional arguments: {name:?} accepts at most {}",
                                    supplied.len(),
                                ),
                            ));
                        }
                        position
                    };
                    if supplied[parameter] {
                        let name = &function.parameters[parameter].name;
                        let mut error = Diagnostic::new(
                            DiagnosticKind::CallArguments,
                            source_argument_span(&syntax, argument),
                            format!("parameter {name:?} was supplied twice"),
                        );
                        // Earlier arguments and their parameter slots are
                        // already retained in source order. Look up the first
                        // occurrence only on failure; successful calls do
                        // not need a second map of diagnostic spans.
                        if let Some(first) = parameters.iter().position(|&slot| slot == parameter) {
                            error = error.with_related(
                                source_argument_span(&syntax, &arguments[first]),
                                "the first argument for this parameter is here",
                            );
                        }
                        return Err(error);
                    }
                    let parameter_info = &function.parameters[parameter];
                    let kind = &types[argument.expression];
                    let span = syntax.nodes()[argument.expression].span;
                    if let Some(inference) = &mut inference {
                        inference.infer_argument(parameter_info, kind, span)?;
                    } else {
                        check_argument(parameter_info, kind, &parameter_info.kind, span)?;
                    }
                    supplied[parameter] = true;
                    parameters.push(parameter);
                }
                for (parameter, supplied) in function.parameters.iter().zip(supplied) {
                    if !supplied && parameter.default.is_none() {
                        return Err(Diagnostic::new(
                            DiagnosticKind::CallArguments,
                            *function_span,
                            format!("missing required argument {:?}", parameter.name),
                        )
                        .with_related(parameter.span, "the required parameter is declared here"));
                    }
                }
                let (id, result) = if let Some(inference) = inference {
                    let bindings = inference.finish(expectations.get(&index), *function_span)?;
                    for (&parameter, argument) in parameters.iter().zip(arguments) {
                        let parameter = &function.parameters[parameter];
                        let span = syntax.nodes()[argument.expression].span;
                        let expected = generics::substitute(
                            &parameter.kind,
                            &bindings,
                            resolver.registry,
                            span,
                        )?;
                        check_argument(parameter, &types[argument.expression], &expected, span)?;
                    }
                    let result = generics::substitute(
                        &function.result,
                        &bindings,
                        resolver.registry,
                        *function_span,
                    )?;
                    let id = if let Some(instances) = &mut resolver.instances {
                        instances.request(
                            id,
                            function,
                            bindings,
                            resolver.registry,
                            *function_span,
                        )?
                    } else {
                        let signature = generics::abstract_call_signature(
                            function,
                            &bindings,
                            &result,
                            resolver.registry,
                            *function_span,
                        )?;
                        node_metadata.insert(index, NodeMetadata::GenericCall(signature));
                        id
                    };
                    (id, result)
                } else {
                    (id, function.result.clone())
                };
                call = Some(ResolvedCall::User {
                    function: id,
                    parameters,
                });
                (result, None)
            }

            ExpressionKind::Integer(_) => (SourceType::from(ValueType::Integer), None),
            ExpressionKind::Float(_) => (SourceType::from(ValueType::Float), None),
            ExpressionKind::Decimal(_) => (SourceType::from(ValueType::Decimal), None),
            ExpressionKind::Boolean(_) => (SourceType::from(ValueType::Boolean), None),
            ExpressionKind::String(_) => (SourceType::from(ValueType::String), None),
            ExpressionKind::Name(name) => {
                if names.contains_key(name) && lookup(scopes, name).is_none() {
                    return Err(Diagnostic::new(
                        DiagnosticKind::FunctionUnsupported,
                        node.span,
                        "function values are not supported; call the function with arguments",
                    ));
                }
                check_name(name, node.span)?;
                let binding = lookup(scopes, name)
                    .ok_or_else(|| unknown_scoped_name(scopes, name, node.span, false))?;
                (binding.kind.clone(), Some(binding.slot))
            }
            ExpressionKind::Group { expression } => (types[*expression].clone(), None),
            ExpressionKind::Conditional {
                branches,
                otherwise,
            } => {
                let first = branches[0].result;
                let kind = &types[first];
                let first_span = syntax.nodes()[first].span;
                require_value(kind, first_span)?;
                for branch in branches {
                    require_conditional_guard(
                        &types[branch.condition],
                        syntax.nodes()[branch.condition].span,
                    )?;
                }
                for result in branches
                    .iter()
                    .skip(1)
                    .map(|branch| branch.result)
                    .chain(std::iter::once(*otherwise))
                {
                    require_type(&types[result], kind, syntax.nodes()[result].span).map_err(
                        |error| {
                            error
                                .with_related(first_span, "the first branch has this result type")
                                .with_help(
                                    "give every branch the same result type; for different outcomes, construct cases of one named variant and inspect them with 'match on'",
                                )
                        },
                    )?;
                }
                (kind.clone(), None)
            }
            ExpressionKind::BitNot {
                operand,
                operator_span,
            } => {
                let kind = &types[*operand];
                integer_operator_requirement(
                    kind,
                    TypeConstraint::Bitwise,
                    kind.is_bitwise(),
                    *operator_span,
                )?;
                (kind.clone(), None)
            }
            ExpressionKind::Negate {
                operand,
                operator_span,
            } => {
                if types[*operand].as_tensor().is_some() {
                    call = Some(ResolvedCall::Tensor(
                        crate::numeric::source_tensor::TensorCall::Unary(
                            crate::numeric::tensor::TensorUnary::Negate,
                        ),
                    ));
                    (types[*operand].clone(), None)
                } else {
                    if !types[*operand].is_numeric() {
                        if let SourceType::Parameter(parameter) = &types[*operand] {
                            return Err(generics::operation(
                                parameter,
                                crate::types::TypeConstraint::Numeric,
                                *operator_span,
                            ));
                        }
                        return Err(type_mismatch(
                            *operator_span,
                            ValueType::Integer,
                            &types[*operand],
                        ));
                    }
                    (types[*operand].clone(), None)
                }
            }
            ExpressionKind::Not {
                operand,
                operator_span,
            } => {
                require_logical_operand(
                    &types[*operand],
                    syntax.nodes()[*operand].span,
                    *operator_span,
                    "not needs one boolean operand",
                )?;
                (SourceType::from(ValueType::Boolean), None)
            }
            ExpressionKind::Logical {
                left,
                right,
                operator_span,
                ..
            } => {
                require_logical_operand(
                    &types[*left],
                    syntax.nodes()[*left].span,
                    *operator_span,
                    "the left operand must be boolean",
                )?;
                require_logical_operand(
                    &types[*right],
                    syntax.nodes()[*right].span,
                    *operator_span,
                    "the right operand must be boolean, even when skipped at runtime",
                )?;
                (SourceType::from(ValueType::Boolean), None)
            }
            ExpressionKind::Binary {
                left,
                right,
                operator,
                operator_span,
            } => {
                use crate::numeric::source_tensor::{tensor_shape, TensorCall};
                if let Some(operation) = TensorCall::operator(*operator).filter(|_| {
                    types[*left].as_tensor().is_some() || types[*right].as_tensor().is_some()
                }) {
                    let left = tensor_shape(&types[*left], syntax.nodes()[*left].span)?;
                    let right = tensor_shape(&types[*right], syntax.nodes()[*right].span)?;
                    types.push(operation.infer_binary(left, right, *operator_span)?);
                    slots.push(None);
                    calls.push(Some(ResolvedCall::Tensor(operation)));
                    continue;
                }
                match operator {
                    BinaryOperator::Add | BinaryOperator::Multiply
                        if types[*left] == ValueType::String => {}
                    BinaryOperator::Equal | BinaryOperator::NotEqual => {
                        require_value(&types[*left], *operator_span)?;
                    }
                    BinaryOperator::Less
                    | BinaryOperator::LessEqual
                    | BinaryOperator::Greater
                    | BinaryOperator::GreaterEqual
                        if types[*left].tuple_elements().is_some() =>
                    {
                        if !types[*left].is_ordered() {
                            return Err(Diagnostic::new(
                                DiagnosticKind::TypeMismatch,
                                *operator_span,
                                "tuple ordering requires numeric elements, including within nested tuples",
                            )
                            .with_help(
                                "use integer, float, bigint or decimal tuple members; string, boolean and collection members are not ordered",
                            ));
                        }
                    }
                    operator if operator.is_comparison() && types[*left].is_ordered() => {}
                    operator if operator.is_integer_only() => {
                        require_integer_operation(&types[*left], *operator, *operator_span)?;
                    }
                    _ => {
                        if !types[*left].is_numeric() {
                            if let SourceType::Parameter(parameter) = &types[*left] {
                                let constraint = if operator.is_comparison() {
                                    crate::types::TypeConstraint::Comparable
                                } else {
                                    crate::types::TypeConstraint::Numeric
                                };
                                return Err(generics::operation(
                                    parameter,
                                    constraint,
                                    *operator_span,
                                ));
                            }
                            return Err(type_mismatch(
                                *operator_span,
                                ValueType::Integer,
                                &types[*left],
                            ));
                        }
                    }
                }
                let right_type = if (*operator == BinaryOperator::Multiply
                    && types[*left] == ValueType::String)
                    || uses_integer_count(&types[*left], *operator)
                {
                    SourceType::from(ValueType::Integer)
                } else {
                    types[*left].clone()
                };
                require_type(&types[*right], &right_type, *operator_span).map_err(|error| {
                    error
                        .with_related(
                            syntax.nodes()[*left].span,
                            format!("left operand has type {}", types[*left]),
                        )
                        .with_related(
                            syntax.nodes()[*right].span,
                            format!("right operand has type {}", types[*right]),
                        )
                })?;
                let kind = if operator.is_comparison() {
                    SourceType::from(ValueType::Boolean)
                } else {
                    types[*left].clone()
                };
                (kind, None)
            }
        };
        types.push(kind);
        slots.push(slot);
        calls.push(call);
    }
    let kind = types[syntax.root()].clone();
    let types = types
        .iter()
        .zip(syntax.nodes())
        .map(|(kind, node)| {
            kind.intern(resolver.registry)
                .map_err(|e| type_info::failure(e, node.span))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let runtime_reads = has_type_query.then(|| unevaluated::runtime_reads(&syntax, &slots, &calls));
    Ok(ResolvedExpression {
        syntax,
        slots,
        runtime_reads,
        kind,
        types,
        calls,
        node_metadata,
    })
}

pub(crate) fn resolve_standalone(
    expression: &Expression,
) -> Result<ResolvedExpression, Diagnostic> {
    resolve_closed_expression(expression.clone())
}

/// Resolve an owned expression whose names have already been closed over.
pub(crate) fn resolve_closed_expression(
    syntax: Expression,
) -> Result<ResolvedExpression, Diagnostic> {
    let mut registry = TypeRegistryBuilder::new(TypeLimits::default())
        .map_err(|e| type_info::failure(e, Span::default()))?;
    Resolver::new(
        &[],
        &HashMap::new(),
        &nominal::Layouts::new(),
        &mut registry,
    )
    .expression(syntax)
}

fn source_argument_span(syntax: &Expression, argument: &crate::ast::CallArgument) -> Span {
    argument
        .label
        .as_ref()
        .map_or(syntax.nodes()[argument.expression].span, |(_, span)| *span)
}

fn check_argument(
    parameter: &ParameterInfo,
    found: &SourceType,
    expected: &SourceType,
    span: Span,
) -> Result<(), Diagnostic> {
    require_type(found, expected, span).map_err(|error| {
        error.with_related(
            parameter.span,
            format!("parameter {:?} is declared here", parameter.name),
        )
    })
}

#[inline(never)]
fn check_native_intrinsic(
    intrinsic: NativeIntrinsic,
    profile: NativeProfile,
    pure: bool,
    span: Span,
    has_no_type_arguments: bool,
    arguments: &[crate::ast::CallArgument],
) -> Result<(), Diagnostic> {
    if !intrinsic.available(profile) {
        return Err(Diagnostic::new(
            DiagnosticKind::NativeUnsupported,
            span,
            "this intrinsic is unavailable in the selected execution environment",
        )
        .with_help(
            if intrinsic == NativeIntrinsic::Value(NativeValueOp::AddressOf) {
                "use explicit local address inspection or a compatible native Linux/Windows/kernel target"
            } else {
                "use a compatible x86-64 UEFI firmware or kernel target"
            },
        ));
    }
    if !has_no_type_arguments
        || arguments.len() != intrinsic.arity()
        || arguments.iter().any(|argument| argument.label.is_some())
    {
        return Err(Diagnostic::new(
            DiagnosticKind::CallArguments,
            span,
            format!(
                "expected {} positional arguments and no type arguments",
                intrinsic.arity()
            ),
        ));
    }
    if pure {
        return Err(Diagnostic::new(
            DiagnosticKind::ImpureFunction,
            span,
            "pure functions cannot use native platform effects",
        ));
    }
    Ok(())
}

fn fixed_type(kind: &SourceType) -> bool {
    kind.as_primitive()
        .and_then(ValueType::fixed_integer_width)
        .is_some()
}

fn require_conditional_guard(kind: &SourceType, span: Span) -> Result<(), Diagnostic> {
    require_type(kind, ValueType::Boolean, span).map_err(|error| {
        error.with_help(
            "if and elif need a Boolean guard; use true or false, a comparison, or a Boolean value",
        )
    })
}
pub(crate) fn require_type(
    found: impl Into<SourceType>,
    expected: impl Into<SourceType>,
    span: Span,
) -> Result<(), Diagnostic> {
    let found = found.into();
    let expected = expected.into();
    if found == expected {
        Ok(())
    } else {
        let error = type_mismatch(span, &expected, &found);
        if let (Some(expected), Some(found)) =
            (expected.nominal_declaration(), found.nominal_declaration())
        {
            return Err(error
                .with_related(expected, "the expected type is declared here")
                .with_related(found, "the actual type is declared here"));
        }
        Err(error)
    }
}

#[inline(never)]
fn require_logical_operand(
    found: &SourceType,
    operand_span: Span,
    operator_span: Span,
    requirement: &'static str,
) -> Result<(), Diagnostic> {
    require_type(found, ValueType::Boolean, operator_span).map_err(|error| {
        error
            .with_related(operand_span, requirement)
            .with_help("use a boolean expression, such as an explicit comparison")
    })
}

fn check_pattern_arity(
    shape: &str,
    expected: usize,
    actual: usize,
    span: Span,
) -> Result<(), Diagnostic> {
    if actual == expected {
        return Ok(());
    }
    Err(Diagnostic::new(
        DiagnosticKind::TypeMismatch,
        span,
        format!("{shape} destructuring requires {expected} elements, found {actual}"),
    ))
}

fn require_value(kind: impl Into<SourceType>, span: Span) -> Result<(), Diagnostic> {
    if kind.into() == ValueType::Unit {
        Err(Diagnostic::new(
            DiagnosticKind::InvalidReturn,
            span,
            "a unit call is allowed only as a standalone statement",
        ))
    } else {
        Ok(())
    }
}

pub(crate) fn require_annotation(
    annotation: Option<crate::ast::TypeAnnotation>,
    found: impl Into<SourceType>,
    span: Span,
) -> Result<(), Diagnostic> {
    if let Some(annotation) = annotation {
        require_type(found, annotation.kind, span).map_err(|error| {
            error.with_related(annotation.span, "the binding's type is declared here")
        })?;
    }
    Ok(())
}

pub(crate) fn check_name(name: &str, span: Span) -> Result<(), Diagnostic> {
    if matches!(
        name,
        "let"
            | "bind"
            | "var"
            | "mut"
            | "println"
            | "print"
            | "write"
            | "eprint"
            | "ewrite"
            | "true"
            | "false"
            | "and"
            | "or"
            | "not"
            | "if"
            | "elif"
            | "else"
            | "while"
            | "break"
            | "continue"
            | "funcra"
            | "pure"
            | "return"
            | "needs"
            | "ensures"
            | "assert"
    ) {
        Err(Diagnostic::new(
            DiagnosticKind::ReservedName,
            span,
            format!("{name:?} is reserved and cannot be used as a variable"),
        )
        .with_help(
            "choose a name that is not a statement word, boolean literal, or logical operator",
        ))
    } else {
        Ok(())
    }
}

pub(crate) fn unknown_name(name: &str, span: Span) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::UnknownName,
        span,
        format!("unknown variable {name:?}"),
    )
    .with_help("declare the variable with bind or var before using it in this scope")
}

fn unique_nearby_binding<'a>(
    scopes: &'a [Scope],
    name: &str,
    mutable_only: bool,
) -> Option<&'a str> {
    if !(3..=64).contains(&name.len()) || !name.is_ascii() {
        return None;
    }
    let mut suggestion = None;
    for scope in scopes.iter().rev() {
        for candidate in scope.keys() {
            if !(3..=64).contains(&candidate.len())
                || !candidate.is_ascii()
                || suggestion == Some(candidate.as_str())
                || !single_identifier_edit(name.as_bytes(), candidate.as_bytes())
            {
                continue;
            }
            // Resolve through the same lexical view as the failed lookup:
            // a hidden mutable declaration cannot make its immutable shadow assignable.
            if mutable_only && !lookup(scopes, candidate).is_some_and(|binding| binding.mutable) {
                continue;
            }
            if suggestion.is_some() {
                return None;
            }
            suggestion = Some(candidate.as_str());
        }
    }
    suggestion
}

fn single_identifier_edit(left: &[u8], right: &[u8]) -> bool {
    if left.len().abs_diff(right.len()) > 1 {
        return false;
    }
    let prefix = left.iter().zip(right).take_while(|(a, b)| a == b).count();
    let (a, b) = (&left[prefix..], &right[prefix..]);
    if a.len() == b.len() {
        return !a.is_empty()
            && (a[1..] == b[1..]
                || (a.len() >= 2 && a[0] == b[1] && a[1] == b[0] && a[2..] == b[2..]));
    }
    let (short, long) = if a.len() < b.len() { (a, b) } else { (b, a) };
    short == &long[1..]
}

fn unknown_scoped_name(scopes: &[Scope], name: &str, span: Span, mutable_only: bool) -> Diagnostic {
    let diagnostic = unknown_name(name, span);
    match unique_nearby_binding(scopes, name, mutable_only) {
        Some(candidate) => diagnostic.with_help(format!("did you mean {candidate:?}?")),
        None => diagnostic,
    }
}

fn loop_control(span: Span) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::LoopControl,
        span,
        "loop control used outside a while or repeat body",
    )
    .with_help("put break; or continue; inside the while or repeat loop it should control")
}

#[cfg(test)]
mod retirement_plan_tests {
    use super::{ResolvedProgram, ResolvedStatement};

    fn plan(source: &str) -> ResolvedProgram {
        crate::compile(source).unwrap()
    }

    #[test]
    fn nested_scopes_retire_only_their_own_binding_slots() {
        let program = plan(
            "bind root = [1.0]; { bind outer = [2.0]; { bind inner = [3.0]; } print(outer); } print(root);",
        );
        let retirements: Vec<Vec<usize>> = program
            .statements
            .iter()
            .filter_map(|operation| match &operation.kind {
                ResolvedStatement::Retire { slots } => Some(slots.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(retirements, vec![vec![2], vec![1]]);
        // Internal bookkeeping is excluded from observable statement counts.
        assert_eq!(program.statement_count(), 5);
    }

    #[test]
    fn loop_transfers_retire_exited_scopes_but_preserve_repeat_index() {
        let program = plan(
            "bind carried = [1.0]; repeat 2 as i { bind body = [2.0]; if i == 0 { bind leaf = [3.0]; continue; } if i == 1 { bind leaf2 = [4.0]; break; } print(i); } print(carried);",
        );
        let transfers: Vec<(usize, Vec<usize>)> = program
            .statements
            .iter()
            .filter_map(|operation| match &operation.kind {
                ResolvedStatement::LoopControl { target, retire } => {
                    Some((*target, retire.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(transfers.len(), 2);
        assert_eq!(transfers[0].1, vec![3, 4]);
        assert_eq!(transfers[1].1, vec![3, 5]);
        assert!(matches!(
            program.statements[transfers[0].0].kind,
            ResolvedStatement::RepeatNext { index_slot: 2 }
        ));
        let exit = transfers[1].0;
        assert!(matches!(
            &program.statements[exit].kind,
            ResolvedStatement::Retire { slots } if slots == &[1, 2]
        ));
        assert!(program.statements.iter().any(|operation| matches!(
            operation.kind,
            ResolvedStatement::RepeatGuard { target, .. } if target == exit
        )));
        // Loop control itself only retires lexical bindings from the body.
        assert!(transfers
            .iter()
            .all(|(_, slots)| !slots.contains(&0) && !slots.contains(&2)));
    }
}

#[cfg(test)]
mod name_diagnostic_tests {
    fn help(source: &str) -> String {
        let Err(diagnostic) = crate::compile(source) else {
            panic!("expected an unknown-name diagnostic");
        };
        diagnostic.help.unwrap()
    }

    #[test]
    fn suggests_only_a_unique_visible_neighbor() {
        assert!(help("bind number = 1; print(numbr);").contains(r#"did you mean "number"?"#));
        assert!(help("bind number = 1; print(nubmer);").contains(r#"did you mean "number"?"#));
        assert!(
            !help("bind counter = 1; bind coumter = 2; print(coulter);").contains("did you mean")
        );
        assert!(!help("if true { bind hidden = 1; } print(hiddden);").contains("did you mean"));
    }

    #[test]
    fn assignment_suggestion_respects_mutability_and_shadowing() {
        assert!(help("var number = 1; numbr = 2;").contains(r#"did you mean "number"?"#));
        assert!(!help("bind number = 1; numbr = 2;").contains("did you mean"));
        assert!(
            !help("var number = 1; if true { bind number = 2; numbr = 3; }")
                .contains("did you mean")
        );
    }
}

#[cfg(test)]
mod assignment_diagnostic_tests {
    #[test]
    fn rejected_compound_operands_point_at_rhs_and_name_the_target() {
        for (source, rhs) in [
            (r#"var word = "scarp"; word += 5;"#, "5"),
            (r#"var count = 8; count += "more";"#, r#""more""#),
            (r#"var mask = 8; mask &= "more";"#, r#""more""#),
        ] {
            let Err(diagnostic) = crate::compile(source) else {
                panic!("expected an incompatible-operand diagnostic");
            };
            assert_eq!(&source[diagnostic.span.start..diagnostic.span.end], rhs);
            assert_eq!(diagnostic.related.len(), 1);
        }
    }
}
