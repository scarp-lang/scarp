//! Semantic type identities. Source-language legality is checked separately.
mod source;
pub use source::{
    ArrayType, ListType, MapType, RecordType, SourceType, TensorType, TupleType, TypeParameter,
    VariantType, MAX_ARRAY_LENGTH, MAX_COMPOSITE_DEPTH, MAX_EXPANDED_VALUE_NODES, MAX_LIST_LENGTH,
    MAX_MAP_ENTRIES, MAX_RECORD_FIELDS, MAX_SOURCE_TYPE_NODES, MAX_TUPLE_ARITY, MAX_TUPLE_DEPTH,
    MAX_VARIANT_CASES,
};

pub(crate) use source::{BuiltinVariant, NominalKind};

/// Built-in requirements that can be checked without implicit conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeConstraint {
    Numeric,
    Comparable,
    Integral,
    Bitwise,
    /// A key accepted by deterministic maps: integer, bigint, boolean or string.
    MapKey,
}

impl fmt::Display for TypeConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Numeric => "Numeric",
            Self::Comparable => "Comparable",
            Self::Integral => "Integral",
            Self::Bitwise => "Bitwise",
            Self::MapKey => "MapKey",
        })
    }
}

impl TypeConstraint {
    pub(crate) const fn implies(self, required: Self) -> bool {
        match self {
            Self::Bitwise => matches!(
                required,
                Self::Comparable | Self::Numeric | Self::Integral | Self::Bitwise
            ),
            Self::Integral => matches!(required, Self::Comparable | Self::Numeric | Self::Integral),
            Self::Numeric => matches!(required, Self::Numeric | Self::Comparable),
            Self::Comparable => matches!(required, Self::Comparable),
            Self::MapKey => matches!(required, Self::MapKey),
        }
    }
}

use std::{
    collections::HashMap,
    fmt,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
};

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrimitiveType {
    Unit,
    Integer,
    Float,
    Vector,
    Integers,
    Tile,
    Boolean,
    String,
    BigInt,
    Decimal,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    I128,
    U128,
    Isize,
    Usize,
}

impl PrimitiveType {
    pub const ALL: &'static [Self] = &[
        Self::Unit,
        Self::Integer,
        Self::Float,
        Self::Vector,
        Self::Integers,
        Self::Tile,
        Self::Boolean,
        Self::String,
        Self::BigInt,
        Self::Decimal,
        Self::I8,
        Self::U8,
        Self::I16,
        Self::U16,
        Self::I32,
        Self::U32,
        Self::I64,
        Self::U64,
        Self::I128,
        Self::U128,
        Self::Isize,
        Self::Usize,
    ];
    pub const fn id(self) -> TypeId {
        TypeId(self as u64)
    }
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "unit" => Self::Unit,
            "integer" => Self::Integer,
            "float" => Self::Float,
            "vector" => Self::Vector,
            "integers" => Self::Integers,
            "tile" => Self::Tile,
            "boolean" => Self::Boolean,
            "string" => Self::String,
            "bigint" => Self::BigInt,
            "decimal" => Self::Decimal,
            "i8" => Self::I8,
            "u8" => Self::U8,
            "i16" => Self::I16,
            "u16" => Self::U16,
            "i32" => Self::I32,
            "u32" => Self::U32,
            "i64" => Self::I64,
            "u64" => Self::U64,
            "i128" => Self::I128,
            "u128" => Self::U128,
            "isize" => Self::Isize,
            "usize" => Self::Usize,
            _ => return None,
        })
    }
    pub(crate) fn is_numeric(self) -> bool {
        self.is_integral() || matches!(self, Self::Float | Self::Decimal)
    }

    pub(crate) fn is_integral(self) -> bool {
        self.is_bitwise() || matches!(self, Self::BigInt)
    }

    pub(crate) fn is_bitwise(self) -> bool {
        matches!(self, Self::Integer) || self.fixed_integer_width().is_some()
    }
    /// Fixed-width integer layout in bits, with its signedness.
    pub const fn fixed_integer_width(self) -> Option<(u32, bool)> {
        Some(match self {
            Self::I8 => (8, true),
            Self::U8 => (8, false),
            Self::I16 => (16, true),
            Self::U16 => (16, false),
            Self::I32 => (32, true),
            Self::U32 => (32, false),
            Self::I64 | Self::Isize => (64, true),
            Self::U64 | Self::Usize => (64, false),
            Self::I128 => (128, true),
            Self::U128 => (128, false),
            _ => return None,
        })
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Unit => "unit",
            Self::Integer => "integer",
            Self::Float => "float",
            Self::Vector => "vector",
            Self::Integers => "integers",
            Self::Tile => "tile",
            Self::Boolean => "boolean",
            Self::String => "string",
            Self::BigInt => "bigint",
            Self::Decimal => "decimal",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I16 => "i16",
            Self::U16 => "u16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::I128 => "i128",
            Self::U128 => "u128",
            Self::Isize => "isize",
            Self::Usize => "usize",
        }
    }
}
impl fmt::Display for PrimitiveType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// Primitive identities are universal. Composite handles include a private arena
// identity, so equal local indices from unrelated registries cannot alias.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct TypeId(u64);
impl fmt::Debug for TypeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("TypeId").field(&self.index()).finish()
    }
}
impl TypeId {
    pub fn index(self) -> usize {
        (self.0 & u64::from(u32::MAX)) as usize
    }
    pub fn primitive(self) -> Option<PrimitiveType> {
        (self.0 < PrimitiveType::ALL.len() as u64).then(|| PrimitiveType::ALL[self.index()])
    }
    fn arena(self) -> u32 {
        (self.0 >> 32) as u32
    }
}
impl fmt::Display for TypeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(kind) = self.primitive() {
            kind.fmt(f)
        } else {
            write!(f, "type#{}", self.index())
        }
    }
}

pub(crate) fn type_mismatch(
    span: crate::diagnostics::Span,
    expected: impl fmt::Display,
    found: impl fmt::Display,
) -> crate::diagnostics::Diagnostic {
    crate::diagnostics::Diagnostic::new(crate::diagnostics::DiagnosticKind::TypeMismatch,span,format!("expected {expected}, found {found}"))
        .with_help("keep primitive types consistent; numeric operands must share a numeric kind, logic requires booleans")
}
impl From<PrimitiveType> for TypeId {
    fn from(value: PrimitiveType) -> Self {
        value.id()
    }
}

/// Compiler-assigned declaration identity, scoped to a registry, not a name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DefinitionId {
    pub module: u32,
    pub declaration: u32,
}
impl DefinitionId {
    // Reserved module IDs cannot collide with any source module.
    pub(crate) const BUILTIN_OPTION: Self = Self {
        module: u32::MAX,
        declaration: 0,
    };
    pub(crate) const BUILTIN_RESULT: Self = Self {
        module: u32::MAX,
        declaration: 1,
    };
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FunctionEffect {
    Pure,
    Impure,
}

// Children are IDs rather than owned subtrees. Fixed arrays use Sequence
// with a length; a length-free Sequence remains a tooling descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TypeKind {
    Primitive(PrimitiveType),
    Tuple(Box<[TypeId]>),
    /// Structural alternatives, not a declared variant. Interning flattens
    /// unions, removes duplicates and orders members by exact arena identity.
    Union(Box<[TypeId]>),
    Record {
        definition: DefinitionId,
        fields: Box<[TypeId]>,
    },
    Variant {
        definition: DefinitionId,
        cases: Box<[Option<TypeId>]>,
    },
    Sequence {
        element: TypeId,
        length: Option<u64>,
    },
    Mapping {
        key: TypeId,
        value: TypeId,
    },
    Applied {
        constructor: DefinitionId,
        arguments: Box<[TypeId]>,
    },
    Parameter {
        binder: DefinitionId,
        index: u32,
    },
    Function {
        parameters: Box<[TypeId]>,
        result: TypeId,
        effect: FunctionEffect,
    },
    Tensor {
        element: TypeId,
        dimensions: Box<[Option<u64>]>,
    },
}
impl TypeKind {
    fn children(&self) -> impl Iterator<Item = TypeId> + '_ {
        let (single, others): (Option<TypeId>, &[TypeId]) = match self {
            Self::Tuple(values) | Self::Union(values) | Self::Record { fields: values, .. } => {
                (None, values)
            }
            Self::Sequence { element, .. } | Self::Tensor { element, .. } => (Some(*element), &[]),
            Self::Mapping { key, value } => (Some(*key), std::slice::from_ref(value)),
            Self::Applied { arguments, .. } => (None, arguments),
            Self::Function {
                parameters, result, ..
            } => (Some(*result), parameters),
            _ => (None, &[]),
        };
        let cases = match self {
            Self::Variant { cases, .. } => cases.as_ref(),
            _ => &[],
        };
        single
            .into_iter()
            .chain(others.iter().copied())
            .chain(cases.iter().copied().flatten())
    }
    // A concrete Option/Result still has two checked source-level cases,
    // even though its canonical Applied descriptor retains only the concrete
    // type arguments. Keep the original variant arity/component accounting.
    pub(crate) fn builtin_variant_cases(&self) -> Option<[Option<TypeId>; 2]> {
        let Self::Applied {
            constructor,
            arguments,
        } = self
        else {
            return None;
        };
        match (*constructor, arguments.as_ref()) {
            (DefinitionId::BUILTIN_OPTION, [some]) => Some([None, Some(*some)]),
            (DefinitionId::BUILTIN_RESULT, [ok, err]) => Some([Some(*ok), Some(*err)]),
            _ => None,
        }
    }
    fn width(&self) -> usize {
        if let Some(cases) = self.builtin_variant_cases() {
            return cases.len();
        }
        match self {
            Self::Tuple(v) | Self::Union(v) | Self::Record { fields: v, .. } => v.len(),
            Self::Variant { cases, .. } => cases.len(),
            Self::Applied { arguments, .. } => arguments.len(),
            Self::Function { parameters, .. } => parameters.len(),
            Self::Tensor { dimensions, .. } => dimensions.len(),
            _ => 0,
        }
    }
    fn components(&self) -> Option<usize> {
        if let Some(cases) = self.builtin_variant_cases() {
            return Some(cases.len());
        }
        if let Self::Variant { cases, .. } = self {
            return Some(cases.len());
        }
        let children = self.children().count();
        children.checked_add(if let Self::Tensor { dimensions, .. } = self {
            dimensions.len()
        } else {
            0
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypeLimits {
    /// Unique types, including the primitives listed by `PrimitiveType::ALL`.
    pub max_types: usize,
    /// Retained child references and tensor axis descriptors, not process bytes.
    pub max_components: usize,
    pub max_depth: usize,
    pub max_arity: usize,
}
impl Default for TypeLimits {
    fn default() -> Self {
        Self {
            max_types: 65_536,
            max_components: 8_388_608,
            max_depth: 64,
            max_arity: 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeResource {
    Types,
    Components,
    Depth,
    Arity,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeRegistryError {
    InvalidLimits,
    UnknownType(TypeId),
    UnresolvedRecord,
    UnresolvedVariant,
    UnresolvedParameter,
    EmptyUnion,
    UnitUnionMember,
    Limit {
        resource: TypeResource,
        limit: usize,
    },
    Allocation,
    IdentityExhausted,
}
impl fmt::Display for TypeRegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimits => f.write_str(
                "type limits require room for all primitives, positive depth and 32-bit indices",
            ),
            Self::UnresolvedRecord => f.write_str("record type was not resolved"),
            Self::UnresolvedVariant => f.write_str("variant type was not resolved"),
            Self::UnresolvedParameter => f.write_str("type parameter binder was not resolved"),
            Self::EmptyUnion => f.write_str("a type union needs at least one alternative"),
            Self::UnitUnionMember => f.write_str("a type union cannot contain unit"),
            Self::UnknownType(_) => f.write_str("type handle does not belong to this registry"),
            Self::Limit { resource, limit } => {
                write!(f, "semantic type {resource:?} limit of {limit} exceeded")
            }
            Self::Allocation => f.write_str("unable to reserve semantic type storage"),
            Self::IdentityExhausted => f.write_str("semantic type registry identities exhausted"),
        }
    }
}
impl std::error::Error for TypeRegistryError {}

static PRIMITIVES: [TypeKind; PrimitiveType::ALL.len()] = [
    TypeKind::Primitive(PrimitiveType::Unit),
    TypeKind::Primitive(PrimitiveType::Integer),
    TypeKind::Primitive(PrimitiveType::Float),
    TypeKind::Primitive(PrimitiveType::Vector),
    TypeKind::Primitive(PrimitiveType::Integers),
    TypeKind::Primitive(PrimitiveType::Tile),
    TypeKind::Primitive(PrimitiveType::Boolean),
    TypeKind::Primitive(PrimitiveType::String),
    TypeKind::Primitive(PrimitiveType::BigInt),
    TypeKind::Primitive(PrimitiveType::Decimal),
    TypeKind::Primitive(PrimitiveType::I8),
    TypeKind::Primitive(PrimitiveType::U8),
    TypeKind::Primitive(PrimitiveType::I16),
    TypeKind::Primitive(PrimitiveType::U16),
    TypeKind::Primitive(PrimitiveType::I32),
    TypeKind::Primitive(PrimitiveType::U32),
    TypeKind::Primitive(PrimitiveType::I64),
    TypeKind::Primitive(PrimitiveType::U64),
    TypeKind::Primitive(PrimitiveType::I128),
    TypeKind::Primitive(PrimitiveType::U128),
    TypeKind::Primitive(PrimitiveType::Isize),
    TypeKind::Primitive(PrimitiveType::Usize),
];
static NEXT_ARENA: AtomicU32 = AtomicU32::new(1);

#[derive(Debug)]
struct Entry {
    kind: Arc<TypeKind>,
    depth: usize,
}
#[derive(Debug)]
struct Storage {
    arena: u32,
    entries: Vec<Entry>,
}

#[derive(Clone)]
pub struct TypeRegistry {
    storage: Arc<Storage>,
}
impl fmt::Debug for TypeRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}
impl Default for TypeRegistry {
    fn default() -> Self {
        Self {
            storage: Arc::new(Storage {
                arena: 0,
                entries: Vec::new(),
            }),
        }
    }
}
impl TypeRegistry {
    pub fn len(&self) -> usize {
        PRIMITIVES.len() + self.storage.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn get(&self, id: TypeId) -> Option<&TypeKind> {
        if id.primitive().is_some() {
            return PRIMITIVES.get(id.index());
        }
        self.entry(id).map(|entry| entry.kind.as_ref())
    }
    fn entry(&self, id: TypeId) -> Option<&Entry> {
        (id.arena() == self.storage.arena)
            .then(|| id.index().checked_sub(PRIMITIVES.len()))
            .flatten()
            .and_then(|index| self.storage.entries.get(index))
    }
    pub fn depth(&self, id: TypeId) -> Option<usize> {
        if id.primitive().is_some() {
            Some(1)
        } else {
            self.entry(id).map(|entry| entry.depth)
        }
    }
    pub fn equivalent(&self, left: TypeId, right: TypeId) -> Result<bool, TypeRegistryError> {
        for id in [left, right] {
            self.get(id).ok_or(TypeRegistryError::UnknownType(id))?;
        }
        Ok(left == right)
    }

    /// Whether a callable value with `candidate` signature may be used where
    /// `expected` is required. This is a semantic-type query, not source-level
    /// function-value support: Scarp still calls user functions by name.
    ///
    /// Parameters and results are invariant (their TypeIds must match exactly).
    /// A pure function may fill an impure callable slot, but not the reverse.
    /// In particular, this does not make signatures from distinct registries
    /// interchangeable, or implement default arguments, captures or closures.
    ///
    /// Both handles are validated before comparing kinds, even if one is not a
    /// function. Non-callable types are incompatible rather than an error.
    pub fn accepts_callable(
        &self,
        expected: TypeId,
        candidate: TypeId,
    ) -> Result<bool, TypeRegistryError> {
        let expected_kind = self
            .get(expected)
            .ok_or(TypeRegistryError::UnknownType(expected))?;
        let candidate_kind = self
            .get(candidate)
            .ok_or(TypeRegistryError::UnknownType(candidate))?;
        match (expected_kind, candidate_kind) {
            (
                TypeKind::Function {
                    parameters: expected_parameters,
                    result: expected_result,
                    effect: expected_effect,
                },
                TypeKind::Function {
                    parameters: candidate_parameters,
                    result: candidate_result,
                    effect: candidate_effect,
                },
            ) => Ok(expected_parameters == candidate_parameters
                && expected_result == candidate_result
                && (expected_effect == candidate_effect
                    || (*expected_effect == FunctionEffect::Impure
                        && *candidate_effect == FunctionEffect::Pure))),
            _ => Ok(false),
        }
    }
    pub fn iter(&self) -> impl Iterator<Item = (TypeId, &TypeKind)> {
        PRIMITIVES
            .iter()
            .enumerate()
            .map(|(index, kind)| (TypeId(index as u64), kind))
            .chain(
                self.storage
                    .entries
                    .iter()
                    .enumerate()
                    .map(|(index, entry)| {
                        (
                            TypeId(
                                (u64::from(self.storage.arena) << 32)
                                    | (index + PRIMITIVES.len()) as u64,
                            ),
                            entry.kind.as_ref(),
                        )
                    }),
            )
    }
}

// Independent work and fan-out bounds for a join. Configured registry limits
// may reduce the number of retained members further.
const MAX_UNION_INPUTS: usize = 1024;
const MAX_UNION_MEMBERS: usize = 32;

pub struct TypeRegistryBuilder {
    storage: Storage,
    index: HashMap<Arc<TypeKind>, TypeId>,
    limits: TypeLimits,
    components: usize,
}
impl TypeRegistryBuilder {
    pub fn new(limits: TypeLimits) -> Result<Self, TypeRegistryError> {
        if limits.max_types < PRIMITIVES.len()
            || limits.max_types > u32::MAX as usize
            || limits.max_depth == 0
        {
            return Err(TypeRegistryError::InvalidLimits);
        }
        let mut arena = NEXT_ARENA.load(Ordering::Relaxed);
        loop {
            let next = arena
                .checked_add(1)
                .ok_or(TypeRegistryError::IdentityExhausted)?;
            match NEXT_ARENA.compare_exchange_weak(
                arena,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => arena = actual,
            }
        }
        Ok(Self {
            storage: Storage {
                arena,
                entries: Vec::new(),
            },
            index: HashMap::new(),
            limits,
            components: 0,
        })
    }
    pub fn len(&self) -> usize {
        PRIMITIVES.len() + self.storage.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn component_count(&self) -> usize {
        self.components
    }
    pub(crate) fn depth(&self, id: TypeId) -> Option<usize> {
        if id.primitive().is_some() {
            return Some(1);
        }
        if id.arena() != self.storage.arena {
            return None;
        }
        self.storage
            .entries
            .get(id.index().checked_sub(PRIMITIVES.len())?)
            .map(|entry| entry.depth)
    }
    pub fn intern(&mut self, kind: TypeKind) -> Result<TypeId, TypeRegistryError> {
        match kind {
            TypeKind::Union(members) => self.intern_union(&members),
            kind => self.intern_canonical(kind),
        }
    }

    fn intern_union(&mut self, inputs: &[TypeId]) -> Result<TypeId, TypeRegistryError> {
        if inputs.is_empty() {
            return Err(TypeRegistryError::EmptyUnion);
        }
        if inputs.len() > MAX_UNION_INPUTS {
            return Err(TypeRegistryError::Limit {
                resource: TypeResource::Arity,
                limit: MAX_UNION_INPUTS,
            });
        }

        let limit = self.limits.max_arity.min(MAX_UNION_MEMBERS);
        let mut members = Vec::<TypeId>::new();
        let mut insert = |id: TypeId| -> Result<(), TypeRegistryError> {
            if id == PrimitiveType::Unit.id() {
                return Err(TypeRegistryError::UnitUnionMember);
            }
            let Err(position) = members.binary_search_by_key(&id.0, |member| member.0) else {
                return Ok(());
            };
            // Delay the first insertion's arity check: a singleton normalizes
            // to its member and has no registry width of its own.
            if !members.is_empty() && members.len() >= limit {
                return Err(TypeRegistryError::Limit {
                    resource: TypeResource::Arity,
                    limit,
                });
            }
            members
                .try_reserve(1)
                .map_err(|_| TypeRegistryError::Allocation)?;
            members.insert(position, id);
            Ok(())
        };

        for &id in inputs {
            if id.primitive().is_some() {
                insert(id)?;
                continue;
            }
            let entry = (id.arena() == self.storage.arena)
                .then(|| id.index().checked_sub(PRIMITIVES.len()))
                .flatten()
                .and_then(|index| self.storage.entries.get(index))
                .ok_or(TypeRegistryError::UnknownType(id))?;
            if let TypeKind::Union(nested) = entry.kind.as_ref() {
                // All allocated unions are already flat and contain checked
                // handles, so no recursive walk or second arena lookup is needed.
                for &member in nested.iter() {
                    insert(member)?;
                }
            } else {
                insert(id)?;
            }
        }

        if let [member] = members.as_slice() {
            return Ok(*member);
        }
        self.intern_canonical(TypeKind::Union(members.into_boxed_slice()))
    }

    fn intern_canonical(&mut self, kind: TypeKind) -> Result<TypeId, TypeRegistryError> {
        if let TypeKind::Primitive(kind) = kind {
            return Ok(kind.id());
        }
        let limit = |resource, limit| TypeRegistryError::Limit { resource, limit };
        if kind.width() > self.limits.max_arity {
            return Err(limit(TypeResource::Arity, self.limits.max_arity));
        }
        let mut depth = 1usize;
        for child in kind.children() {
            let child = self
                .depth(child)
                .ok_or(TypeRegistryError::UnknownType(child))?;
            depth = depth.max(
                child
                    .checked_add(1)
                    .ok_or(limit(TypeResource::Depth, self.limits.max_depth))?,
            );
        }
        if depth > self.limits.max_depth {
            return Err(limit(TypeResource::Depth, self.limits.max_depth));
        }
        if let Some(&id) = self.index.get(&kind) {
            return Ok(id);
        }
        if self.len() >= self.limits.max_types {
            return Err(limit(TypeResource::Types, self.limits.max_types));
        }
        let components = kind
            .components()
            .and_then(|count| self.components.checked_add(count))
            .filter(|count| *count <= self.limits.max_components)
            .ok_or(limit(TypeResource::Components, self.limits.max_components))?;
        self.storage
            .entries
            .try_reserve(1)
            .map_err(|_| TypeRegistryError::Allocation)?;
        self.index
            .try_reserve(1)
            .map_err(|_| TypeRegistryError::Allocation)?;
        let id = TypeId((u64::from(self.storage.arena) << 32) | self.len() as u64);
        let kind = Arc::new(kind);
        self.storage.entries.push(Entry {
            kind: Arc::clone(&kind),
            depth,
        });
        self.index.insert(kind, id);
        self.components = components;
        Ok(id)
    }
    pub fn finish(self) -> TypeRegistry {
        TypeRegistry {
            storage: Arc::new(self.storage),
        }
    }
}
