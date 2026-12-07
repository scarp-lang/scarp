//! Bounded immutable tuple storage and escaped nested display.
use super::Value;
use crate::types::SourceType;
use std::{
    fmt::{self, Write},
    sync::Arc,
};

#[derive(Debug, Clone)]
pub struct TupleValue(Arc<TupleStorage>);
#[derive(Debug)]
struct TupleStorage {
    elements: Box<[Value]>,
    kind: SourceType,
    work: u64,
    capture: usize,
    utf8_bytes: usize,
}
impl PartialEq for TupleValue {
    fn eq(&self, other: &Self) -> bool {
        self.0.kind == other.0.kind && self.0.elements == other.0.elements
    }
}
impl Eq for TupleValue {}
impl TupleValue {
    /// Reject invalid arity, depth, type complexity or unit members.
    /// Ownership is consumed; subsequent clones share immutable storage.
    pub fn new(elements: Vec<Value>) -> Option<Self> {
        if elements.is_empty() || elements.len() > crate::types::MAX_TUPLE_ARITY {
            return None;
        }
        let mut types = Vec::new();
        types.try_reserve_exact(elements.len()).ok()?;
        for element in &elements {
            types.push(element.kind());
        }
        let kind = SourceType::tuple(types)?;
        Some(Self::from_validated_parts(kind, elements))
    }

    fn from_validated_parts(kind: SourceType, elements: Vec<Value>) -> Self {
        // A mixed tuple also traverses array type metadata during equality.
        let metadata_work = if kind.contains_array() {
            2 * kind.node_count() as u64
        } else {
            0
        };
        let mut work = 1 + metadata_work;
        let mut capture = 16usize;
        let mut utf8_bytes = 0usize;
        for value in &elements {
            work = work.saturating_add(value_work(value));
            capture = capture
                .saturating_add(value_capture(value))
                .saturating_add(std::mem::size_of::<Value>());
            utf8_bytes = utf8_bytes.saturating_add(value.host_utf8_bytes());
        }
        Self(Arc::new(TupleStorage {
            elements: elements.into_boxed_slice(),
            kind,
            work,
            capture,
            utf8_bytes,
        }))
    }

    /// The caller checked the index and charged and reserved a fresh outer
    /// snapshot. Reuse the immutable type only if the runtime member type
    /// agrees; a value with a refined shape still uses full validation.
    pub(crate) fn replace_checked(
        &self,
        index: usize,
        replacement: Value,
        mut elements: Vec<Value>,
    ) -> Option<Self> {
        let matches_type = self.kind().tuple_elements()?[index] == replacement.kind();
        let (before, rest) = self.elements().split_at(index);
        let after = &rest[1..];
        debug_assert!(elements.is_empty() && elements.capacity() >= self.len());
        elements.extend_from_slice(before);
        elements.push(replacement);
        elements.extend_from_slice(after);
        if matches_type {
            Some(Self::from_validated_parts(self.kind().clone(), elements))
        } else {
            Self::new(elements)
        }
    }

    pub fn elements(&self) -> &[Value] {
        &self.0.elements
    }
    pub fn kind(&self) -> &SourceType {
        &self.0.kind
    }
    pub fn len(&self) -> usize {
        self.elements().len()
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub(crate) fn work(&self) -> u64 {
        self.0.work
    }
    pub(super) fn host_utf8_bytes(&self) -> usize {
        self.0.utf8_bytes
    }

    pub(crate) fn capture_bytes(&self) -> usize {
        self.0.capture
    }
    pub(crate) fn allocation_bytes(elements: &[Value]) -> Option<usize> {
        Self::allocation_bytes_for_nodes(elements.iter().map(|element| element.kind().node_count()))
    }

    pub(crate) fn allocation_bytes_for_nodes(
        mut element_type_nodes: impl ExactSizeIterator<Item = usize>,
    ) -> Option<usize> {
        let count = element_type_nodes.len();
        let nodes = element_type_nodes.try_fold(1usize, usize::checked_add)?;
        nodes
            .checked_mul(std::mem::size_of::<SourceType>())?
            .checked_add(count.checked_mul(std::mem::size_of::<Value>())?)?
            .checked_add(std::mem::size_of::<TupleStorage>())
    }
}
pub(super) fn value_work(value: &Value) -> u64 {
    match value {
        Value::Tuple(t) => t.work(),
        Value::Array(a) => a.work(),
        Value::List(l) => l.work(),
        Value::Map(m) => m.work(),
        Value::Record(r) => r.work(),
        Value::Variant(v) => v.work(),
        Value::String(s) => (s.len() as u64).saturating_mul(6).saturating_add(2),
        Value::Vector(v) => (v.len() as u64).saturating_mul(32).saturating_add(2),
        Value::Integers(v) => (v.len() as u64).saturating_mul(24).saturating_add(12),
        Value::Tensor(t) => t.work(),
        Value::Tile(t) => (t.len() as u64)
            .saturating_mul(32)
            .saturating_add(t.height() as u64)
            .saturating_add(16),
        Value::BigInt(n) => u64::try_from(n.decimal_digits())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::from(n.is_negative())),
        _ => 32,
    }
}
pub(super) fn value_capture(value: &Value) -> usize {
    match value {
        Value::Tuple(t) => t.capture_bytes(),
        Value::Array(a) => a.capture_bytes(),
        Value::List(l) => l.capture_bytes(),
        Value::Map(m) => m.capture_bytes(),
        Value::Record(r) => r.capture_bytes(),
        Value::Variant(v) => v.capture_bytes(),
        Value::String(s) => s.len().saturating_mul(6).saturating_add(2),
        Value::Vector(v) => v.len().saturating_mul(8),
        Value::Integers(v) => v.len().saturating_mul(8),
        Value::Tile(t) => t.len().saturating_mul(8).saturating_add(16),
        Value::Tensor(t) => t.capture_bytes(),
        Value::BigInt(n) => n.payload_bytes().max(
            n.decimal_digits()
                .saturating_add(usize::from(n.is_negative())),
        ),
        _ => 8,
    }
}
pub(super) fn display_nested(value: &Value, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    if let Value::String(text) = value {
        quoted(text, f)
    } else {
        fmt::Display::fmt(value, f)
    }
}

fn quoted(text: &str, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_char('"')?;
    for ch in text.chars() {
        match ch {
            '"' => f.write_str("\\\"")?,
            '\\' => f.write_str("\\\\")?,
            '\n' => f.write_str("\\n")?,
            '\r' => f.write_str("\\r")?,
            '\t' => f.write_str("\\t")?,
            '\0' => f.write_str("\\0")?,
            c if c.is_control() => write!(f, "\\u{{{:x}}}", c as u32)?,
            c => f.write_char(c)?,
        }
    }
    f.write_char('"')
}
impl fmt::Display for TupleValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_char('(')?;
        for (index, value) in self.elements().iter().enumerate() {
            if index > 0 {
                f.write_str(", ")?;
            }
            display_nested(value, f)?;
        }
        if self.len() == 1 {
            f.write_char(',')?;
        }
        f.write_char(')')
    }
}

#[cfg(test)]
mod bigint_tuple_budgets {
    use super::{TupleValue, Value};
    use crate::numeric::{self, Builtin};

    #[test]
    fn replacement_reuses_type_and_recomputes_payload_accounting() {
        let old_nested = TupleValue::new(vec![Value::from("café"), Value::Integer(1)]).unwrap();
        let new_nested =
            TupleValue::new(vec![Value::from("much longer हिन्दी"), Value::Integer(2)]).unwrap();
        let original = TupleValue::new(vec![Value::Tuple(old_nested), Value::Integer(7)]).unwrap();
        let aliases = original.clone();
        let replacement = Value::Tuple(new_nested);
        let updated = original
            .replace_checked(0, replacement.clone(), Vec::with_capacity(2))
            .unwrap();
        let rebuilt = TupleValue::new(vec![replacement, Value::Integer(7)]).unwrap();
        assert_eq!(updated, rebuilt);
        assert_eq!(updated.work(), rebuilt.work());
        assert_eq!(updated.capture_bytes(), rebuilt.capture_bytes());
        assert_eq!(updated.host_utf8_bytes(), rebuilt.host_utf8_bytes());
        assert_ne!(original.work(), updated.work());
        assert_ne!(original.capture_bytes(), updated.capture_bytes());
        assert_ne!(original.host_utf8_bytes(), updated.host_utf8_bytes());
        assert_eq!(original, aliases);
        assert_ne!(original, updated);
        assert_eq!(
            original.kind().tuple_elements().unwrap().as_ptr(),
            updated.kind().tuple_elements().unwrap().as_ptr()
        );
        assert_ne!(original.elements().as_ptr(), updated.elements().as_ptr());
    }

    #[test]
    fn replacement_with_different_runtime_shape_rechecks_type() {
        let original = TupleValue::new(vec![Value::Integer(1)]).unwrap();
        let rebuilt = original
            .replace_checked(0, Value::from("different"), Vec::with_capacity(1))
            .unwrap();
        assert_ne!(original.kind(), rebuilt.kind());
        assert_eq!(
            rebuilt.kind(),
            TupleValue::new(vec![Value::from("different")])
                .unwrap()
                .kind()
        );
        assert!(original
            .replace_checked(0, Value::Unit, Vec::with_capacity(1))
            .is_none());
    }

    #[test]
    fn nested_bigint_is_charged_by_magnitude_not_scalar_placeholder() {
        let text = "9".repeat(500);
        let number = numeric::evaluate(Builtin::BigInt, &[Value::from(text.as_str())], 1000)
            .expect("bounded exact input");
        let inner = TupleValue::new(vec![number]).expect("tuple of bigint");
        assert!(
            inner.work() >= 500,
            "inner work covers BigInt decimal formatting"
        );
        assert!(
            inner.capture_bytes() >= 500,
            "inner capture covers decimal magnitude"
        );
        let outer = TupleValue::new(vec![Value::Tuple(inner)]).expect("nested tuple");
        assert!(
            outer.work() >= 500,
            "nested work cannot bypass BigInt charge"
        );
        assert!(
            outer.capture_bytes() >= 500,
            "nested capture cannot bypass BigInt charge"
        );
    }
}
