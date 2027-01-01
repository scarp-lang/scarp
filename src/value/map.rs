//! Ordered immutable typed source maps. Keys are integer, bigint, boolean or string.
//! Ordering is canonical by key value, independent of insertion order.
use super::{
    tuple::{display_nested, value_capture, value_work},
    Value,
};
use crate::types::{SourceType, MAX_MAP_ENTRIES};
use std::{cmp::Ordering, fmt, mem::size_of, sync::Arc};

#[derive(Debug, Clone)]
pub struct MapValue(Arc<MapStorage>);

#[derive(Debug)]
struct MapStorage {
    kind: SourceType,
    entries: Vec<(Value, Value)>,
    work: u64,
    capture: usize,
    utf8_bytes: usize,
}

/// Only call after the resolver has validated that both operands share one of
/// the supported scalar key types. String ordering is UTF-8 lexical.
pub(crate) fn key_compare(left: &Value, right: &Value) -> Ordering {
    match (left, right) {
        (Value::Integer(a), Value::Integer(b)) => a.cmp(b),
        (Value::BigInt(a), Value::BigInt(b)) => a.cmp(b),
        (Value::Boolean(a), Value::Boolean(b)) => a.cmp(b),
        (Value::String(a), Value::String(b)) => a.cmp(b),
        _ => unreachable!("map key type checked by resolver"),
    }
}

/// Charge string comparisons per 64 UTF-8 bytes and BigInt comparisons
/// per magnitude limb. This conservative bound includes equal-length keys.
pub(crate) fn key_work(left: &Value, right: &Value) -> u64 {
    if let (Value::BigInt(a), Value::BigInt(b)) = (left, right) {
        let limbs = a.payload_bytes().max(b.payload_bytes()) / size_of::<u32>();
        return 1u64.saturating_add(limbs as u64);
    }
    let bytes = match (left, right) {
        (Value::String(a), Value::String(b)) => a.len().saturating_add(b.len()),
        _ => 0,
    };
    1u64.saturating_add((bytes as u64).saturating_add(63) / 64)
}

impl MapValue {
    pub fn kind(&self) -> &SourceType {
        &self.0.kind
    }

    pub fn entries(&self) -> &[(Value, Value)] {
        &self.0.entries
    }

    pub fn len(&self) -> usize {
        self.0.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.entries.is_empty()
    }

    pub fn key_type(&self) -> &SourceType {
        self.kind().as_map().expect("typed map").key()
    }

    pub fn value_type(&self) -> &SourceType {
        self.kind().as_map().expect("typed map").value()
    }

    pub(crate) fn from_checked(kind: SourceType, entries: Vec<(Value, Value)>) -> Self {
        debug_assert!(kind.as_map().is_some());
        debug_assert!(entries.len() <= MAX_MAP_ENTRIES);
        debug_assert!(entries
            .windows(2)
            .all(|w| key_compare(&w[0].0, &w[1].0).is_lt()));
        let mut work = kind.node_count() as u64 + 8;
        let mut capture = kind.display_bytes() + 8;
        let mut utf8_bytes = 0usize;
        for (key, value) in &entries {
            work = work
                .saturating_add(value_work(key))
                .saturating_add(value_work(value));
            capture = capture
                .saturating_add(value_capture(key))
                .saturating_add(value_capture(value))
                .saturating_add(size_of::<(Value, Value)>());
            utf8_bytes = utf8_bytes
                .saturating_add(key.host_utf8_bytes())
                .saturating_add(value.host_utf8_bytes());
        }
        Self(Arc::new(MapStorage {
            kind,
            entries,
            work,
            capture,
            utf8_bytes,
        }))
    }

    /// Transfer an unaliased buffer to the evaluator. On failure return the
    /// original snapshot intact, including all cached accounting metadata.
    pub(crate) fn into_buffer(self) -> Result<Vec<(Value, Value)>, Self> {
        Arc::try_unwrap(self.0)
            .map(|storage| storage.entries)
            .map_err(Self)
    }

    pub(crate) fn allocation_bytes(
        key: &SourceType,
        value: &SourceType,
        length: usize,
    ) -> Option<usize> {
        if length > MAX_MAP_ENTRIES {
            return None;
        }
        key.node_count()
            .checked_add(value.node_count())?
            .checked_add(1)?
            .checked_mul(size_of::<SourceType>())?
            .checked_add(length.checked_mul(size_of::<(Value, Value)>())?)?
            .checked_add(size_of::<MapStorage>())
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
}

impl PartialEq for MapValue {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.kind() == other.kind() && self.entries() == other.entries())
    }
}
impl Eq for MapValue {}

impl fmt::Display for MapValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[map: ")?;
        if self.is_empty() {
            write!(f, "<{}, {}>", self.key_type(), self.value_type())?;
        } else {
            for (index, (key, value)) in self.entries().iter().enumerate() {
                if index > 0 {
                    f.write_str(", ")?;
                }
                display_nested(key, f)?;
                f.write_str(": ")?;
                display_nested(value, f)?;
            }
        }
        f.write_str("]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bigint::BigInt, diagnostics::Span, limits::Budget};

    #[test]
    fn exact_keys_charge_limbs_even_for_a_long_shared_prefix() {
        let mut budget = Budget::new(10_000);
        let key = |text: &str, budget: &mut Budget| {
            Value::BigInt(BigInt::parse_decimal(text, budget, Span::default()).unwrap())
        };
        let a = key(&format!("{}1", "9".repeat(899)), &mut budget);
        let b = key(&format!("{}2", "9".repeat(899)), &mut budget);
        let zero = key("0", &mut budget);
        assert_eq!(key_work(&a, &b), 101);
        assert_eq!(key_work(&a, &zero), 101);
        assert_eq!(key_work(&zero, &zero), 1);
        assert!(key_compare(&a, &b).is_lt());
        assert!(key_compare(&a, &a).is_eq());
    }
}
