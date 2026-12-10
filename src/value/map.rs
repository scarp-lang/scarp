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

    /// Only evaluator temporaries can own this storage outright. A shared
    /// map still takes the immutable snapshot path. The selected position
    /// was found by canonical key comparison before this method is called.
    pub(crate) fn try_edit_existing(
        &mut self,
        index: usize,
        replacement: Option<(&Value, &Value)>,
    ) -> bool {
        let Some(storage) = Arc::get_mut(&mut self.0) else {
            return false;
        };
        // Do not let a chain of removals keep a large buffer alive for a
        // tiny result. The ordinary snapshot path compacts it.
        if replacement.is_none() && storage.entries.capacity() > 2 * (storage.entries.len() - 1) {
            return false;
        }
        let old = &storage.entries[index];
        let next_metrics = subtract_metrics(
            (storage.work, storage.capture, storage.utf8_bytes),
            entry_metrics(&old.0, &old.1),
        );
        let next_metrics = if let Some((key, value)) = replacement {
            debug_assert!(key_compare(&old.0, key).is_eq());
            storage.entries[index] = (key.clone(), value.clone());
            next_metrics.map(|next| add_metrics(next, entry_metrics(key, value)))
        } else {
            storage.entries.remove(index);
            next_metrics
        };
        // Saturated old tallies cannot be subtracted safely. Only that
        // (or a checked underflow) needs the original full reconstruction.
        (storage.work, storage.capture, storage.utf8_bytes) =
            next_metrics.unwrap_or_else(|| map_metrics(&storage.kind, &storage.entries));
        true
    }

    /// Insert at the already located canonical position when an exclusive
    /// snapshot has spare space. The caller supplies the existing logical
    /// suffix-shift charge, which must succeed before storage changes.
    pub(crate) fn try_insert<E>(
        &mut self,
        index: usize,
        key: &Value,
        value: &Value,
        charge_shift: impl FnOnce(usize) -> Result<(), E>,
    ) -> Result<bool, E> {
        let Some(storage) = Arc::get_mut(&mut self.0) else {
            return Ok(false);
        };
        let len = storage.entries.len();
        if len >= MAX_MAP_ENTRIES || len == storage.entries.capacity() || index > len {
            return Ok(false);
        }
        debug_assert!(index == 0 || key_compare(&storage.entries[index - 1].0, key).is_lt());
        debug_assert!(index == len || key_compare(key, &storage.entries[index].0).is_lt());
        charge_shift(len - index)?;
        storage.entries.insert(index, (key.clone(), value.clone()));
        // Map overhead is independent of entry count, and insertion
        // preserves the saturation rule of whole-map reconstruction.
        (storage.work, storage.capture, storage.utf8_bytes) = add_metrics(
            (storage.work, storage.capture, storage.utf8_bytes),
            entry_metrics(key, value),
        );
        Ok(true)
    }

    pub(crate) fn from_checked(kind: SourceType, entries: Vec<(Value, Value)>) -> Self {
        debug_assert!(kind.as_map().is_some());
        debug_assert!(entries.len() <= MAX_MAP_ENTRIES);
        debug_assert!(entries
            .windows(2)
            .all(|w| key_compare(&w[0].0, &w[1].0).is_lt()));
        let (work, capture, utf8_bytes) = map_metrics(&kind, &entries);
        Self(Arc::new(MapStorage {
            kind,
            entries,
            work,
            capture,
            utf8_bytes,
        }))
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

type MapMetrics = (u64, usize, usize);

fn entry_metrics(key: &Value, value: &Value) -> MapMetrics {
    (
        value_work(key).saturating_add(value_work(value)),
        value_capture(key)
            .saturating_add(value_capture(value))
            .saturating_add(size_of::<(Value, Value)>()),
        key.host_utf8_bytes()
            .saturating_add(value.host_utf8_bytes()),
    )
}

fn add_metrics(left: MapMetrics, right: MapMetrics) -> MapMetrics {
    (
        left.0.saturating_add(right.0),
        left.1.saturating_add(right.1),
        left.2.saturating_add(right.2),
    )
}

fn subtract_metrics(total: MapMetrics, part: MapMetrics) -> Option<MapMetrics> {
    if total.0 == u64::MAX || total.1 == usize::MAX || total.2 == usize::MAX {
        return None;
    }
    Some((
        total.0.checked_sub(part.0)?,
        total.1.checked_sub(part.1)?,
        total.2.checked_sub(part.2)?,
    ))
}

fn map_metrics(kind: &SourceType, entries: &[(Value, Value)]) -> MapMetrics {
    entries.iter().fold(
        (kind.node_count() as u64 + 8, kind.display_bytes() + 8, 0),
        |metrics, (key, value)| add_metrics(metrics, entry_metrics(key, value)),
    )
}

impl PartialEq for MapValue {
    fn eq(&self, other: &Self) -> bool {
        self.kind() == other.kind() && self.entries() == other.entries()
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

    fn nested_text(text: &str) -> Value {
        Value::List(
            super::super::ListValue::new(
                crate::types::PrimitiveType::String,
                vec![Value::from(text)],
            )
            .unwrap(),
        )
    }

    #[test]
    fn unique_existing_edits_reuse_backing_and_recompute_all_metrics() {
        let initial = vec![
            (Value::from("a"), nested_text("first")),
            (
                Value::from("long key"),
                nested_text("λ𝄞".repeat(30).as_str()),
            ),
            (Value::from("z"), nested_text("last")),
        ];
        let kind = SourceType::map(
            crate::types::PrimitiveType::String,
            nested_text("shape").kind(),
        )
        .unwrap();
        let mut map = MapValue::from_checked(kind.clone(), initial.clone());
        let original_data = map.entries().as_ptr();
        let shared = map.clone();
        assert!(!map.try_edit_existing(1, None));
        assert_eq!(shared.entries(), initial);
        drop(shared);

        let replacement = (Value::from("long key"), nested_text("short"));
        assert!(map.try_edit_existing(1, Some((&replacement.0, &replacement.1))));
        let mut expected = initial;
        expected[1] = replacement;
        let assert_same_metrics = |map: &MapValue, expected: Vec<(Value, Value)>| {
            let fresh = MapValue::from_checked(kind.clone(), expected);
            assert_eq!(map.entries().as_ptr(), original_data);
            assert_eq!(map, &fresh);
            assert_eq!(map.to_string(), fresh.to_string());
            assert_eq!(map.capture_bytes(), fresh.capture_bytes());
            assert_eq!(map.work(), fresh.work());
            assert_eq!(map.host_utf8_bytes(), fresh.host_utf8_bytes());
        };
        assert_same_metrics(&map, expected.clone());
        assert!(map.try_edit_existing(0, None));
        expected.remove(0);
        assert_same_metrics(&map, expected.clone());

        // The next result would retain three cells for one entry, so the
        // evaluator must compact it instead. No contents were modified.
        assert!(!map.try_edit_existing(0, None));
        assert_same_metrics(&map, expected);
    }

    #[test]
    fn unique_insertion_is_sorted_metered_and_never_grows_the_buffer() {
        let kind = SourceType::map(
            crate::types::PrimitiveType::String,
            nested_text("shape").kind(),
        )
        .unwrap();
        let original = vec![
            (Value::from("a"), nested_text("水")),
            (Value::from("b"), nested_text("middle")),
            (Value::from("z"), nested_text("끝")),
        ];
        for (index, key) in [(0, ""), (1, "c"), (2, "λ")] {
            let key = Value::from(key);
            let value = nested_text("added 🚪");
            let mut map = MapValue::from_checked(kind.clone(), original.clone());
            let backing = map.entries().as_ptr();
            assert_eq!(
                map.try_insert(index, &key, &value, |_| panic!("full")),
                Ok::<_, ()>(false)
            );
            assert!(map.try_edit_existing(1, None));
            let alias = map.clone();
            assert_eq!(
                map.try_insert(index, &key, &value, |_| panic!("shared")),
                Ok::<_, ()>(false)
            );
            drop(alias);
            assert_eq!(
                map.try_insert(index, &key, &value, |suffix| {
                    assert_eq!(suffix, 2 - index);
                    Err("budget")
                }),
                Err("budget"),
            );
            assert_eq!(map.len(), 2);
            assert_eq!(map.entries().as_ptr(), backing);
            assert_eq!(
                map.try_insert(index, &key, &value, |suffix| {
                    assert_eq!(suffix, 2 - index);
                    Ok::<_, ()>(())
                }),
                Ok(true)
            );
            assert_eq!(map.entries().as_ptr(), backing);
            let mut expected = original.clone();
            expected.remove(1);
            expected.insert(index, (key, value));
            let fresh = MapValue::from_checked(kind.clone(), expected);
            assert_eq!(map, fresh);
            assert_eq!(map.to_string(), fresh.to_string());
            assert_eq!(map.work(), fresh.work());
            assert_eq!(map.capture_bytes(), fresh.capture_bytes());
            assert_eq!(map.host_utf8_bytes(), fresh.host_utf8_bytes());
        }
    }

    #[test]
    fn existing_edit_uses_exact_tallies_or_reconstructs_after_saturation() {
        let kind = SourceType::map(
            crate::types::PrimitiveType::String,
            nested_text("shape").kind(),
        )
        .unwrap();
        let initial = vec![
            (Value::from("a"), nested_text("short")),
            (Value::from("b"), nested_text("🎼".repeat(50).as_str())),
            (Value::from("c"), nested_text("世界")),
            (Value::from("d"), nested_text("")),
        ];
        // Check the exact subtraction path and each independent saturation
        // flag. In all modes the result is the same as whole reconstruction.
        for mode in 0..4 {
            for index in 0..initial.len() {
                for replacement in [None, Some(nested_text("replacementé"))] {
                    let mut map = MapValue::from_checked(kind.clone(), initial.clone());
                    let backing = map.entries().as_ptr();
                    let storage = Arc::get_mut(&mut map.0).unwrap();
                    match mode {
                        1 => storage.work = u64::MAX,
                        2 => storage.capture = usize::MAX,
                        3 => storage.utf8_bytes = usize::MAX,
                        _ => {}
                    }
                    assert!(map.try_edit_existing(
                        index,
                        replacement.as_ref().map(|value| (&initial[index].0, value))
                    ));
                    let mut expected = initial.clone();
                    if let Some(replacement) = replacement {
                        expected[index].1 = replacement;
                    } else {
                        expected.remove(index);
                    }
                    assert_eq!(map.entries(), expected);
                    assert_eq!(map.entries().as_ptr(), backing);
                    assert_eq!(
                        (map.work(), map.capture_bytes(), map.host_utf8_bytes()),
                        map_metrics(&kind, &expected),
                    );
                }
            }
        }
    }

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
