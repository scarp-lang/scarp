//! Immutable, homogeneously typed source-level dynamic lists.
//!
//! Cloning a ListValue shares the entire immutable snapshot. Functional
//! update operations produce separate logical snapshots, never alias mutations.
use super::{
    tuple::{display_nested, replacement_metrics, value_capture, value_work},
    SequencePermutation, Value,
};
use crate::types::{SourceType, MAX_LIST_LENGTH};
use std::{fmt, mem::size_of, sync::Arc};

#[derive(Debug, Clone)]
pub struct ListValue(Arc<ListStorage>);

#[derive(Debug)]
struct ListStorage {
    elements: Vec<Value>,
    kind: SourceType,
    work: u64,
    capture: usize,
    utf8_bytes: usize,
}

impl ListValue {
    pub fn new(element_type: impl Into<SourceType>, elements: Vec<Value>) -> Option<Self> {
        let element_type = element_type.into();
        if element_type.has_nominal_ref() || elements.len() > MAX_LIST_LENGTH {
            return None;
        }
        let kind = SourceType::list(&element_type)?;
        if elements.iter().any(|value| value.kind() != element_type) {
            return None;
        }
        Some(Self::from_checked(kind, elements))
    }

    pub fn kind(&self) -> &SourceType {
        &self.0.kind
    }

    pub fn element_type(&self) -> &SourceType {
        self.kind().as_list().expect("list type").element()
    }

    pub fn elements(&self) -> &[Value] {
        &self.0.elements
    }

    pub fn len(&self) -> usize {
        self.0.elements.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.elements.is_empty()
    }

    // Only owned evaluator temporaries may be reused. The permutation keeps
    // the collection type, length and every cached aggregate unchanged.
    pub(crate) fn try_permute(&mut self, permutation: SequencePermutation) -> bool {
        let Some(storage) = Arc::get_mut(&mut self.0) else {
            return false;
        };
        permutation.apply(&mut storage.elements);
        true
    }

    /// Replace one item when the evaluator owns the only snapshot and its
    /// aggregate metadata can be updated without scanning the other items.
    pub(crate) fn try_replace(&mut self, index: usize, replacement: Value) -> Result<(), Value> {
        let Some(storage) = Arc::get_mut(&mut self.0) else {
            return Err(replacement);
        };
        let Some((work, capture, utf8)) = replacement_metrics(
            (storage.work, storage.capture, storage.utf8_bytes),
            &storage.elements[index],
            &replacement,
        ) else {
            return Err(replacement);
        };
        storage.elements[index] = replacement;
        (storage.work, storage.capture, storage.utf8_bytes) = (work, capture, utf8);
        Ok(())
    }

    /// Remove an item from an exclusive snapshot without retaining a vastly
    /// oversized buffer. The caller has already charged the logical result.
    pub(crate) fn try_remove(&mut self, index: usize) -> bool {
        let Some(storage) = Arc::get_mut(&mut self.0) else {
            return false;
        };
        let len = storage.elements.len();
        if index >= len || storage.elements.capacity() > (len - 1).saturating_mul(2) {
            return false;
        }
        let item = &storage.elements[index];
        let Some((work, capture, utf8)) =
            resizing_metrics(storage, len - 1, element_metrics(item), (0, 0, 0))
        else {
            return false;
        };
        storage.elements.remove(index);
        (storage.work, storage.capture, storage.utf8_bytes) = (work, capture, utf8);
        true
    }

    /// Fill spare capacity left by an earlier edit without allocating or
    /// changing the physical capacity of the snapshot.
    pub(crate) fn try_push(&mut self, value: Value) -> Result<(), Value> {
        let Some(storage) = Arc::get_mut(&mut self.0) else {
            return Err(value);
        };
        let len = storage.elements.len();
        if len >= MAX_LIST_LENGTH || len == storage.elements.capacity() {
            return Err(value);
        }
        let Some((work, capture, utf8)) =
            resizing_metrics(storage, len + 1, (0, 0, 0), element_metrics(&value))
        else {
            return Err(value);
        };
        storage.elements.push(value);
        (storage.work, storage.capture, storage.utf8_bytes) = (work, capture, utf8);
        Ok(())
    }

    pub(crate) fn from_checked(kind: SourceType, elements: Vec<Value>) -> Self {
        debug_assert!(kind.as_list().is_some());
        debug_assert!(elements.len() <= MAX_LIST_LENGTH);
        let display_bytes = display_overhead(&kind, elements.len());
        let mut work = display_bytes as u64 + 2 * kind.node_count() as u64;
        let mut capture = display_bytes;
        let mut utf8_bytes = 0usize;
        for value in &elements {
            work = work.saturating_add(value_work(value));
            capture = capture
                .saturating_add(value_capture(value))
                .saturating_add(size_of::<Value>());
            utf8_bytes = utf8_bytes.saturating_add(value.host_utf8_bytes());
        }
        Self(Arc::new(ListStorage {
            elements,
            kind,
            work,
            capture,
            utf8_bytes,
        }))
    }

    pub(crate) fn allocation_bytes(element: &SourceType, length: usize) -> Option<usize> {
        if length > MAX_LIST_LENGTH {
            return None;
        }
        element
            .node_count()
            .checked_add(1)?
            .checked_mul(size_of::<SourceType>())?
            .checked_add(length.checked_mul(size_of::<Value>())?)?
            .checked_add(size_of::<ListStorage>())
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

fn display_overhead(kind: &SourceType, len: usize) -> usize {
    if len == 0 {
        "[list: <>]".len() + kind.as_list().expect("list type").element().display_bytes()
    } else {
        "[list: ]".len() + 2 * (len - 1)
    }
}

fn element_metrics(value: &Value) -> (u64, usize, usize) {
    (
        value_work(value),
        value_capture(value).saturating_add(size_of::<Value>()),
        value.host_utf8_bytes(),
    )
}

fn resizing_metrics(
    storage: &ListStorage,
    next_len: usize,
    removed: (u64, usize, usize),
    added: (u64, usize, usize),
) -> Option<(u64, usize, usize)> {
    let old_overhead = display_overhead(&storage.kind, storage.elements.len());
    let new_overhead = display_overhead(&storage.kind, next_len);
    // Saturated tallies are not reversible. Rebuild using the original
    // accounting path in that case instead of guessing the missing excess.
    if storage.work == u64::MAX || storage.capture == usize::MAX || storage.utf8_bytes == usize::MAX
    {
        return None;
    }
    Some((
        storage
            .work
            .checked_sub(old_overhead as u64)?
            .checked_sub(removed.0)?
            .checked_add(new_overhead as u64)?
            .checked_add(added.0)?,
        storage
            .capture
            .checked_sub(old_overhead)?
            .checked_sub(removed.1)?
            .checked_add(new_overhead)?
            .checked_add(added.1)?,
        storage
            .utf8_bytes
            .checked_sub(removed.2)?
            .checked_add(added.2)?,
    ))
}

impl PartialEq for ListValue {
    fn eq(&self, other: &Self) -> bool {
        self.kind() == other.kind() && self.elements() == other.elements()
    }
}
impl Eq for ListValue {}

impl fmt::Display for ListValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[list: ")?;
        if self.is_empty() {
            write!(f, "<{}>", self.element_type())?;
        } else {
            for (index, value) in self.elements().iter().enumerate() {
                if index > 0 {
                    f.write_str(", ")?;
                }
                display_nested(value, f)?;
            }
        }
        f.write_str("]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nested(s: &str) -> Value {
        Value::List(
            ListValue::new(
                SourceType::from(crate::value::ValueType::String),
                vec![Value::from(s)],
            )
            .unwrap(),
        )
    }

    fn assert_metrics(actual: &ListValue, expected: &ListValue) {
        assert_eq!(actual, expected);
        assert_eq!(actual.work(), expected.work());
        assert_eq!(actual.capture_bytes(), expected.capture_bytes());
        assert_eq!(actual.host_utf8_bytes(), expected.host_utf8_bytes());
        assert_eq!(actual.to_string(), expected.to_string());
    }

    #[test]
    fn exclusive_length_edits_reuse_storage_and_match_snapshot_totals() {
        let input = [
            nested("水"),
            nested(""),
            nested("x🌙\n"),
            nested("quote \""),
        ];
        for index in 0..input.len() {
            let mut list = ListValue::new(input[0].kind(), input.to_vec()).unwrap();
            let inner = Arc::as_ptr(&list.0);
            let backing = list.elements().as_ptr();
            let mut expected = input.to_vec();
            expected.remove(index);
            assert!(list.try_remove(index));
            assert_metrics(
                &list,
                &ListValue::new(input[0].kind(), expected.clone()).unwrap(),
            );
            let item = nested("added 日本語");
            expected.push(item.clone());
            assert_eq!(list.try_push(item), Ok(()));
            assert_metrics(&list, &ListValue::new(input[0].kind(), expected).unwrap());
            assert_eq!(Arc::as_ptr(&list.0), inner);
            assert_eq!(list.elements().as_ptr(), backing);
        }
    }

    #[test]
    fn empty_sparse_shared_and_saturated_snapshots_decline_reuse() {
        let item = nested("text");
        let kind = item.kind();
        let mut list = ListValue::new(kind.clone(), vec![item.clone()]).unwrap();
        assert!(!list.try_remove(0));
        assert_eq!(list.try_push(item.clone()), Err(item.clone()));
        let mut many = Vec::with_capacity(8);
        many.extend((0..5).map(|_| item.clone()));
        let mut list = ListValue::new(kind, many).unwrap();
        let alias = list.clone();
        assert!(!list.try_remove(0));
        assert_eq!(list.try_push(item.clone()), Err(item.clone()));
        assert_eq!(list, alias);
        drop(alias);
        assert!(!list.try_remove(5));
        assert!(list.try_remove(2));
        assert_eq!(list.len(), 4);
        assert!(!list.try_remove(1), "compact fallback below half capacity");
        Arc::get_mut(&mut list.0).unwrap().work = u64::MAX;
        assert_eq!(list.try_push(item.clone()), Err(item));
        assert_eq!(list.len(), 4);
    }
}
