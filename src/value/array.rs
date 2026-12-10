//! Shared, immutable fixed-array values.

use super::{
    tuple::{display_nested, replacement_metrics, value_capture, value_work},
    SequencePermutation, Value,
};
use crate::types::SourceType;
use std::{fmt, mem::size_of, sync::Arc};

#[derive(Debug, Clone)]
pub struct ArrayValue(Arc<ArrayStorage>);

#[derive(Debug)]
struct ArrayStorage {
    // Keep the fallibly reserved buffer without shrinking or copying it.
    elements: Vec<Value>,
    kind: SourceType,
    work: u64,
    capture: usize,
    utf8_bytes: usize,
}

impl ArrayValue {
    /// Build a homogeneous, immutable array with the supplied element type.
    /// Empty arrays retain that type. Invalid types or lengths return `None`.
    pub fn new(element_type: impl Into<SourceType>, elements: Vec<Value>) -> Option<Self> {
        let element_type = element_type.into();
        if element_type.has_nominal_ref() {
            return None;
        }
        let kind = SourceType::array(&element_type, elements.len())?;
        if elements.iter().any(|value| value.kind() != element_type) {
            return None;
        }
        Some(Self::from_checked(kind, elements))
    }

    pub fn elements(&self) -> &[Value] {
        &self.0.elements
    }

    pub fn element_type(&self) -> &SourceType {
        self.kind().as_array().expect("array type").element()
    }

    pub fn kind(&self) -> &SourceType {
        &self.0.kind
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

    pub(crate) fn from_checked(kind: SourceType, elements: Vec<Value>) -> Self {
        let array = kind.as_array().expect("array type");
        debug_assert_eq!(array.len(), elements.len());
        let display_bytes = if elements.is_empty() {
            "[array: <>]".len() + array.element().display_bytes()
        } else {
            "[array: ]".len() + 2 * (elements.len() - 1)
        };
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
        Self(Arc::new(ArrayStorage {
            elements,
            kind,
            work,
            capture,
            utf8_bytes,
        }))
    }

    pub(crate) fn allocation_bytes(element: &SourceType, length: usize) -> Option<usize> {
        element
            .node_count()
            .checked_add(1)?
            .checked_mul(size_of::<SourceType>())?
            .checked_add(length.checked_mul(size_of::<Value>())?)?
            .checked_add(size_of::<ArrayStorage>())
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

impl PartialEq for ArrayValue {
    fn eq(&self, other: &Self) -> bool {
        self.kind() == other.kind() && self.elements() == other.elements()
    }
}
impl Eq for ArrayValue {}

impl fmt::Display for ArrayValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[array: ")?;
        if self.is_empty() {
            write!(f, "<{}>", self.element_type())?;
        } else {
            for (index, value) in self.elements().iter().enumerate() {
                if index != 0 {
                    f.write_str(", ")?;
                }
                display_nested(value, f)?;
            }
        }
        f.write_str("]")
    }
}
