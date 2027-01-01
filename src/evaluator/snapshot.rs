//! Materialize checked functional collection edits. Budgeting and type checks
//! belong to the evaluator: these helpers may only change physical storage.
//! No strong-count tests: the ownership decision is made by Arc::try_unwrap.

use std::collections::TryReserveError;

pub(super) enum Edit<T> {
    Replace(usize, T),
    Insert(usize, T),
    Remove(usize),
    Reverse,
    Swap(usize, usize),
}

impl<T: Clone> Edit<T> {
    fn result_len(&self, len: usize) -> usize {
        match self {
            Self::Insert(_, _) => len + 1,
            Self::Remove(_) => len - 1,
            _ => len,
        }
    }

    /// The input snapshot is observable elsewhere. Clone only elements
    /// that survive the edit, directly into their final positions.
    pub(super) fn shared(self, source: &[T]) -> Result<Vec<T>, TryReserveError> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.result_len(source.len()))?;
        match self {
            Self::Replace(index, value) => {
                out.extend_from_slice(&source[..index]);
                out.push(value);
                out.extend_from_slice(&source[index + 1..]);
            }
            Self::Insert(index, value) => {
                out.extend_from_slice(&source[..index]);
                out.push(value);
                out.extend_from_slice(&source[index..]);
            }
            Self::Remove(index) => {
                out.extend_from_slice(&source[..index]);
                out.extend_from_slice(&source[index + 1..]);
            }
            Self::Reverse => out.extend(source.iter().rev().cloned()),
            Self::Swap(a, b) => {
                out.extend_from_slice(source);
                out.swap(a, b);
            }
        }
        Ok(out)
    }

    /// A uniquely owned temporary can donate its allocation. Compact
    /// geometrically on repeated removals rather than pinning a large
    /// allocation behind a tiny result. Reserve before moving any items.
    pub(super) fn owned(self, mut source: Vec<T>) -> Result<Vec<T>, TryReserveError> {
        let len = self.result_len(source.len());
        if len == 0 {
            return Ok(Vec::new());
        }
        if source.capacity() > len.saturating_mul(2) {
            let mut compact = Vec::new();
            compact.try_reserve_exact(source.len())?;
            compact.append(&mut source);
            source = compact;
        }
        match self {
            Self::Replace(index, value) => source[index] = value,
            Self::Insert(index, value) => {
                source.try_reserve_exact(1)?;
                source.insert(index, value);
            }
            Self::Remove(index) => {
                source.remove(index);
            }
            Self::Reverse => source.reverse(),
            Self::Swap(a, b) => source.swap(a, b),
        }
        Ok(source)
    }
}

// The storage type is private to each value module. A single generic
// dispatcher keeps the ownership policy identical for maps and sequences.
pub(super) fn apply<C, T: Clone>(
    input: C,
    unwrap: impl FnOnce(C) -> Result<Vec<T>, C>,
    borrow: impl FnOnce(&C) -> &[T],
    edit: Edit<T>,
) -> Result<Vec<T>, TryReserveError> {
    match unwrap(input) {
        Ok(buffer) => edit.owned(buffer),
        Err(shared) => edit.shared(borrow(&shared)),
    }
}

#[cfg(test)]
mod tests {
    use super::Edit;
    use std::rc::Rc;

    #[derive(Debug)]
    struct Probe {
        value: usize,
        copies: Rc<std::cell::Cell<usize>>,
    }
    impl Clone for Probe {
        fn clone(&self) -> Self {
            self.copies.set(self.copies.get() + 1);
            Self {
                value: self.value,
                copies: self.copies.clone(),
            }
        }
    }

    #[test]
    fn shared_edits_do_not_copy_discarded_elements() {
        let copies = Rc::new(std::cell::Cell::new(0));
        let item = |value| Probe {
            value,
            copies: copies.clone(),
        };
        let source: Vec<_> = (0..16).map(item).collect();
        for index in 0..source.len() {
            copies.set(0);
            let next = Edit::Replace(index, item(19)).shared(&source).unwrap();
            assert_eq!(copies.get(), 15);
            assert_eq!(next[index].value, 19);
            assert_eq!(source[index].value, index);
            copies.set(0);
            let removed = Edit::Remove(index).shared(&source).unwrap();
            assert_eq!(copies.get(), 15);
            assert!(removed.iter().all(|v| v.value != index));
        }
    }

    #[test]
    fn owned_edits_move_payloads_and_reuse_capacity() {
        let copies = Rc::new(std::cell::Cell::new(0));
        let item = |value| Probe {
            value,
            copies: copies.clone(),
        };
        let mut source = Vec::with_capacity(12);
        source.extend((0..10).map(item));
        let original = source.as_ptr();
        for edit in [
            Edit::Swap(0, 9),
            Edit::Reverse,
            Edit::Replace(8, item(45)),
            Edit::Insert(1, item(22)),
            Edit::Remove(3),
        ] {
            source = edit.owned(source).unwrap();
            assert_eq!(source.as_ptr(), original);
        }
        assert_eq!(copies.get(), 0);
        assert_eq!(source[1].value, 22);
        assert_eq!(source[8].value, 45);
    }

    #[test]
    fn repeated_removal_releases_excess_capacity() {
        let mut v = (0..1024).collect::<Vec<_>>();
        while !v.is_empty() {
            v = Edit::Remove(0).owned(v).unwrap();
            assert!(v.capacity() <= 2 * v.len());
        }
        assert_eq!(v.capacity(), 0);
    }

    #[test]
    fn every_small_edit_agrees_with_the_reference_snapshot() {
        for len in 0..=12 {
            let v = (0..len).collect::<Vec<_>>();
            let check = |op: fn(usize, usize) -> Edit<usize>, a, b, expected: Vec<usize>| {
                assert_eq!(op(a, b).shared(&v).unwrap(), expected);
                assert_eq!(op(a, b).owned(v.clone()).unwrap(), expected);
            };
            check(
                |_, _| Edit::Reverse,
                0,
                0,
                v.iter().rev().copied().collect(),
            );
            for a in 0..=len {
                let mut insert = v.clone();
                insert.insert(a, 100);
                check(Edit::Insert, a, 100, insert);
                if a == len {
                    continue;
                }
                let mut replaced = v.clone();
                replaced[a] = 100;
                check(Edit::Replace, a, 100, replaced);
                let mut removed = v.clone();
                removed.remove(a);
                check(|i, _| Edit::Remove(i), a, 0, removed);
                for b in 0..len {
                    let mut swapped = v.clone();
                    swapped.swap(a, b);
                    check(Edit::Swap, a, b, swapped);
                }
            }
        }
    }
}
