//! Bounded best-fit reuse of cleared interpreter frame buffers.
//!
//! The pool retains only empty/Unit frame storage. It is deliberately tiny:
//! allocation reuse is an optimization, never a reason to keep arbitrarily
//! large retired frames alive.

use super::FrameStorage;
use crate::value::Value;

pub(super) const MAX_SPARE_BUFFER_ITEMS: usize = 128;
const MAX_SPARE_FRAMES: usize = 4;
const TAIL_CAPACITY_SLACK: usize = 4;

/// Adapt cleared frame arrays to a different recursive invocation. Keep
/// moderate slack for similarly sized calls, but do not carry a much wider
/// allocation indefinitely through a narrower tail chain.
pub(super) fn resize_tail_buffers(
    environment: &mut Vec<Value>,
    supplied: &mut Vec<bool>,
    slots: usize,
    parameters: usize,
) -> bool {
    let slots_trimmed = resize_tail_buffer(environment, slots, Value::Unit);
    let flags_trimmed = resize_tail_buffer(supplied, parameters, false);
    slots_trimmed || flags_trimmed
}

fn resize_tail_buffer<T: Clone>(storage: &mut Vec<T>, length: usize, fill: T) -> bool {
    let ceiling = MAX_SPARE_BUFFER_ITEMS.max(length.saturating_mul(TAIL_CAPACITY_SLACK));
    let trimmed = storage.capacity() > ceiling;
    if trimmed {
        *storage = Vec::new();
    }
    storage.resize(length, fill);
    trimmed
}

#[derive(Default)]
pub(super) struct FrameStoragePool {
    entries: Vec<FrameStorage>,
}

impl FrameStoragePool {
    /// Take the smallest retained frame that can satisfy both fixed arrays.
    /// Best-fit prevents a tiny call from consuming the only large reusable
    /// frame when a smaller one is available.
    pub(super) fn take(
        &mut self,
        environment_len: usize,
        supplied_len: usize,
    ) -> Option<FrameStorage> {
        let mut selected = None;
        let mut selected_key = (usize::MAX, usize::MAX, usize::MAX);
        for (index, (environment, supplied, _)) in self.entries.iter().enumerate() {
            if environment.capacity() < environment_len || supplied.capacity() < supplied_len {
                continue;
            }
            let excess = environment
                .capacity()
                .saturating_sub(environment_len)
                .saturating_add(supplied.capacity().saturating_sub(supplied_len));
            let total = environment.capacity().saturating_add(supplied.capacity());
            let key = (excess, total, index);
            if key < selected_key {
                selected_key = key;
                selected = Some(index);
            }
        }
        selected.map(|index| self.entries.swap_remove(index))
    }

    /// Retain one already-cleared storage snapshot if it stays within the
    /// per-buffer and pool-count ceilings. When full, keep the smaller total
    /// allocation footprint. This bounds idle memory independently of program
    /// recursion depth and call count.
    pub(super) fn insert(&mut self, storage: FrameStorage) {
        let (environment, supplied, _) = &storage;
        debug_assert!(environment.iter().all(|value| matches!(value, Value::Unit)));
        debug_assert!(supplied.iter().all(|&value| !value));
        if environment.capacity().max(supplied.capacity()) > MAX_SPARE_BUFFER_ITEMS {
            return;
        }
        if self.entries.len() < MAX_SPARE_FRAMES {
            self.entries.push(storage);
            return;
        }

        let new_size = storage_size(&storage);
        let (largest_index, largest_size) = self
            .entries
            .iter()
            .enumerate()
            .map(|(index, entry)| (index, storage_size(entry)))
            .max_by_key(|&(index, size)| (size, index))
            .expect("a full spare pool is nonempty");
        if new_size < largest_size {
            self.entries[largest_index] = storage;
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn capacities(&self) -> Vec<(usize, usize)> {
        let mut capacities: Vec<_> = self
            .entries
            .iter()
            .map(|(environment, supplied, _)| (environment.capacity(), supplied.capacity()))
            .collect();
        capacities.sort_unstable();
        capacities
    }
}

fn storage_size(storage: &FrameStorage) -> usize {
    storage.0.capacity().saturating_add(storage.1.capacity())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{evaluator::Workspace, value::Value};

    fn storage(environment: usize, supplied: usize) -> FrameStorage {
        let mut values = Vec::with_capacity(environment);
        values.resize(environment.min(3), Value::Unit);
        let mut flags = Vec::with_capacity(supplied);
        flags.resize(supplied.min(3), false);
        (values, flags, Workspace::default())
    }

    #[test]
    fn tail_layout_releases_both_oversized_cleared_allocations() {
        let (mut slots, mut supplied, _) = storage(1_024, 512);
        assert!(resize_tail_buffers(&mut slots, &mut supplied, 4, 2));
        assert_eq!(slots, vec![Value::Unit; 4]);
        assert_eq!(supplied, [false; 2]);
        assert!(slots.capacity() <= MAX_SPARE_BUFFER_ITEMS);
        assert!(supplied.capacity() <= MAX_SPARE_BUFFER_ITEMS);
    }

    #[test]
    fn tail_layout_retains_moderate_slack_and_can_expand_again() {
        let (mut slots, mut supplied, _) = storage(256, 128);
        let slot_storage = slots.as_ptr();
        let flag_storage = supplied.as_ptr();
        assert!(!resize_tail_buffers(&mut slots, &mut supplied, 64, 8));
        assert_eq!(slots.as_ptr(), slot_storage);
        assert_eq!(supplied.as_ptr(), flag_storage);
        assert!(!resize_tail_buffers(&mut slots, &mut supplied, 144, 128));
        assert_eq!(slots.as_ptr(), slot_storage);
        assert_eq!(supplied.as_ptr(), flag_storage);
        assert!(slots.iter().all(|value| matches!(value, Value::Unit)));
        assert!(supplied.iter().all(|&flag| !flag));
    }

    #[test]
    fn best_fit_prefers_the_smallest_adequate_frame() {
        let mut pool = FrameStoragePool::default();
        pool.insert(storage(16, 8));
        pool.insert(storage(64, 32));
        pool.insert(storage(32, 16));

        let selected = pool.take(20, 10).unwrap();
        assert_eq!(selected.0.capacity(), 32);
        assert_eq!(selected.1.capacity(), 16);
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.capacities(), vec![(16, 8), (64, 32)]);
    }

    #[test]
    fn insufficient_frames_remain_available_for_other_calls() {
        let mut pool = FrameStoragePool::default();
        pool.insert(storage(8, 8));
        pool.insert(storage(16, 4));
        assert!(pool.take(17, 1).is_none());
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.take(8, 8).unwrap().0.capacity(), 8);
        assert_eq!(pool.take(12, 4).unwrap().0.capacity(), 16);
        assert_eq!(pool.len(), 0);
    }

    #[test]
    fn full_pool_retains_the_smaller_total_footprints() {
        let mut pool = FrameStoragePool::default();
        for size in [16, 32, 48, 64] {
            pool.insert(storage(size, size / 2));
        }
        assert_eq!(pool.len(), MAX_SPARE_FRAMES);

        pool.insert(storage(8, 4));
        assert_eq!(pool.capacities(), vec![(8, 4), (16, 8), (32, 16), (48, 24)]);

        pool.insert(storage(96, 48));
        assert_eq!(pool.capacities(), vec![(8, 4), (16, 8), (32, 16), (48, 24)]);
    }

    #[test]
    fn oversized_buffers_are_never_retained() {
        let mut pool = FrameStoragePool::default();
        pool.insert(storage(MAX_SPARE_BUFFER_ITEMS + 1, 0));
        pool.insert(storage(0, MAX_SPARE_BUFFER_ITEMS + 1));
        assert_eq!(pool.len(), 0);
        assert!(pool.take(0, 0).is_none());
    }

    #[test]
    fn exact_buffer_limit_is_reusable() {
        let mut pool = FrameStoragePool::default();
        pool.insert(storage(MAX_SPARE_BUFFER_ITEMS, MAX_SPARE_BUFFER_ITEMS));
        let selected = pool
            .take(MAX_SPARE_BUFFER_ITEMS, MAX_SPARE_BUFFER_ITEMS)
            .unwrap();
        assert_eq!(selected.0.capacity(), MAX_SPARE_BUFFER_ITEMS);
        assert_eq!(selected.1.capacity(), MAX_SPARE_BUFFER_ITEMS);
    }

    #[test]
    fn zero_length_calls_choose_the_smallest_retained_storage() {
        let mut pool = FrameStoragePool::default();
        pool.insert(storage(64, 64));
        pool.insert(storage(1, 0));
        pool.insert(storage(8, 4));
        let selected = pool.take(0, 0).unwrap();
        assert_eq!(selected.0.capacity(), 1);
        assert_eq!(selected.1.capacity(), 0);
    }

    #[test]
    fn equal_excess_prefers_smaller_total_capacity() {
        let mut pool = FrameStoragePool::default();
        pool.insert(storage(12, 8));
        pool.insert(storage(14, 6));
        let selected = pool.take(10, 4).unwrap();
        // Both have six excess items and equal total capacity. The stable
        // numeric tie-break is insertion index, which is deterministic.
        assert_eq!((selected.0.capacity(), selected.1.capacity()), (12, 8));
    }

    #[test]
    fn storage_is_consumed_once_and_can_be_reinserted() {
        let mut pool = FrameStoragePool::default();
        pool.insert(storage(32, 16));
        let selected = pool.take(20, 10).unwrap();
        assert!(pool.take(20, 10).is_none());
        pool.insert(selected);
        assert!(pool.take(20, 10).is_some());
    }

    #[test]
    fn capacity_arithmetic_is_saturating() {
        // Vec capacities cannot approach usize::MAX in this test environment,
        // but storage_size and excess arithmetic intentionally use saturating
        // addition. Exercise ordinary large bounded entries through that path.
        let mut pool = FrameStoragePool::default();
        for _ in 0..MAX_SPARE_FRAMES {
            pool.insert(storage(MAX_SPARE_BUFFER_ITEMS, MAX_SPARE_BUFFER_ITEMS));
        }
        assert_eq!(pool.len(), MAX_SPARE_FRAMES);
        assert!(pool
            .take(MAX_SPARE_BUFFER_ITEMS, MAX_SPARE_BUFFER_ITEMS)
            .is_some());
    }
}
