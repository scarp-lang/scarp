//! Source-local constant dependency validation receipts.
//!
//! A receipt proves only that one parsed module's local constant declarations
//! passed shape, duplicate, forward-reference, and dependency-cycle validation.
//! The linker still rebuilds every symbol and current cross-module dependency.

use super::ConstantCacheLimits;
use std::collections::VecDeque;

/// Live logical retention and lifetime counters for cached validation receipts.
/// Byte accounting covers exact loader identities and source text, not heap size.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConstantValidationStats {
    pub entries: usize,
    pub retained_bytes: usize,
    pub hits: u64,
    /// Includes a matching receipt that could not fit the current node budget.
    pub misses: u64,
    pub bypasses: u64,
    pub evictions: u64,
}

#[derive(Debug)]
struct Receipt {
    identity: String,
    source: String,
    entry: bool,
    nodes: usize,
}

impl Receipt {
    fn bytes(&self) -> usize {
        self.identity.len() + self.source.len()
    }
}

#[derive(Debug)]
pub(super) struct ModuleValidationCache {
    limits: ConstantCacheLimits,
    receipts: VecDeque<Receipt>,
    stats: ConstantValidationStats,
}

impl ModuleValidationCache {
    pub(super) fn new(limits: ConstantCacheLimits) -> Self {
        Self {
            limits,
            receipts: VecDeque::new(),
            stats: ConstantValidationStats::default(),
        }
    }

    pub(super) fn set_limits(&mut self, limits: ConstantCacheLimits) {
        self.limits = limits;
        if limits.max_entries == 0 || limits.max_retained_bytes == 0 {
            self.clear();
            return;
        }
        self.trim(limits.max_entries, limits.max_retained_bytes);
    }

    pub(super) fn stats(&self) -> ConstantValidationStats {
        ConstantValidationStats {
            entries: self.receipts.len(),
            ..self.stats
        }
    }

    pub(super) fn clear(&mut self) {
        self.stats.evictions = self
            .stats
            .evictions
            .saturating_add(self.receipts.len() as u64);
        self.receipts.clear();
        self.stats.retained_bytes = 0;
    }

    pub(super) fn evict_identity(&mut self, identity: &str) {
        let old = self.receipts.len();
        self.receipts.retain(|receipt| {
            if receipt.identity == identity {
                self.stats.retained_bytes -= receipt.bytes();
                false
            } else {
                true
            }
        });
        let removed = old - self.receipts.len();
        self.stats.evictions = self.stats.evictions.saturating_add(removed as u64);
    }

    pub(super) fn lookup(
        &mut self,
        identity: &str,
        source: &str,
        entry: bool,
        available_nodes: usize,
    ) -> Option<usize> {
        let paid = self
            .receipts
            .iter()
            .find(|receipt| {
                receipt.entry == entry && receipt.identity == identity && receipt.source == source
            })
            .map(|receipt| receipt.nodes)
            .filter(|&nodes| nodes <= available_nodes);
        if paid.is_some() {
            self.stats.hits = self.stats.hits.saturating_add(1);
        } else {
            self.stats.misses = self.stats.misses.saturating_add(1);
        }
        paid
    }

    pub(super) fn store(&mut self, identity: &str, source: &str, entry: bool, nodes: usize) {
        let available = self.limits.max_retained_bytes;
        let Some(bytes) = identity
            .len()
            .checked_add(source.len())
            .filter(|&bytes| available != 0 && bytes <= available)
        else {
            self.stats.bypasses = self.stats.bypasses.saturating_add(1);
            return;
        };
        let mut stored_identity = String::new();
        let mut stored_source = String::new();
        if self.limits.max_entries == 0
            || stored_identity.try_reserve_exact(identity.len()).is_err()
            || stored_source.try_reserve_exact(source.len()).is_err()
            || self.receipts.try_reserve(1).is_err()
        {
            self.stats.bypasses = self.stats.bypasses.saturating_add(1);
            return;
        }
        stored_identity.push_str(identity);
        stored_source.push_str(source);

        self.trim(self.limits.max_entries - 1, available - bytes);
        self.receipts.push_back(Receipt {
            identity: stored_identity,
            source: stored_source,
            entry,
            nodes,
        });
        self.stats.retained_bytes += bytes;
    }

    fn trim(&mut self, entries: usize, bytes: usize) {
        while self.receipts.len() > entries || self.stats.retained_bytes > bytes {
            let receipt = self.receipts.pop_front().expect("retention exceeds limit");
            self.stats.retained_bytes -= receipt.bytes();
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
    }
}
