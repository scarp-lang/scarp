//! Caller-owned caching of successfully parsed source-relative ASTs.
//!
//! Import validation, cycle detection and semantic compilation are NOT cached.
//! Original source bytes and trusted loader identity are compared exactly.

use crate::ast::{self, Program};
use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

/// Logical quotas, not a process-heap bound (AST strings, allocations, and
/// Vec capacities are not measured). A zero limit disables retention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyntaxCacheLimits {
    pub max_entries: usize,
    pub max_source_bytes: usize,
    pub max_identity_bytes: usize,
    pub max_ast_nodes: usize,
}
impl SyntaxCacheLimits {
    fn retention_disabled(self) -> bool {
        self.max_entries == 0
            || self.max_source_bytes == 0
            || self.max_identity_bytes == 0
            || self.max_ast_nodes == 0
    }
}
impl Default for SyntaxCacheLimits {
    fn default() -> Self {
        Self {
            max_entries: 128,
            max_source_bytes: 8 * 1024 * 1024,
            max_identity_bytes: 1024 * 1024,
            max_ast_nodes: 1_000_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyntaxCacheStats {
    pub entries: usize,
    pub retained_source_bytes: usize,
    pub retained_identity_bytes: usize,
    pub retained_ast_nodes: usize,
    pub hits: u64,
    pub misses: u64,
    pub bypasses: u64,
    pub evictions: u64,
}
#[derive(Debug)]
struct SyntaxEntry {
    identity: Arc<str>,
    source: String,
    program: Program,
    nodes: usize,
}

/// Bounded FIFO of successfully parsed module syntax trees.
/// On each hit, the tree is cloned and *all* source-relative syntax spans are
/// rebased to the newly assigned SourceMap offset. The original immutable
/// entry is not modified. This cache owns no loader and does no external I/O.
#[derive(Debug)]
pub struct SyntaxCache {
    limits: SyntaxCacheLimits,
    entries: VecDeque<Arc<SyntaxEntry>>,
    // The FIFO determines eviction only; exact hits search the versions
    // of this canonical identity, never unrelated files.
    versions: HashMap<Arc<str>, VecDeque<Arc<SyntaxEntry>>>,
    bytes: usize,
    identities: usize,
    nodes: usize,
    hits: u64,
    misses: u64,
    bypasses: u64,
    evictions: u64,
}
impl SyntaxCache {
    pub fn new(limits: SyntaxCacheLimits) -> Self {
        Self {
            limits,
            entries: VecDeque::new(),
            versions: HashMap::new(),
            bytes: 0,
            identities: 0,
            nodes: 0,
            hits: 0,
            misses: 0,
            bypasses: 0,
            evictions: 0,
        }
    }
    /// Reconfigure retained-syntax quotas without resetting lifetime counters.
    ///
    /// Existing entries are evicted oldest-first until every new quota is
    /// satisfied. Lowering any quota to zero drops all retained entries and
    /// prevents subsequent stores until that quota is raised again.
    /// Parsed programs already returned to callers remain unaffected.
    pub fn set_limits(&mut self, limits: SyntaxCacheLimits) {
        self.limits = limits;
        if limits.retention_disabled() {
            self.clear();
        } else {
            self.trim_to_limits();
        }
    }

    /// The current retention quotas, including any runtime reconfiguration.
    pub fn limits(&self) -> SyntaxCacheLimits {
        self.limits
    }

    fn trim_to_limits(&mut self) {
        while !self.entries.is_empty()
            && (self.entries.len() > self.limits.max_entries
                || self.bytes > self.limits.max_source_bytes
                || self.identities > self.limits.max_identity_bytes
                || self.nodes > self.limits.max_ast_nodes)
        {
            self.evict_oldest(None);
        }
    }

    pub fn stats(&self) -> SyntaxCacheStats {
        SyntaxCacheStats {
            entries: self.entries.len(),
            retained_source_bytes: self.bytes,
            retained_identity_bytes: self.identities,
            retained_ast_nodes: self.nodes,
            hits: self.hits,
            misses: self.misses,
            bypasses: self.bypasses,
            evictions: self.evictions,
        }
    }
    /// Reset retained successful parses. Counters remain lifetime cumulative.
    pub fn clear(&mut self) {
        self.evictions = self.evictions.saturating_add(self.entries.len() as u64);
        self.entries.clear();
        self.versions.clear();
        self.bytes = 0;
        self.identities = 0;
        self.nodes = 0;
    }
    /// Drop every parsed source version for an exact resolved loader identity
    /// without disturbing the FIFO order of other successfully parsed files.
    /// Counters remain lifetime cumulative; this is not secure memory erasure.
    pub fn evict_identity(&mut self, identity: &str) -> usize {
        self.evict_matching_identity(|candidate| candidate == identity)
    }

    pub(super) fn evict_matching_identity(
        &mut self,
        mut matches: impl FnMut(&str) -> bool,
    ) -> usize {
        // Evaluate each identity once in deterministic FIFO order, then
        // drop both indexes for the same set. A partial bucket removal would
        // otherwise leave stale ASTs reachable through the version index.
        let mut decisions = HashMap::new();
        for entry in &self.entries {
            decisions
                .entry(entry.identity.clone())
                .or_insert_with(|| matches(&entry.identity));
        }
        self.versions
            .retain(|identity, _| !decisions.get(identity).copied().unwrap_or(false));
        let mut removed = 0usize;
        let mut source_bytes = 0usize;
        let mut identity_bytes = 0usize;
        let mut nodes = 0usize;
        self.entries.retain(|entry| {
            if decisions.get(&entry.identity).copied().unwrap_or(false) {
                removed += 1;
                source_bytes += entry.source.len();
                identity_bytes += entry.identity.len();
                nodes += entry.nodes;
                false
            } else {
                true
            }
        });
        self.bytes -= source_bytes;
        self.identities -= identity_bytes;
        self.nodes -= nodes;
        self.evictions = self.evictions.saturating_add(removed as u64);
        removed
    }
    /// Return a cloned AST with all spans rebased, or record a miss.
    pub(crate) fn try_reuse(
        &mut self,
        identity: &str,
        source: &str,
        source_base: usize,
    ) -> Option<Program> {
        if let Some(old) = self
            .versions
            .get(identity)
            .and_then(|versions| versions.iter().find(|entry| entry.source == source))
        {
            let mut result = old.program.clone();
            ast::relocate(&mut result, source_base, false);
            self.hits = self.hits.saturating_add(1);
            return Some(result);
        }
        self.misses = self.misses.saturating_add(1);
        None
    }
    /// Retain a successful *full parser result*; never called for lexer or
    /// parser failures. Current import validation always runs separately.
    pub(crate) fn store(
        &mut self,
        identity: &str,
        source: &str,
        source_base: usize,
        parsed_absolute: &Program,
    ) {
        if self.limits.retention_disabled()
            || source.len() > self.limits.max_source_bytes
            || identity.len() > self.limits.max_identity_bytes
        {
            self.bypasses = self.bypasses.saturating_add(1);
            return;
        }
        let mut local = parsed_absolute.clone();
        let node_count = ast::relocate(&mut local, source_base, true);
        if node_count > self.limits.max_ast_nodes {
            self.bypasses = self.bypasses.saturating_add(1);
            return;
        }
        let Some(key) = self.reserve_admission(identity) else {
            self.bypasses = self.bypasses.saturating_add(1);
            return;
        };
        while self.entries.len() >= self.limits.max_entries
            || self.bytes > self.limits.max_source_bytes - source.len()
            || self.identities > self.limits.max_identity_bytes - identity.len()
            || self.nodes > self.limits.max_ast_nodes - node_count
        {
            self.evict_oldest(Some(identity));
        }
        self.bytes += source.len();
        self.identities += identity.len();
        self.nodes += node_count;
        let entry = Arc::new(SyntaxEntry {
            identity: key,
            source: source.to_owned(),
            program: local,
            nodes: node_count,
        });
        self.versions
            .get_mut(identity)
            .expect("reserved bucket")
            .push_back(entry.clone());
        self.entries.push_back(entry);
    }

    /// Reserve before evicting so failed admission does not lose an old
    /// snapshot. The target bucket stays allocated until its entry is added.
    fn reserve_admission(&mut self, identity: &str) -> Option<Arc<str>> {
        self.entries.try_reserve(1).ok()?;
        if let Some((key, _)) = self.versions.get_key_value(identity) {
            let key = key.clone();
            self.versions
                .get_mut(identity)
                .unwrap()
                .try_reserve(1)
                .ok()?;
            return Some(key);
        }
        let mut versions = VecDeque::new();
        versions.try_reserve(1).ok()?;
        self.versions.try_reserve(1).ok()?;
        let key: Arc<str> = Arc::from(identity);
        self.versions.insert(key.clone(), versions);
        Some(key)
    }

    fn evict_oldest(&mut self, pending: Option<&str>) {
        let old = self
            .entries
            .pop_front()
            .expect("excess retention implies an entry");
        let identity = old.identity.as_ref();
        let versions = self
            .versions
            .get_mut(identity)
            .expect("FIFO entry is indexed");
        let listed = versions.pop_front().expect("version is present");
        debug_assert!(Arc::ptr_eq(&old, &listed));
        if versions.is_empty() && pending != Some(identity) {
            self.versions.remove(identity);
        }
        self.bytes -= old.source.len();
        self.identities -= identity.len();
        self.nodes -= old.nodes;
        self.evictions = self.evictions.saturating_add(1);
    }
}
