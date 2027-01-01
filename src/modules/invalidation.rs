//! Conservative dependency invalidation over previously validated module graphs.
//!
//! This is an opt-in planning API, not an incremental compiler or a cache.
//! Source identities come from the compiler's trusted loader. No filesystem or
//! loader access occurs here; only callers can establish whether a file changed.

use super::{ModuleProgram, SourceId, SourceMap};
use std::{cmp::Ordering, collections::BTreeSet, error::Error, fmt, sync::Arc};

/// Independent limits for retained invalidation metadata and preflight edits.
/// The edge limit counts import declarations, not distinct target files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidationLimits {
    pub max_files: usize,
    pub max_edges: usize,
    pub max_identity_bytes: usize,
    pub max_changed_files: usize,
}
impl Default for InvalidationLimits {
    fn default() -> Self {
        Self {
            max_files: 128,
            max_edges: 1024,
            max_identity_bytes: 1024 * 1024,
            max_changed_files: 128,
        }
    }
}

/// Structural limits are checked before exposing any partially built snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidationError {
    FileLimit,
    EdgeLimit,
    IdentityLimit,
    EditLimit,
    DuplicateIdentity,
    InvalidGraph,
    RevisionCount,
    Allocation,
}
impl fmt::Display for InvalidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileLimit => f.write_str("invalidation file count limit exceeded"),
            Self::EdgeLimit => f.write_str("invalidation import edge limit exceeded"),
            Self::IdentityLimit => f.write_str("invalidation identity byte limit exceeded"),
            Self::EditLimit => f.write_str("invalidation changed file limit exceeded"),
            Self::DuplicateIdentity => f.write_str("duplicate loader identity in module graph"),
            Self::InvalidGraph => f.write_str("invalid compiler module graph metadata"),
            Self::RevisionCount => {
                f.write_str("revision vector length does not match its source graph")
            }
            Self::Allocation => f.write_str("could not reserve invalidation metadata"),
        }
    }
}
impl Error for InvalidationError {}

/// A preflight result, expressed in SourceIds of the ORIGINAL graph.
///
/// For every nonempty edit list the loader must still rediscover and revalidate
/// the graph; newly introduced imports, deletions or invalid code cannot be
/// inferred from the previous source graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditImpact {
    pub affected: Vec<SourceId>,
    pub unknown_identity: bool,
    pub must_rediscover: bool,
}

/// Compare successful graphs by exact source and loader metadata, never
/// mtimes or unstable SourceIds.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TransitionImpact {
    /// Removed files in old-graph discovery order.
    pub removed_old: Vec<SourceId>,
    /// Newly reachable files in new-graph discovery order.
    pub added_new: Vec<SourceId>,
    /// Same-identity files with changed text, label, qualifier or import target.
    /// Paired with modified_new in old discovery order for compatibility.
    pub modified_old: Vec<SourceId>,
    pub modified_new: Vec<SourceId>,
    /// Changed roots and all their transitive importers in each graph.
    pub affected_old: Vec<SourceId>,
    pub affected_new: Vec<SourceId>,
}

/// Exact source transition plus document revision changes across matching identities.
///
/// Revision-only roots matter to an editor even when their text is identical.
/// SourceIds in each vector belong to that vector's own graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RevisionTransition {
    pub source: TransitionImpact,
    pub revision_modified_old: Vec<SourceId>,
    pub revision_modified_new: Vec<SourceId>,
    pub affected_old: Vec<SourceId>,
    pub affected_new: Vec<SourceId>,
}

/// Immutable dependency metadata referring to exactly one compiled source graph.
///
/// SourceId and SymbolId are not stable across graph rebuilds. Keep this
/// snapshot scoped to its original compilation and compare canonical loader
/// identities to bridge versions. Clones are cheap: all validated metadata
/// and source text are immutable and shared.
#[derive(Debug, Clone)]
pub struct InvalidationSnapshot {
    metadata: Arc<SnapshotMetadata>,
    limits: InvalidationLimits,
}

#[derive(Debug)]
struct SnapshotMetadata {
    identities: Identities,
    // Source IDs sorted by canonical identity; the text is owned only once.
    identity_order: Vec<SourceId>,
    sources: Arc<SourceMap>,
    diagnostic_qualifiers: Arc<[Option<String>]>,
    // Per-import target IDs, in original declaration order (duplicates kept).
    forward: Adjacency,
    reverse: Adjacency,
}

/// UTF-8 identities are appended as complete strings; every offset is
/// therefore a character boundary, including repeated offsets for empty keys.
#[derive(Debug)]
struct Identities {
    text: String,
    offsets: Vec<usize>,
}
impl Identities {
    fn new(files: usize, bytes: usize) -> Result<Self, InvalidationError> {
        let mut result = Self {
            text: String::new(),
            offsets: reserve(offset_count(files)?)?,
        };
        result
            .text
            .try_reserve_exact(bytes)
            .map_err(|_| InvalidationError::Allocation)?;
        result.offsets.push(0);
        Ok(result)
    }

    fn append(&mut self, identity: &str) {
        self.text.push_str(identity);
        self.offsets.push(self.text.len());
    }

    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    fn get(&self, id: SourceId) -> Option<&str> {
        (id < self.len()).then(|| self.at(id))
    }

    fn at(&self, id: SourceId) -> &str {
        &self.text[self.offsets[id]..self.offsets[id + 1]]
    }
}

fn offset_count(files: usize) -> Result<usize, InvalidationError> {
    files.checked_add(1).ok_or(InvalidationError::FileLimit)
}

/// Dense, SourceId-indexed ranges preserve original ordering and avoid
/// allocating a separate adjacency list for each nonempty module.
#[derive(Debug)]
struct Adjacency {
    offsets: Vec<usize>,
    edges: Vec<SourceId>,
}
impl Adjacency {
    fn new(files: usize, edges: usize) -> Result<Self, InvalidationError> {
        let mut result = Self {
            offsets: reserve(offset_count(files)?)?,
            edges: reserve(edges)?,
        };
        result.offsets.push(0);
        Ok(result)
    }

    fn append(&mut self, sources: impl IntoIterator<Item = SourceId>) {
        self.edges.extend(sources);
        self.offsets.push(self.edges.len());
    }

    fn get(&self, id: SourceId) -> &[SourceId] {
        &self.edges[self.offsets[id]..self.offsets[id + 1]]
    }
}

fn reserve<T>(length: usize) -> Result<Vec<T>, InvalidationError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(length)
        .map_err(|_| InvalidationError::Allocation)?;
    Ok(result)
}

impl InvalidationSnapshot {
    /// Extract the compiler's own dependency edges. No secondary parser,
    /// import resolver, path normalization, or external I/O is performed.
    pub fn new(
        program: &ModuleProgram,
        limits: InvalidationLimits,
    ) -> Result<Self, InvalidationError> {
        let files = program.modules().len();
        if files > limits.max_files {
            return Err(InvalidationError::FileLimit);
        }
        if program.sources().files().len() != files || program.diagnostic_qualifiers.len() != files
        {
            return Err(InvalidationError::InvalidGraph);
        }
        // Validate all graph bounds before allocating any retained metadata.
        // Keep distinct counts: forward tracks every declaration while
        // reverse tracks each unique importer once.
        let mut identity_bytes = 0usize;
        let mut total_edges = 0usize;
        let mut reverse_edges = 0usize;
        for (id, module) in program.modules().iter().enumerate() {
            if module.source != id {
                return Err(InvalidationError::DuplicateIdentity);
            }
            identity_bytes = identity_bytes
                .checked_add(module.identity.len())
                .ok_or(InvalidationError::IdentityLimit)?;
            if identity_bytes > limits.max_identity_bytes {
                return Err(InvalidationError::IdentityLimit);
            }
            let imports = program
                .imports_in(id)
                .ok_or(InvalidationError::InvalidGraph)?;
            let importers = program
                .dependents(id)
                .ok_or(InvalidationError::InvalidGraph)?;
            total_edges = total_edges
                .checked_add(imports.len())
                .ok_or(InvalidationError::EdgeLimit)?;
            if total_edges > limits.max_edges {
                return Err(InvalidationError::EdgeLimit);
            }
            reverse_edges = reverse_edges
                .checked_add(importers.len())
                .ok_or(InvalidationError::InvalidGraph)?;
            if imports.iter().any(|import| import.target >= files)
                || importers.iter().any(|&source| source >= files)
            {
                return Err(InvalidationError::InvalidGraph);
            }
        }
        if reverse_edges > total_edges {
            return Err(InvalidationError::InvalidGraph);
        }
        let mut identities = Identities::new(files, identity_bytes)?;
        let mut identity_order = reserve(files)?;
        let mut forward = Adjacency::new(files, total_edges)?;
        let mut reverse = Adjacency::new(files, reverse_edges)?;
        for (id, module) in program.modules().iter().enumerate() {
            identities.append(&module.identity);
            identity_order.push(id);
            // Preserve every occurrence, not just distinct targets:
            // A,A,B -> A,B,B is a modification even with identical sets.
            forward.append(
                program
                    .imports_in(id)
                    .unwrap()
                    .iter()
                    .map(|edge| edge.target),
            );
            reverse.append(program.dependents(id).unwrap().iter().copied());
        }
        identity_order.sort_unstable_by(|&a, &b| identities.at(a).cmp(identities.at(b)));
        if identity_order
            .windows(2)
            .any(|pair| identities.at(pair[0]) == identities.at(pair[1]))
        {
            return Err(InvalidationError::DuplicateIdentity);
        }
        Ok(Self {
            metadata: Arc::new(SnapshotMetadata {
                identities,
                identity_order,
                sources: program.sources().clone(),
                diagnostic_qualifiers: program.diagnostic_qualifiers.clone(),
                forward,
                reverse,
            }),
            limits,
        })
    }

    pub fn file_count(&self) -> usize {
        self.metadata.identities.len()
    }

    /// Compiler-resolved source identity (not a human-facing display name).
    pub fn identity(&self, source: SourceId) -> Option<&str> {
        self.metadata.identities.get(source)
    }

    pub(super) fn id_for(&self, identity: &str) -> Option<SourceId> {
        self.metadata
            .identity_order
            .binary_search_by(|&id| self.metadata.identities.at(id).cmp(identity))
            .ok()
            .map(|index| self.metadata.identity_order[index])
    }

    /// Preflight edits using the old graph's identity space. Unknown
    /// identities invalidate the entire graph: they may be new imports,
    /// deleted imports or paths whose loader identity has changed.
    ///
    /// Passing no changes is an assertion from the caller, not a check
    /// that files are unchanged. It never authorizes a compiler cache hit.
    pub fn plan_edits(&self, changed: &[&str]) -> Result<EditImpact, InvalidationError> {
        self.plan_edit_roots(changed).map(|(impact, _)| impact)
    }

    /// Return the directly edited source IDs as a second sorted set for
    /// front-end retention, distinct from the transitive semantic closure.
    pub(super) fn plan_edit_roots(
        &self,
        changed: &[&str],
    ) -> Result<(EditImpact, Vec<SourceId>), InvalidationError> {
        if changed.len() > self.limits.max_changed_files {
            return Err(InvalidationError::EditLimit);
        }
        // Check the complete input before resolving any identity: an unknown
        // path still invalidates the graph, but must not bypass later quotas.
        let mut bytes = 0usize;
        for identity in changed {
            bytes = bytes
                .checked_add(identity.len())
                .ok_or(InvalidationError::IdentityLimit)?;
            if bytes > self.limits.max_identity_bytes {
                return Err(InvalidationError::IdentityLimit);
            }
        }
        let mut roots = Vec::new();
        roots
            .try_reserve(changed.len())
            .map_err(|_| InvalidationError::Allocation)?;
        for identity in changed {
            match self.id_for(identity) {
                Some(id) => roots.push(id),
                None => {
                    return Ok((
                        EditImpact {
                            affected: (0..self.file_count()).collect(),
                            unknown_identity: true,
                            must_rediscover: true,
                        },
                        Vec::new(),
                    ));
                }
            }
        }
        roots.sort_unstable();
        roots.dedup();
        Ok((
            EditImpact {
                affected: self.closure(roots.iter()),
                unknown_identity: false,
                must_rediscover: !changed.is_empty(),
            },
            roots,
        ))
    }

    /// Exact source-content, diagnostic metadata and resolved-target comparison
    /// between successful compilations. Unchanged text can still be a root if
    /// a loader changes its display label, diagnostic qualifier or import target.
    ///
    /// This validates dependency impact, not eligibility to reuse a compiled
    /// program: compiler options, source revisions, successful parse/type-check,
    /// SourceId renumbering and diagnostic locations still need their own gate.
    pub fn compare(&self, next: &Self) -> TransitionImpact {
        // Shared immutable metadata includes all inputs to comparison.
        if Arc::ptr_eq(&self.metadata, &next.metadata) {
            return TransitionImpact::default();
        }
        let mut removed_old = Vec::new();
        let mut added_new = Vec::new();
        let mut modified_old = Vec::new();
        let mut modified_new = Vec::new();

        let (old_to_new, matched_new) = self.align_identities(next);
        for (old, &mapped) in old_to_new.iter().enumerate() {
            let Some(new) = mapped else {
                removed_old.push(old);
                continue;
            };
            let changed_text =
                self.metadata.sources.source(old) != next.metadata.sources.source(new);
            // A loader may retain its canonical identity while changing the
            // human-facing source label; diagnostics and tooling locations
            // must not silently keep that old display name.
            let changed_label =
                self.metadata.sources.files()[old].name != next.metadata.sources.files()[new].name;
            // The display name names a source location, whereas the
            // qualifier also appears inside callable diagnostics. Cache hits
            // already check it; invalidation must not report it as unchanged.
            let changed_qualifier = self.metadata.diagnostic_qualifiers[old]
                != next.metadata.diagnostic_qualifiers[new];
            let previous_targets = self.metadata.forward.get(old);
            let next_targets = next.metadata.forward.get(new);
            let targets_changed = previous_targets.len() != next_targets.len()
                || previous_targets
                    .iter()
                    .zip(next_targets)
                    .any(|(&left, &right)| old_to_new[left] != Some(right));
            if changed_text || changed_label || changed_qualifier || targets_changed {
                modified_old.push(old);
                modified_new.push(new);
            }
        }
        for (new, matched) in matched_new.into_iter().enumerate() {
            if !matched {
                added_new.push(new);
            }
        }
        let affected_old = self.closure(removed_old.iter().chain(&modified_old));
        let affected_new = next.closure(added_new.iter().chain(&modified_new));
        TransitionImpact {
            removed_old,
            added_new,
            modified_old,
            modified_new,
            affected_old,
            affected_new,
        }
    }

    /// Compare validated source graphs and optional loader revisions. Absence
    /// of a revision is distinct from a loaded revision of zero.
    ///
    /// The vectors must be in their own snapshots' discovery order. The
    /// returned closure is the union of source and revision roots, not a cache
    /// hit authorization. No loaded bytes or revision history are inferred.
    pub fn compare_with_revisions(
        &self,
        next: &Self,
        old_revisions: &[Option<u64>],
        new_revisions: &[Option<u64>],
    ) -> Result<RevisionTransition, InvalidationError> {
        if old_revisions.len() != self.file_count() || new_revisions.len() != next.file_count() {
            return Err(InvalidationError::RevisionCount);
        }
        let source = self.compare(next);
        let (old_to_new, _) = self.align_identities(next);
        let mut revision_modified_old = Vec::new();
        let mut revision_modified_new = Vec::new();
        for (old, new) in old_to_new.into_iter().enumerate() {
            if let Some(new) = new {
                if old_revisions[old] != new_revisions[new] {
                    revision_modified_old.push(old);
                    revision_modified_new.push(new);
                }
            }
        }
        revision_modified_new.sort_unstable();
        let affected_old = self.closure(source.affected_old.iter().chain(&revision_modified_old));
        let affected_new = next.closure(source.affected_new.iter().chain(&revision_modified_new));
        Ok(RevisionTransition {
            source,
            revision_modified_old,
            revision_modified_new,
            affected_old,
            affected_new,
        })
    }

    /// Order a selected subset of old-graph source IDs for a dependency-first
    /// rebuild. Dependencies outside the selection are not included. Duplicate
    /// import declarations and duplicate selected IDs do not duplicate output.
    /// Among independent ready sources the smallest discovery ID goes first.
    ///
    /// This is a scheduling aid for this validated graph, not a substitute for
    /// discovering the new graph after edits. Invalid IDs and over-budget
    /// input are rejected without exposing a partial order.
    pub fn dependency_order(
        &self,
        selected: &[SourceId],
    ) -> Result<Vec<SourceId>, InvalidationError> {
        if selected.len() > self.limits.max_files {
            return Err(InvalidationError::FileLimit);
        }
        let mut included = vec![false; self.file_count()];
        for &id in selected {
            *included
                .get_mut(id)
                .ok_or(InvalidationError::InvalidGraph)? = true;
        }
        let mut remaining = vec![0usize; self.file_count()];
        let mut ready = BTreeSet::new();
        let mut count = 0usize;
        for (id, &is_selected) in included.iter().enumerate() {
            if !is_selected {
                continue;
            }
            count += 1;
            // The forward list preserves import declarations, whereas the
            // reverse list is deduplicated. Count each target once to match it.
            let dependencies: BTreeSet<_> = self
                .metadata
                .forward
                .get(id)
                .iter()
                .copied()
                .filter(|&target| included[target])
                .collect();
            remaining[id] = dependencies.len();
            if remaining[id] == 0 {
                ready.insert(id);
            }
        }
        let mut ordered = Vec::new();
        ordered
            .try_reserve_exact(count)
            .map_err(|_| InvalidationError::Allocation)?;
        while let Some(id) = ready.pop_first() {
            ordered.push(id);
            for &importer in self.metadata.reverse.get(id) {
                if included[importer] {
                    remaining[importer] = remaining[importer]
                        .checked_sub(1)
                        .ok_or(InvalidationError::InvalidGraph)?;
                    if remaining[importer] == 0 {
                        ready.insert(importer);
                    }
                }
            }
        }
        if ordered.len() != count {
            return Err(InvalidationError::InvalidGraph);
        }
        Ok(ordered)
    }

    /// Merge the sorted indexes by canonical identity. Comparing import
    /// vectors can then use the translation table instead of repeating
    /// identity string comparisons per edge.
    fn align_identities(&self, next: &Self) -> (Vec<Option<SourceId>>, Vec<bool>) {
        let mut old_to_new = vec![None; self.file_count()];
        let mut matched_new = vec![false; next.file_count()];
        let mut old_index = 0;
        let mut new_index = 0;
        while let (Some(&old), Some(&new)) = (
            self.metadata.identity_order.get(old_index),
            next.metadata.identity_order.get(new_index),
        ) {
            match self
                .metadata
                .identities
                .at(old)
                .cmp(next.metadata.identities.at(new))
            {
                Ordering::Less => old_index += 1,
                Ordering::Greater => new_index += 1,
                Ordering::Equal => {
                    old_to_new[old] = Some(new);
                    matched_new[new] = true;
                    old_index += 1;
                    new_index += 1;
                }
            }
        }
        (old_to_new, matched_new)
    }

    /// Sorted, deduplicated transitive importer closure, including roots.
    fn closure<'a>(&self, roots: impl IntoIterator<Item = &'a SourceId>) -> Vec<SourceId> {
        let mut roots = roots.into_iter();
        let Some(&first) = roots.next() else {
            return Vec::new();
        };
        let mut dirty = vec![false; self.file_count()];
        let mut pending = Vec::new();
        let enqueue = |id, seen: &mut [bool], work: &mut Vec<_>| {
            if !std::mem::replace(&mut seen[id], true) {
                work.push(id);
            }
        };
        enqueue(first, &mut dirty, &mut pending);
        for &id in roots {
            enqueue(id, &mut dirty, &mut pending);
        }
        while let Some(id) = pending.pop() {
            for &importer in self.metadata.reverse.get(id) {
                enqueue(importer, &mut dirty, &mut pending);
            }
        }
        dirty
            .into_iter()
            .enumerate()
            .filter_map(|(id, affected)| affected.then_some(id))
            .collect()
    }
}
