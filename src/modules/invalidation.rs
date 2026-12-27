//! Conservative dependency invalidation over previously validated module graphs.
//!
//! This is an opt-in planning API, not an incremental compiler or a cache.
//! Source identities come from the compiler's trusted loader. No filesystem or
//! loader access occurs here; only callers can establish whether a file changed.

use super::{ModuleProgram, SourceId, SourceMap};
use std::{cmp::Ordering, error::Error, fmt, sync::Arc};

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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransitionImpact {
    /// Removed files in old-graph discovery order.
    pub removed_old: Vec<SourceId>,
    /// Newly reachable files in new-graph discovery order.
    pub added_new: Vec<SourceId>,
    /// Same-identity files with changed text, label, qualifier or import target.
    pub modified_old: Vec<SourceId>,
    pub modified_new: Vec<SourceId>,
    /// Changed roots and all their transitive importers in each graph.
    pub affected_old: Vec<SourceId>,
    pub affected_new: Vec<SourceId>,
}

/// Immutable dependency metadata referring to exactly one compiled source graph.
///
/// SourceId and SymbolId are not stable across graph rebuilds. Keep this
/// snapshot scoped to its original compilation and compare canonical loader
/// identities to bridge versions. Clones share the original validated text
/// and compiler-owned diagnostic qualifiers.
#[derive(Debug, Clone)]
pub struct InvalidationSnapshot {
    identities: Vec<String>,
    // Source IDs sorted by canonical identity; the text is owned only once.
    identity_order: Vec<SourceId>,
    sources: Arc<SourceMap>,
    diagnostic_qualifiers: Arc<[Option<String>]>,
    // Per-import target IDs, in original declaration order (duplicates kept).
    forward: Vec<Vec<SourceId>>,
    reverse: Vec<Vec<SourceId>>,
    limits: InvalidationLimits,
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
        let mut identities = Vec::new();
        let mut forward = Vec::new();
        let mut reverse = Vec::new();
        identities
            .try_reserve(files)
            .map_err(|_| InvalidationError::Allocation)?;
        forward
            .try_reserve(files)
            .map_err(|_| InvalidationError::Allocation)?;
        reverse
            .try_reserve(files)
            .map_err(|_| InvalidationError::Allocation)?;

        let mut identity_order = Vec::new();
        identity_order
            .try_reserve_exact(files)
            .map_err(|_| InvalidationError::Allocation)?;
        let mut identity_bytes = 0usize;
        let mut total_edges = 0usize;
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
            // Preserve EVERY resolved import occurrence, not only unique
            // dependencies: aliases can retarget while the distinct target
            // set stays identical (A,A,B -> A,B,B).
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
            if imports.iter().any(|import| import.target >= files)
                || importers.iter().any(|&source| source >= files)
            {
                return Err(InvalidationError::InvalidGraph);
            }
            identities.push(module.identity.clone());
            identity_order.push(id);
            forward.push(imports.iter().map(|import| import.target).collect());
            reverse.push(importers.to_vec());
        }

        identity_order.sort_unstable_by(|&a, &b| identities[a].cmp(&identities[b]));
        if identity_order
            .windows(2)
            .any(|pair| identities[pair[0]] == identities[pair[1]])
        {
            return Err(InvalidationError::DuplicateIdentity);
        }
        Ok(Self {
            identities,
            identity_order,
            sources: program.sources().clone(),
            diagnostic_qualifiers: program.diagnostic_qualifiers.clone(),
            forward,
            reverse,
            limits,
        })
    }

    pub fn file_count(&self) -> usize {
        self.identities.len()
    }

    /// Compiler-resolved source identity (not a human-facing display name).
    pub fn identity(&self, source: SourceId) -> Option<&str> {
        self.identities.get(source).map(String::as_str)
    }

    pub(super) fn id_for(&self, identity: &str) -> Option<SourceId> {
        self.identity_order
            .binary_search_by(|&id| self.identities[id].as_str().cmp(identity))
            .ok()
            .map(|index| self.identity_order[index])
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
            let changed_text = self.sources.source(old) != next.sources.source(new);
            // A loader may retain its canonical identity while changing the
            // human-facing source label; diagnostics and tooling locations
            // must not silently keep that old display name.
            let changed_label = self.sources.files()[old].name != next.sources.files()[new].name;
            // The display name names a source location, whereas the
            // qualifier also appears inside callable diagnostics. Cache hits
            // already check it; invalidation must not report it as unchanged.
            let changed_qualifier =
                self.diagnostic_qualifiers[old] != next.diagnostic_qualifiers[new];
            let targets_changed = self.forward[old].len() != next.forward[new].len()
                || self.forward[old]
                    .iter()
                    .zip(&next.forward[new])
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

    /// Merge the sorted indexes by canonical identity. Comparing import
    /// vectors can then use the translation table instead of repeating
    /// identity string comparisons per edge.
    fn align_identities(&self, next: &Self) -> (Vec<Option<SourceId>>, Vec<bool>) {
        let mut old_to_new = vec![None; self.file_count()];
        let mut matched_new = vec![false; next.file_count()];
        let mut old_index = 0;
        let mut new_index = 0;
        while let (Some(&old), Some(&new)) = (
            self.identity_order.get(old_index),
            next.identity_order.get(new_index),
        ) {
            match self.identities[old].cmp(&next.identities[new]) {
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
        let mut dirty = vec![false; self.file_count()];
        let mut pending = Vec::new();
        let enqueue = |id, seen: &mut [bool], work: &mut Vec<_>| {
            if !std::mem::replace(&mut seen[id], true) {
                work.push(id);
            }
        };
        for &id in roots {
            enqueue(id, &mut dirty, &mut pending);
        }
        while let Some(id) = pending.pop() {
            for &importer in &self.reverse[id] {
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
