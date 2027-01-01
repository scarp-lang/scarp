//! Opt-in, bounded incremental compilation of a sequence of trusted graphs.
//!
//! All source discovery, import resolution, parsing validation and semantic
//! budget checks continue through the ordinary compiler. Source-relative
//! syntax and token reuse, exact validated constant reuse and an exact
//! whole-graph semantic cache are independent. The transition report is a
//! dependency schedule, not proof that a different graph can reuse linking.
use super::{
    CacheLimits, CacheStats, CacheStatus, CachedCompileError, CompilationCache, ConstantCache,
    ConstantCacheLimits, ConstantCacheStats, ConstantValidationStats, SyntaxCache,
    SyntaxCacheLimits, SyntaxCacheStats, TokenCache, TokenCacheLimits, TokenCacheStats,
};
use crate::{
    modules::{
        invalidation::{
            EditImpact, InvalidationError, InvalidationLimits, InvalidationSnapshot,
            RevisionTransition,
        },
        load_with_frontend_caches, ConstantLimits, ModuleLimits, ModuleProgram, SourceId,
        SourceLoader,
    },
    types::TypeLimits,
};
use std::{error::Error, fmt, sync::Arc};

/// All compilation work budgets are per request. Changing them prevents
/// misleading transition comparisons and exact semantic hits across budgets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IncrementalCompileOptions {
    pub module_limits: ModuleLimits,
    pub constant_limits: ConstantLimits,
    pub type_limits: TypeLimits,
    /// Require every source to supply its revision atomically with its bytes.
    /// When false, unversioned sources are supported through exact byte and
    /// loader-metadata matching; their reported revision is None.
    pub require_loaded_revisions: bool,
}

/// Independent retention limits. The last successful transition baseline
/// holds a source-map reference independently of the semantic cache: charge
/// those logical source bytes to its own limit, even when the semantic cache
/// is disabled or evicts the corresponding compiled program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IncrementalCacheLimits {
    pub semantic: CacheLimits,
    pub tokens: TokenCacheLimits,
    pub syntax: SyntaxCacheLimits,
    pub constants: ConstantCacheLimits,
    pub constant_validation: ConstantCacheLimits,
    pub invalidation: InvalidationLimits,
    pub max_transition_source_bytes: usize,
}

impl Default for IncrementalCacheLimits {
    fn default() -> Self {
        Self {
            semantic: CacheLimits::default(),
            tokens: TokenCacheLimits::default(),
            syntax: SyntaxCacheLimits::default(),
            constants: ConstantCacheLimits::default(),
            constant_validation: ConstantCacheLimits::default(),
            invalidation: InvalidationLimits::default(),
            max_transition_source_bytes: 16 * 1024 * 1024,
        }
    }
}

/// Retention and lifetime counters for every independent reuse tier.
/// Logical byte charges are not heap or process memory estimates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IncrementalStats {
    pub semantic: CacheStats,
    pub tokens: TokenCacheStats,
    pub syntax: SyntaxCacheStats,
    pub constants: ConstantCacheStats,
    pub constant_validation: Option<ConstantValidationStats>,
    pub transition_source_bytes: usize,
    pub successful_requests: u64,
    pub failed_requests: u64,
}

#[derive(Debug)]
pub enum IncrementalCompileError {
    Compile(CachedCompileError),
    MissingLoadedRevision { source: SourceId, identity: String },
    RevisionAllocation,
}

impl fmt::Display for IncrementalCompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compile(error) => error.fmt(f),
            Self::MissingLoadedRevision { source, identity } => write!(
                f,
                "source {source} ({identity:?}) did not supply an atomic loaded revision"
            ),
            Self::RevisionAllocation => f.write_str("could not retain loaded source revisions"),
        }
    }
}

impl Error for IncrementalCompileError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Compile(error) => Some(error),
            Self::MissingLoadedRevision { .. } | Self::RevisionAllocation => None,
        }
    }
}

impl From<CachedCompileError> for IncrementalCompileError {
    fn from(error: CachedCompileError) -> Self {
        Self::Compile(error)
    }
}

/// The compiler may succeed when optional dependency reporting exceeds a
/// retention budget. Do not silently return an empty impact in that case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionUnavailable {
    SourceBudget,
    Metadata(InvalidationError),
    PreviousBaselineUnavailable,
}

/// Transition relative to the previous successful request in this session.
/// A failed request publishes no program and does not advance the baseline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IncrementalTransition {
    FirstSuccess,
    /// Entry spelling or compiler work options changed. This does not claim
    /// the graphs are equivalent, even when their source contents coincide.
    ContextChanged,
    Compared {
        impact: Box<RevisionTransition>,
        /// Dependency-first order of affected sources in the current graph.
        rebuild_order: Vec<SourceId>,
    },
    Unavailable(TransitionUnavailable),
}

/// Successful compiler result. The program and revision vector use only this
/// graph's freshly validated source coordinate space.
#[derive(Debug, Clone)]
pub struct IncrementalProgram {
    pub program: Arc<ModuleProgram>,
    pub status: CacheStatus,
    pub revisions: Vec<Option<u64>>,
    pub transition: IncrementalTransition,
}

/// Old-graph impact and dependency-first order, suitable for planning
/// before a subsequent trusted compile. Never use this to skip discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncrementalEditPlan {
    pub impact: EditImpact,
    pub rebuild_order: Vec<SourceId>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IncrementalEvictions {
    pub semantic: usize,
    pub tokens: usize,
    pub syntax: usize,
    pub constants: usize,
    /// Independent source-local constant validation receipts.
    pub constant_validation: usize,
    pub discarded_transition_baseline: bool,
}

/// Result of a preflighted multi-tier retention purge. The previous baseline
/// is retained for the next exact transition comparison, not as a compiler
/// result; use clear or evict_identity to explicitly discard that baseline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncrementalPlannedPurge {
    pub plan: IncrementalEditPlan,
    pub removed: IncrementalEvictions,
}

#[derive(Debug)]
struct Baseline {
    snapshot: InvalidationSnapshot,
    revisions: Vec<Option<u64>>,
    entry: String,
    options: IncrementalCompileOptions,
    source_bytes: usize,
}

/// Caller-owned incremental pipeline. Keep one session per trusted
/// workspace; changes to loader inputs still require fresh graph discovery.
/// There are no global caches, file watching or implicit source reads.
#[derive(Debug)]
pub struct IncrementalCompiler {
    limits: IncrementalCacheLimits,
    semantic: CompilationCache,
    tokens: TokenCache,
    syntax: SyntaxCache,
    constants: ConstantCache,
    baseline: Option<Baseline>,
    successful_requests: u64,
    failed_requests: u64,
}

impl Default for IncrementalCompiler {
    fn default() -> Self {
        Self::new(IncrementalCacheLimits::default())
    }
}

impl IncrementalCompiler {
    pub fn new(limits: IncrementalCacheLimits) -> Self {
        let mut constants = ConstantCache::new(limits.constants);
        constants.set_module_validation_limits(limits.constant_validation);
        Self {
            limits,
            semantic: CompilationCache::new(limits.semantic),
            tokens: TokenCache::new(limits.tokens),
            syntax: SyntaxCache::new(limits.syntax),
            constants,
            baseline: None,
            successful_requests: 0,
            failed_requests: 0,
        }
    }

    pub fn limits(&self) -> IncrementalCacheLimits {
        self.limits
    }

    /// Enforce decreased retention limits immediately. The independently
    /// charged transition baseline is discarded if its budget or metadata
    /// policy is no longer compatible with the new limits.
    pub fn set_limits(&mut self, limits: IncrementalCacheLimits) {
        if self.limits.invalidation != limits.invalidation
            || self.baseline.as_ref().is_some_and(|baseline| {
                baseline.source_bytes > limits.max_transition_source_bytes
                    || limits.max_transition_source_bytes == 0
            })
        {
            self.baseline = None;
        }
        self.semantic.set_limits(limits.semantic);
        self.tokens.set_limits(limits.tokens);
        self.syntax.set_limits(limits.syntax);
        self.constants.set_limits(limits.constants);
        self.constants
            .set_module_validation_limits(limits.constant_validation);
        self.limits = limits;
    }

    pub fn stats(&self) -> IncrementalStats {
        IncrementalStats {
            semantic: self.semantic.stats(),
            tokens: self.tokens.stats(),
            syntax: self.syntax.stats(),
            constants: self.constants.stats(),
            constant_validation: self.constants.module_validation_stats(),
            transition_source_bytes: self.baseline.as_ref().map_or(0, |b| b.source_bytes),
            successful_requests: self.successful_requests,
            failed_requests: self.failed_requests,
        }
    }

    /// Explicitly discard all retained outputs and the transition baseline.
    /// Lifetime counters remain cumulative, and previously returned Arcs are
    /// neither revoked nor securely erased.
    pub fn clear(&mut self) {
        self.semantic.clear();
        self.tokens.clear();
        self.syntax.clear();
        self.constants.clear();
        self.baseline = None;
    }

    /// Drop cache-owned references to a trusted loader-resolved identity.
    /// An explicit eviction also discards a comparison baseline containing
    /// the identity. Other semantic/front-end entries are left untouched.
    pub fn evict_identity(&mut self, identity: &str) -> IncrementalEvictions {
        let discarded_transition_baseline = self
            .baseline
            .as_ref()
            .is_some_and(|b| b.snapshot.id_for(identity).is_some());
        if discarded_transition_baseline {
            self.baseline = None;
        }
        let validation_before = self.validation_entries();
        let constants = self.constants.evict_identity(identity);
        IncrementalEvictions {
            semantic: self.semantic.evict_identity(identity),
            tokens: self.tokens.evict_identity(identity),
            syntax: self.syntax.evict_identity(identity),
            constants,
            constant_validation: validation_before - self.validation_entries(),
            discarded_transition_baseline,
        }
    }

    /// Plan caller-reported edits against the last retained successful graph.
    /// None means no usable baseline; it is not a proof of no impact.
    pub fn plan_edits(
        &self,
        changed: &[&str],
    ) -> Result<Option<IncrementalEditPlan>, InvalidationError> {
        let Some(baseline) = &self.baseline else {
            return Ok(None);
        };
        let impact = baseline.snapshot.plan_edits(changed)?;
        let rebuild_order = baseline.snapshot.dependency_order(&impact.affected)?;
        Ok(Some(IncrementalEditPlan {
            impact,
            rebuild_order,
        }))
    }

    fn validation_entries(&self) -> usize {
        self.constants
            .module_validation_stats()
            .map_or(0, |s| s.entries)
    }

    /// Apply a caller-reported edit batch to every retention tier.
    ///
    /// The dependency closure and rebuild order are preflighted in full
    /// before mutation. Known edits discard semantic results containing
    /// affected importers, and source-local token, AST and constant receipts
    /// for directly edited identities. Unedited dependent folded values still
    /// have to resolve and match their current reference values on reuse.
    /// Unknown identities clear all cache tiers conservatively. Without a
    /// baseline, None is returned without mutation: callers may use clear
    /// explicitly instead. The prior baseline is intentionally retained for
    /// the next exact graph comparison.
    pub fn purge_edits(
        &mut self,
        changed: &[&str],
    ) -> Result<Option<IncrementalPlannedPurge>, InvalidationError> {
        let Some(plan) = self.plan_edits(changed)? else {
            return Ok(None);
        };
        let baseline = self
            .baseline
            .as_ref()
            .ok_or(InvalidationError::InvalidGraph)?;
        // The existing three-tier purge does its own complete preflight
        // before the first mutation. Nothing in the constant tier is
        // touched if that preflight fails.
        let report = super::purge_reported_edits(
            &baseline.snapshot,
            changed,
            &mut self.semantic,
            &mut self.tokens,
            &mut self.syntax,
        )?;
        let before = self.constants.stats().entries;
        let validation_before = self.validation_entries();
        if report.impact.unknown_identity {
            self.constants.clear();
        } else {
            // No new identity map or unbounded deduplication buffer is
            // needed: repeated evictions are idempotent, and changed has
            // already passed the edit-count and identity-byte limits.
            for identity in changed {
                self.constants.evict_identity(identity);
            }
        }
        Ok(Some(IncrementalPlannedPurge {
            plan,
            removed: IncrementalEvictions {
                semantic: report.removed.semantic_entries,
                tokens: report.removed.token_entries,
                syntax: report.removed.syntax_entries,
                constants: before - self.constants.stats().entries,
                constant_validation: validation_before - self.validation_entries(),
                discarded_transition_baseline: false,
            },
        }))
    }

    /// Run a fresh trusted compile, using the revisions read together with
    /// the bytes rather than a positional revision list assembled from a prior
    /// graph. This naturally handles changed discovery order, additions and
    /// deletions. None is preserved in the output for unversioned sources.
    ///
    /// On every failure, return the current diagnostic/error; no previous
    /// success can masquerade as the requested compilation. Earlier verified
    /// cache entries remain eligible only after future exact validation.
    pub fn compile(
        &mut self,
        entry: &str,
        loader: &dyn SourceLoader,
        options: IncrementalCompileOptions,
    ) -> Result<IncrementalProgram, IncrementalCompileError> {
        let result = self.compile_inner(entry, loader, options);
        if result.is_ok() {
            self.successful_requests = self.successful_requests.saturating_add(1);
        } else {
            self.failed_requests = self.failed_requests.saturating_add(1);
        }
        result
    }

    fn compile_inner(
        &mut self,
        entry: &str,
        loader: &dyn SourceLoader,
        options: IncrementalCompileOptions,
    ) -> Result<IncrementalProgram, IncrementalCompileError> {
        let graph = load_with_frontend_caches(
            entry,
            loader,
            options.module_limits,
            &mut self.tokens,
            &mut self.syntax,
        )
        .map_err(CachedCompileError::from)?;

        let mut revisions = Vec::new();
        let mut semantic_revisions = Vec::new();
        revisions
            .try_reserve_exact(graph.file_count())
            .map_err(|_| IncrementalCompileError::RevisionAllocation)?;
        semantic_revisions
            .try_reserve_exact(graph.file_count())
            .map_err(|_| IncrementalCompileError::RevisionAllocation)?;
        for (source, module) in graph.modules.iter().enumerate() {
            if options.require_loaded_revisions && module.revision.is_none() {
                return Err(IncrementalCompileError::MissingLoadedRevision {
                    source,
                    identity: module.identity.clone(),
                });
            }
            revisions.push(module.revision);
            // CompilationCache additionally keys on exact loader revision
            // presence, so its numeric compatibility zero cannot alias Some(0).
            semantic_revisions.push(module.revision.unwrap_or(0));
        }

        let compiled = self.semantic.compile_graph_with_constants(
            graph,
            options.module_limits,
            options.constant_limits,
            options.type_limits,
            &semantic_revisions,
            Some(&mut self.constants),
        )?;

        let transition = self.advance_baseline(entry, options, &compiled.program, &revisions);
        Ok(IncrementalProgram {
            program: compiled.program,
            status: compiled.status,
            revisions,
            transition,
        })
    }

    fn advance_baseline(
        &mut self,
        entry: &str,
        options: IncrementalCompileOptions,
        program: &ModuleProgram,
        revisions: &[Option<u64>],
    ) -> IncrementalTransition {
        let source_bytes = program.sources().retained_bytes();
        let old = self.baseline.take();
        if self.limits.max_transition_source_bytes == 0
            || source_bytes > self.limits.max_transition_source_bytes
        {
            return IncrementalTransition::Unavailable(TransitionUnavailable::SourceBudget);
        }
        let snapshot = match InvalidationSnapshot::new(program, self.limits.invalidation) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                return IncrementalTransition::Unavailable(TransitionUnavailable::Metadata(error));
            }
        };
        let transition = match old {
            None if self.successful_requests == 0 => IncrementalTransition::FirstSuccess,
            None => IncrementalTransition::Unavailable(
                TransitionUnavailable::PreviousBaselineUnavailable,
            ),
            Some(old) if old.options != options || old.entry != entry => {
                IncrementalTransition::ContextChanged
            }
            Some(old) => {
                match old
                    .snapshot
                    .compare_with_revisions(&snapshot, &old.revisions, revisions)
                {
                    Ok(impact) => match snapshot.dependency_order(&impact.affected_new) {
                        Ok(rebuild_order) => IncrementalTransition::Compared {
                            impact: Box::new(impact),
                            rebuild_order,
                        },
                        Err(error) => IncrementalTransition::Unavailable(
                            TransitionUnavailable::Metadata(error),
                        ),
                    },
                    Err(error) => {
                        IncrementalTransition::Unavailable(TransitionUnavailable::Metadata(error))
                    }
                }
            }
        };
        self.baseline = Some(Baseline {
            snapshot,
            revisions: revisions.to_vec(),
            entry: entry.to_owned(),
            options,
            source_bytes,
        });
        transition
    }
}
