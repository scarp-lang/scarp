# Incremental compilation sessions (development API)

The compiler exposes opt-in incremental reuse through
`scarp::modules::cache::incremental::IncrementalCompiler`. This is a
caller-owned session, not a change to the default CLI, not a persistent cache,
and not incremental semantic linking. It integrates the existing trusted
loader, source-relative token and AST caches, constant evaluation and
module-validation receipts, and exact whole-graph semantic compilation.

## Compilation contract

Every request discovers and validates the current import graph using the
ordinary source loader. A syntax hit still checks the actual original source
bytes and rebinds source-relative spans to the fresh graph. A semantic hit
requires the same compilation work budgets, entry, resolved module order,
source bytes, source display labels, diagnostic qualifiers, resolved import
targets and source revisions. A miss runs the ordinary linker and type
checker; individual constants can reuse exact, currently validated inputs
under their independent work limits.

The session reads revisions atomically from the loader, in current discovery
order, so a host cannot accidentally reuse a positional revision array from
the previous graph. An unversioned loader is supported by exact byte checks.
A missing revision is not the same as a loaded revision of zero; both are
preserved in the result and semantic key. Set `require_loaded_revisions` for
an editor-like loader that must provide a version for every source.

A compilation failure returns the current compiler diagnostic, not the
previous result. Earlier validated cache entries remain subject to all
normal exact matching checks, and a subsequent successful request compares
against the last retained **successful** graph. As with the underlying
loader, the host must keep the workspace view stable during graph discovery.
The session does not make concurrent filesystem mutations atomic.

## Example

```rust
use scarp::modules::{
    cache::incremental::{IncrementalCompiler, IncrementalCompileOptions, IncrementalTransition},
    MemorySourceLoader,
};

let mut loader = MemorySourceLoader::new();
loader.set_document("main.srp", r#"import "lib.srp" as l; print(l.value);"#, 1)?;
loader.set_document("lib.srp", "pub bind value=1;", 2)?;

let mut session = IncrementalCompiler::default();
let options = IncrementalCompileOptions {
    require_loaded_revisions: true,
    ..Default::default()
};
let first = session.compile("main.srp", &loader, options)?;
assert_eq!(first.transition, IncrementalTransition::FirstSuccess);

loader.set_document("lib.srp", "pub bind value=2;", 3)?;
let plan = session.plan_edits(&["lib.srp"])?.expect("retained baseline");
assert_eq!(plan.rebuild_order, vec![1, 0]); // dependency first in the OLD graph

let next = session.compile("main.srp", &loader, options)?;
match next.transition {
    IncrementalTransition::Compared { impact, rebuild_order } => {
        assert_eq!(impact.affected_new, vec![0, 1]);
        assert_eq!(rebuild_order, vec![1, 0]); // NEW graph IDs
    }
    _ => panic!("expected an exact transition comparison"),
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

The `CompilationCache::compile_with_all_caches` entry point is also available
for embedders who prefer owning token, syntax and constant caches themselves
and supplying a numeric revision array for the current discovered graph.

## Dependency impact and retention

The revision-aware transition comparison matches canonical loader identities
rather than source IDs. It separately reports changed source metadata and
changed loaded revisions, then computes the reverse dependency closure of
both. Revision-only changes cannot silently appear as unchanged source
coordinates. Both old and new vectors are in their respective graph orders.

The rebuild order is dependencies-before-importers within the selected closure,
with smallest discovery ID breaking ready-source ties. Duplicate imports and
selected IDs are deduplicated. An old planning order is not a schedule for an
unseen new graph: new or removed modules require normal discovery.

`plan_edits` preflights an entire list of reported loader identities, including
duplicate and unknown entries, before returning impact. `purge_edits`
additionally removes cache-owned retention across the independent tiers.
Known edits remove whole-graph semantic results containing affected importers,
and exact directly edited source-local token, syntax, folded constant and
validation receipts. Unedited dependent folded values still have to resolve
and match their current reference values. Unknown identities conservatively
clear all reuse tiers. Invalid edit batches cause no retention changes.
A missing baseline yields None rather than an apparently empty success.
Explicit purge does not certify that the next graph is valid.

`purge_edits` retains the old comparison baseline so the next successful
compile can report the actual transition. `evict_identity` instead discards
that baseline if it contains the identity. `clear` discards all retained
entries and the baseline while retaining lifetime counters. These APIs remove
only session-owned references, not previously returned immutable Arcs or
securely erased memory.

## Work and memory limits

`IncrementalCacheLimits` independently bounds semantic graph retention,
token payloads, syntax trees, folded constant values, module-validation
receipts, and optional invalidation metadata. The retained transition
source-map reference has its own logical source-byte charge so disabling
semantic retention cannot implicitly leave unlimited comparison metadata.
Counts and logical source bytes are not allocator or process heap
measurements. `set_limits` applies smaller retention quotas immediately;
incompatible metadata limits discard the comparison baseline.

Optional comparison failure is distinct from compiler failure. A valid
compilation with an over-budget transition baseline returns a valid program
and `IncrementalTransition::Unavailable`, not a false empty impact.
Compilation work option or entry spelling changes yield `ContextChanged`
instead of an equivalence assertion.

`stats` reports the individual cache counters, transition baseline charge
and success/failure totals. A successful semantic cache hit may bypass
constant evaluation entirely, and a syntax cache hit may bypass token
lexing; counters do not imply every tier is consulted on every hit.

## Verification and performance scope

The integration suite compares cold and incremental output, compiler
diagnostics and module inspection metadata across revisions, changed bytes
with unchanged revision, dependency reorder/addition/removal, failures,
unicode coordinates, invalidation limits and retention operations. The
dependency-order test checks all 64 forward-edge graphs on four nodes with
an independent reachability oracle.

The compiler benchmark contains correctness-checked complete-session
workloads; report timings together with host, build profile and iteration
count rather than claiming a universal compiler speedup. In particular,
a source edit still requires the linker to rebuild semantic state. No
cross-platform performance claim or persistent cache format is introduced.
