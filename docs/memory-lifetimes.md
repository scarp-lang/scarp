# Scarp Lifetime — automatic memory management

**Status:** Scarp has a compiler-guided scope-retirement implementation and
Rust-managed immutable shared storage. **Lifetime** names this architecture;
it is not yet a complete general-purpose memory manager, a tracing collector,
or a guarantee about process resident memory. This document distinguishes the
current interpreter from planned native, concurrent, and AI runtimes.

Since alpha.4, Scarp includes compiler-planned retirement of frame slots when
their lexical scopes end. Programmers continue to use ordinary `bind`, `var`,
blocks, calls, returns and loop control; no deallocation syntax is needed.

The resolver assigns a unique slot per declaration and emits internal `Retire`
operations at block exits. `break` and `continue` carry the slots of every scope
they exit, preserving outer bindings and the repeat state needed by the next
iteration. On development branches with repeat-exit retirement, a normal
counted-loop exit or a `break` also retires the saved count and index.
Retirement drops
a slot's immutable value by replacing it with the internal unit marker. It is
bookkeeping excluded from source statement counts and existing work charges.

Function completion retires locals even after an early return. Parameters and
the result remain available until all `ensures` checks finish. Default arguments
run in order and may read earlier parameters. Recursive invocations have isolated
frames. Eligible terminal self-calls replace their invocation state only after
outgoing arguments have been evaluated; defaults, preconditions and budgets
apply again to the next invocation. Postconditions prevent this optimization.
After the call passes its resource checks, the evaluator moves its completed
argument suffix directly into the callee's parameter slots. It needs no
separate argument buffer and leaves any earlier expression values in the
caller. During a terminal transfer outgoing values keep their ownership
while the old bindings are cleared, including when the values share storage.

The interpreter can also reuse one completed ordinary function frame's
buffers within an execution. It removes values, supplied-argument flags and
expression state before retaining the buffers. Each retained buffer has a
capacity of at most 128 items, and a later call uses it only if its frame
fits. Returned values keep their own references. Calls still spend the same
work and quota and count the same active slots. Retained buffer capacity is
separate from active frame slots and process resident memory.

An eligible terminal self-call reuses the active frame's evaluator buffers
after clearing all temporary values. Those buffers are released with the
frame, or individually discarded if their capacity exceeds the spare limit
when the frame finishes an ordinary invocation.

Clones, returned values, immutable vector windows, tiles and queued output events
retain their own references to shared backing storage. Retiring a source slot
does not change those values. Shared storage is released when its final holder
is dropped. A small window can retain a much larger original buffer.
A single-argument output statement can move its completed, charged value
directly into the event queue instead of retaining a temporary argument
buffer. Multi-argument statements still keep their partial values private
until the last argument completes.

## Last-use retirement

The resolver computes which heap-backed bindings can still be read at each
point in an interpreter frame. It plans retirement separately for each
outgoing edge of a branch, match or loop. A value used on only one branch can
be released when execution takes the other branch. Pattern bindings become
available on the matching edge, and a loop preserves values used in a later
iteration.

The interpreter applies the plan when it reaches the next resolved operation
after finishing the previous operation and any pending output. Calls and
expression evaluation keep their temporaries until that point. The function
body can release an unused parameter after defaults and preconditions finish.
When the bounded retirement plan has room for a precondition schedule, a
parameter that neither the body nor ensures can read may be retired sooner:
after all defaults finish if no needs reads it, or after its last successful
needs completes. A suspended call keeps the clause's inputs until it returns,
and other aliases retain their own storage handles.
Defaults themselves can also retire a dead owned parameter before a later
default runs. That parameter's own default must have completed (or been
skipped), and no remaining default, precondition, body operation or
postcondition may read the binding. A nested default must return before
any of its inputs can be retired; aliases stored in other bindings survive.
After evaluating a return value, the interpreter clears frame-owned
parameters that no postcondition can read, even on the lexical fallback
path. The result keeps its own handle if it aliases a cleared parameter.
Parameters read by multiple postconditions stay live through their final
possible read. The interpreter releases the frame's handle only after that
condition succeeds, even if it suspended for a nested call. Returned values
and output snapshots keep their references when a frame releases its own.

Analysis and retained plan size have per-compilation bounds. A frame that
exceeds them uses lexical retirement, which is also the schedule used by native
targets. Once all ordinary frame plans are selected, a dense interval of
retirement edges may use a bounded per-instruction directory to accelerate
dispatch. Sparse plans and plans without enough leftover budget still use the
original lookup; the directory itself does not select different values to
retire. Path-sensitive retirement preserves the frame's slot count and
all existing execution and payload charges. Regression tests observe storage
release during a nested call and check output, diagnostics and execution
charges across budget boundaries.

## Verification and limits

Unit-test builds automatically audit resolver plans using a reachable-control-flow
worklist. Incoming initialized-slot sets join by intersection. Reads, updates,
repeat state, stores, retirement indices and jump targets are checked. Defaults
are checked in order, postconditions have a dedicated initialized result slot,
and parameters must survive all function-completion paths. Negative tests corrupt
valid plans to exercise stale reads, invalid slots/targets, branches, loops,
default/result dependencies and premature parameter retirement.

The checker is test-only development tooling, not a runtime tracing collector or
a proof covering arbitrary future language features. Current reasoning relies on
the absence of addressable references, closures, cycles and asynchronous escapes.
Rust's safe types and immutable `Arc` backing still provide the host storage
implementation. Fixed frame-slot arrays remain allocated for a frame's lifetime.

`max_live_slots` counts allocated frame slots rather than occupied values.
`max_vector_bytes` counts cumulative newly materialized element payload; retirement
does not refund it. `max_capture_bytes` counts logical output snapshots even if
their backing buffers are shared. Work limits count logical execution. None of
these alone or together measures total process RSS or every parser/host allocation.

See [proposal 0019](proposals/0019-scope-retirement-ledger.md),
[architecture](architecture.md), and [the numerical budget contract](budgets.md).


## Shared values and predictable reclamation

Source-level bindings are values, not exposed addresses. `bind` snapshots
and `var` reassignment preserve existing aliases: strings share immutable
`Arc<str>` storage; numerical vectors/tiles share `Arc<Vec<_>>` and
visible ranges; tuples, arrays, lists, maps, records, and variants share
immutable composite allocations. Returning a value or placing it in an
immutable composite can extend its storage lifetime beyond its original
binding's lexical scope. Destructuring produces independent value handles
where the currently implemented type rules allow it. When visiting a nested
pattern, the interpreter borrows the source with a small local cursor stack.
Common shallow patterns need no cursor heap allocation; deeper patterns can
spill the excess without changing binding order or payload/work charges.

On normal scope exits, returns, breaks and continues, resolved retirement
operations drop the corresponding frame-slot handles. Rust's reference-counted
payloads are released at their final strong-reference drop. The machine does
not scan arbitrary object graphs; the supported immutable source values do
not expose mutable references or user-constructed cycles.

Array and list reversal or swap may reorder an evaluator-owned temporary
in place only when its immutable backing has no other owners. Shared values
still produce a copied snapshot. Both paths spend the same logical snapshot
bytes and work; existing aliases and captured output cannot observe mutation.
A single-element array or list replacement can likewise reuse a unique
backing. Its cached display work, capture size and UTF-8 count are adjusted
for the replaced value; if a saturated total cannot be adjusted exactly,
the interpreter reconstructs a snapshot instead.
Indexed mutable array assignments and primitive tuple-slot replacements can
reuse unique backing under the same snapshot accounting. Tuple members with
composite type metadata still use full reconstruction.
Functional record updates can likewise edit unique temporary backing after
charging the full logical record snapshot. The evaluator still constructs a
separate snapshot whenever another handle retains the input.

**Lifetime alpha.18 source candidate:** an empty numerical window is detached
from its source buffer and uses a canonical immutable empty allocation.
This applies to finite and integer vectors, nested windows, and zero-cell
tiles formed from those empty views. No numerical elements are copied.
A **nonempty** window remains a zero-copy shared view and may keep a much
larger source allocation live after the original binding is retired. Window
offset and length validation is unchanged. Empty constructors also reuse
their type-specific empty allocation.

Tensor source values share their finite vector backing across reshapes and
slices. A tensor graph releases each primal and adjoint handle after its
last reverse use and clears both tapes on return or failure. Frames reuse
empty tape buffers across selected calls. The spare-frame pool caps retained
tape capacity at 128 entries per buffer. Every selected graph charges the
same logical tape sizes, including when the host can reuse an allocation.

For native heap-backed values, a future escape analysis should begin with
resolved value origins and trace them through local assignments, projections,
returns, outputs and call arguments. A return, output, unresolved effect or
call without a proven borrowing contract marks the corresponding origin
as escaping. At joins, union the possible origins. Begin with frame-owned
storage for proven local origins and keep shared immutable backing for
the escaping class. Emit checked ownership and retirement events in the
verified IR before introducing native heap allocation. The current native
backend uses inline aggregate lanes and supplies a scalar process boundary.

There is no guarantee that the host allocator immediately returns released
physical pages to the operating system. String formatting, output capture,
expression stacks, compilation data, and native host allocations can retain
other memory independently. Cumulative payload budgets charge new numerical
materializations; empty views and clones do not refund or recharge those
budgets. `max_live_slots` measures reserved frame slots, not occupied bytes.

## How Lifetime compares

- **Rust ownership:** Rust exposes ownership and borrowing rules in its source
  language; ordinary Scarp programs use no borrow annotations, lifetime
  parameters, or explicit release commands. Rust still implements the
  interpreter's internal storage safety.
- **Python garbage collection:** Python implementations can use reference
  counting and/or cycle collection; Scarp's current supported values use
  lexical slot retirement plus immutable reference-counted storage. Scarp
  does **not** currently implement collection of cycles.
- **Manual allocation:** Scarp source offers no `free` command for ordinary
  values. Dropping a binding handle cannot invalidate another retained alias.

## Architecture constraints before future features

Closures and escaping references require an explicit capture/escape policy
before introduction. Cyclic user graphs must either be rejected or use a
reviewed collector or cycle-breaking representation. Concurrency and
asynchronous execution will need thread-safe atomic retention semantics,
task-cancellation cleanup, and verified cross-task handoff. Native code and
FFI require explicit ownership contracts across ABI boundaries; a safe
interpreter does not automatically make external pointers safe. Large AI
tensors will need checked view retention, buffer lifetime coordination,
and separate live/peak allocation diagnostics. **These are design
requirements, not currently shipped features.**

## Verification

The `value::lifetime_storage_tests` unit tests use `Arc::downgrade` to
show that empty views do not keep an original buffer alive, while nonempty
views and composite aliases do until their final holder is dropped.
`tests/lifetime_windows.rs` checks Scarp-level behavior and cumulative
numerical quotas. `cargo bench --bench lifetime -- --quick` prints median
time per operation for empty and nonempty views, constructors, and clones.
Run `sh scripts/benchmarks/compare-lifetime.sh BASE_COMMIT` with a
complete Git history to check out the pinned baseline in a temporary worktree,
copy the **same** benchmark source to both revisions, and print a comparison
on the same machine and toolchain. Lifetime feature pull requests named
`feature/lifetime-*` also run this comparison in Linux CI. Comparisons are
indicative short samples, not a promise about RSS or a speedup. The weak
reference checks demonstrate buffer release, **not** total RSS measurement.

### Alpha.20 scalar object functions

The experimental ELF64 function subset gives each activation one bounded
stack frame. Argument slots start initialized. The IR checks both sides of
conditionals and rejects a local read after retirement or before its first
write. Locals and temporaries contain only immediate scalar values. Successful
returns and arithmetic failures share the stack-restoring epilogue. Native
heap values and ownership transfer are future extensions.

### Alpha.2 native direct calls

The native call verifier computes the maximum number of active frames and
their combined stack footprint before emitting an object. Each integer
call receives initialized argument slots. Values live across a call keep
their stack slots, and both success and failure restore the active frames.
The [bounded-entry command](native-object-output.md) checks the caller's
stack budget against that footprint.

### Interpreter terminal self-calls

On a terminal self-call the binding and supplied-argument buffers keep their
fixed frame shape. The evaluator retires its value stack and task stack
individually. A stack with capacity above 128 entries drops its backing
allocation at the transfer, so a wide expression early in the recursion cannot
hold that allocation through later, smaller calls.

In the bounded ELF64 backend, aggregate locals containing integer or Boolean
values live in verified stack lanes. Their components cannot escape through
the integer-only call signature. Replacing a mutable binding copies the
completed value into its own frame lanes, preserving earlier immutable
aliases. Expression temporaries use the existing liveness-based stack and
register planner. Scope retirement ends reads of the local's lanes.

### UEFI stack storage

The UEFI backend uses backward liveness over the verified control-flow graph
to assign physical stack lanes. It uses the union of possible successor
reads at branches and iterates across loop back edges to a fixed point.
Writes interfere with any value that must survive them, including when the
write's own result is unused. An array, tuple or record keeps contiguous
lanes, and live snapshots keep independent storage. Once the last possible
read of a value has passed, another logical local can reuse the lanes.

Console literals live in a read-only image section for the application's
lifetime. The stack planner includes the firmware entry bridge and outgoing
console arguments in the generated frame bound. See [the UEFI target
contract](native-uefi.md).

After a successful UEFI kernel handoff, generated Scarp frames use a
dedicated stack. The image retains a separate read-only view of the firmware
memory map and an aligned writable page for checked atomics. Raw effects
take offsets into that page, so the bounds and alignment checks protect the
stack, map and exception table. See the [kernel contract](native-uefi-kernel.md).
