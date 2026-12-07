# Compiler-owned ELF64 object writer

The experimental `native_object::emit_elf64_integer_kernel` Rust API first
shipped in alpha.4 for one integer binding. Alpha.5 added dependent integer
bindings. The API emits an object for a single kernel with an experimental ABI.
The Scarp CLI runs programs through the interpreter.
The compiler parses and resolves the *real* Scarp source, runs the existing
native scalar preflight, lowers and independently verifies its private scalar
statement and expression IR, then encodes a **freestanding x86-64 ELF64 ET_REL
relocatable object** using only safe Rust. No C compiler, linker or network
request is performed during production emission.

The separate [value layout planner](native-value-layout.md) describes
experimental target value shapes for future aggregate lowering.

## Exact accepted source

The bitwise kernel accepts a bounded linear sequence of immutable integer
`bind` declarations, where initializers use integer literals, groups, references to
earlier initialized integer bindings, bitwise NOT (`~`), AND (`&`),
OR (`|`) or XOR (`^`):

```scarp
bind input = 42;
bind mask = 15;
bind result = (input & mask) ^ (~0 & 8);
```

The kernel returns the **last binding's value** (2 above). Binding loads are
resolved through the verified scalar IR, not source-variable name lookup in the
encoder. A separate contiguous region of 8-byte stack slots stores each
binding; another region holds reusable per-expression temporaries. The
private dataflow verifier proves every native load has been initialized.

Other statements, including checked arithmetic, shifts, loops, branches,
functions, calls, output, updates, floats and modules, remain rejected with
E0049 before any object bytes are returned. This is intentionally stricter
than the existing full private scalar IR and C11 emitter.

The generated symbol `scarp_scalar_kernel` has the **experimental** SysV AMD64
`extern "C" fn() -> i64` calling convention. It returns the last initializer value (2 in the example). This is a *kernel result ABI*, not the side effects
or stdout behavior of executing the original Scarp file.

The emitted object has deterministic sections: null, `.text`, `.symtab`,
`.strtab`, `.shstrtab`, and an empty `.note.GNU-stack`.
Its only non-null symbol is the global function in `.text`; it has **no
external references and therefore no relocations**. Full relocations,
host output callbacks and checked runtime-error ABI remain future work.
Binding slots and reusable expression temporaries are 8-byte stack cells owned
by the callee. Only caller-scratch RAX and RCX are modified, and no external
function calls occur. No native work-budget or runtime-error ABI is claimed.

## Rust host example

```rust
let object = scarp::native_object::emit_elf64_integer_kernel(
    "bind input = 42; bind mask = 15; bind result = (input & mask) ^ (~0 & 8);",
)?;
// Keep ownership of the returned byte buffer. Use OpenOptions::create_new(true)
// if writing it to a file, so existing paths cannot be overwritten.
# Ok::<(), scarp::diagnostics::Diagnostic>(())
```

The returned byte buffer has no filesystem side effects. Hosts may explicitly
save the object under a *new* path and link it with their own test harnesses.
The target is always ELF64 x86-64 even when encoding on Windows or macOS; the
CLI supports an explicit experimental object target.

## Resource and correctness limits

The input must pass the existing preflight: at most 256 scalar slots, 4096
resolved statements, 1024 nodes per expression and 16,384 total nodes.
The accepted binding-only sequence is stricter than general programs.
The encoder checks actual machine-code growth against 200,000 bytes and caps
the complete ELF object at 262,144 bytes. The development writer plans aligned,
nonoverlapping file regions before reserving the output buffer. The section
headers use the same ranges as the payload writer. The writer also validates
the string table for its single exported symbol before allocating the object.
The alpha.16 candidate probes every full 4 KiB stack page crossed while
allocating a large frame. Both return paths restore the complete frame.
No source path, timestamp, username, environment variable, or build identity
is embedded in output. Unsupported input yields no object or partial file.

## Experimental checked integer kernel

`native_object::emit_elf64_checked_integer_kernel` emits a separate kernel
for the same linear binding subset and adds checked signed `+`, `-`, `*`,
unary `-`, division `/`, and remainder `%`. Its distinct symbol is
`scarp_checked_scalar_kernel`. The existing bitwise-only API and symbol retain
their original signatures.

The checked symbol uses the SysV AMD64 calling convention and takes no
arguments. Its return value has this C layout:

```c
#include <stdint.h>
struct scarp_checked_result {
    int64_t value;
    uint32_t status;
    uint32_t span_id;
};
extern struct scarp_checked_result scarp_checked_scalar_kernel(void);
```

Status zero returns the last binding value and a zero span ID.

| Status | Rust constant | Meaning |
| --- | --- | --- |
| 1 | `CHECKED_KERNEL_INTEGER_OVERFLOW` | Signed overflow, including `i64::MIN / -1` and `i64::MIN % -1` |
| 2 | `CHECKED_KERNEL_DIVISION_BY_ZERO` | Zero divisor in division or remainder |
| 3 | `CHECKED_KERNEL_INVALID_SHIFT` | Shift count outside 0 through 63, available in alpha.15 |

Division truncates toward zero and nonzero remainder takes the sign of the
dividend. Alpha.15 checks the full shift count before executing `<<`, `>>` or
`>>>`. Left shift discards bits past the 64-bit width, arithmetic right shift
extends the sign bit, and logical right shift fills with zeros.

```scarp
bind bits = -8;
bind count = 2;
bind result = (bits >> count) ^ (bits >>> count);
```

Failure returns a zero value and the index of the first failing operator in
the Rust result's `failure_spans` table. The table uses half-open UTF-8 byte
offsets in the original source. A host consults it only when status is nonzero.
The checked emitter preserves interpreter operand order, so an earlier failure
terminates before a later operator can run. Both return paths restore the same
stack frame.

The checked emitter applies the same immutable-binding, preflight and object
size limits. It is an experimental Rust API for self-contained Linux x86-64
ELF64 kernels with a fixed integer expression subset.

Regression coverage validates stable identical bytes, section-table offsets,
ELF header sizes, global symbol metadata, source-subset rejection, and an
**independent Linux x86-64 C host link-and-execute comparisons**, including
multi-binding dependencies, arithmetic failures and invalid shift counts.

```sh
cargo test --locked --offline --test native_object
cargo test --locked --offline --test native_object_checked
# The Linux x86-64 suite uses a C compiler only as an independent test oracle.
# Production object emission never invokes one.
```

See [Proposal 0037](proposals/0037-compiler-owned-native-ir.md) and
[Issue #128](https://github.com/scarp-lang/scarp/issues/128).

## Experimental parameterized integer function

`native_object::emit_elf64_checked_integer_function` accepts one `pure funcra`
with zero to sixteen required `integer` parameters and an `integer` return type.
Zero-argument and seven-to-sixteen-argument functions are supported on the
development branch for the next pre-release, not in the v0.0.6-alpha.20
published ABI.
It supports scalar integer and Boolean binding storage, plain assignments,
integer compound assignments, forward `if`/`elif`/`else`, short-circuit
Boolean expressions and early returns. Source entry operations, loops, calls,
contracts, optional parameters and heap-backed values are rejected.

The new symbol is `scarp_checked_integer_function`. Declare exactly as many
`int64_t` parameters as the Scarp function has. They arrive in RDI, RSI, RDX,
RCX, R8 and R9 in order for the first six; arguments seven through sixteen
are read from caller-owned stack slots according to SysV AMD64. The callee
copies them into its own verified frame without modifying the caller's frame.
The return uses the same 16-byte result layout as the
checked zero-argument kernel. For a zero-argument function, declare the
parameter list as `(void)` in C.
For the two-argument example:

```c
#include <stdint.h>
struct scarp_result { int64_t value; uint32_t status; uint32_t span_id; };
extern struct scarp_result scarp_checked_integer_function(int64_t lane, int64_t stride);
```

The bounded frame stores parameters before arithmetic can overwrite argument
registers. Lexical retirement ends slot visibility in the verifier. The same
frame is restored on success and on checked arithmetic failure. Source spans use
UTF-8 byte offsets and each failure ID is local to the generated object.

Run the [Rust object emission example](../examples/checked_elf64_function.rs)
with `cargo run --locked --example checked_elf64_function`. The
[Scarp implementation](../examples/checked_elf64_function.srp) is also runnable
through the interpreter and has a checked output fixture.

## Experimental compact function encoding

The next pre-release development branch selects smaller x86-64 instruction
forms for the checked integer-function API. Stack operands use no
displacement for offset zero, a signed 8-bit displacement when possible,
and the full 32-bit displacement otherwise. Integer immediates use a
zero-extending 32-bit move or sign-extending 32-bit move where exact;
values outside those ranges retain the 64-bit immediate.

The two original binding-only kernel encodings remain unchanged.
Function calling conventions, stack probes, branch resolution, overflow
checks and failure-span indexing are unchanged. The code-density regression
verifies 37 bytes of machine code rather than the previous 48 bytes for
`pure funcra f() -> integer { return 42; }`. This is a static size target,
not a measured runtime speedup. Independent native execution tests cover
signed and unsigned immediate boundaries.

## Experimental bounded native loops

The development-only Rust API
`native_object::emit_elf64_bounded_integer_function(source, max_work)`
emits the distinct Linux x86-64 SysV symbol
`scarp_bounded_integer_function`. It accepts the checked scalar function
subset plus while, counted repeat, break and continue, including nested loops. Required
integer parameters use the same register/stack calling convention and
the same checked result structure.

The caller selects a fixed unsigned 32-bit native IR work allowance when
emitting the object. It is initialized anew on each invocation, not shared
between calls. Every visited non-retirement statement and each executed
expression Work event consumes one unit. A zero balance rejects the next
charged event before its work, returning value zero, status 4, and the
index of that event's UTF-8 source span. Unselected short-circuit branches
consume no expression events. This native metric is distinct from interpreter
execution accounting and does not claim wall-clock or process-memory limits.

Bounded scalar bodies also accept message-free `assert(condition);`.
The condition must be Boolean and is evaluated only when reached. False
returns status 15 and the UTF-8 byte span of the assertion statement;
an error while evaluating the condition retains its own status and span.
Custom assertion messages and assertions in the unbounded checked mode
remain outside the native subset. See [the assertion fixture](../examples/native_assertions.srp).

Bounded scalar functions support `match on integer_expression` with up to
32 distinct integer literal cases and a final `case _`. The subject is
evaluated once, and each attempted literal costs one native work unit at
the match span before the first matching arm runs. Text and variant
matching remain outside this native subset.
See [the native integer match fixture](../examples/native_integer_literal_match.srp).

Backward statement edges are accepted only in the bounded mode. The
existing verifier checks definite slot initialization and retirement at
control-flow joins and rejects reachable fallthrough. Expression branches,
arithmetic failure branches and unmetered function branches retain the
forward-only rule. Calls, default arguments, contracts,
heap-backed values, and general CLI native compilation remain unsupported.

```rust
let source = "pure funcra sum(n: integer) -> integer {
    var i = n;
    var total = 0;
    while i > 0 { total += i; i -= 1; }
    return total;
}";
let artifact = scarp::native_object::emit_elf64_bounded_integer_function(
    source, 1000,
)?;
assert!(!artifact.object.is_empty());
# Ok::<(), scarp::diagnostics::Diagnostic>(())
```

The public alpha.20 release does not include this API. A C host must use the
exact arity and symbol documented above. Tests link and execute emitted ELF
objects on Linux x86-64 using an independent C compiler.

### Counted native repeat

The bounded API also accepts `repeat count as index { ... }`. It evaluates
the count once before entering the loop, snapshots it in a compiler-owned
integer slot, initializes the index to zero, and checks the signed index
against the saved count before each iteration. Updating a source variable
used to compute the count does not change the saved bound. Zero skips the
body. Negative counts return status 5
(`CHECKED_KERNEL_REPEAT_COUNT`) with the repeat initialization source span.
Index progression is checked for integer overflow. Break and an exhausted
guard share an uncharged exit that retires the saved count and index.
Continue reaches the checked advancement with both slots still initialized.

The native work allowance applies to initialization, guard, index advancement
and body operations. Huge positive counts do not bypass the allowance.
The unmetered integer-function API still rejects loops.

```scarp
pure funcra triangular(n: integer) -> integer {
    var total = 0;
    repeat n as i {
        total += i + 1;
    }
    return total;
}
```

The native host regression suite compares zero, one and multiple iterations,
nested loops, early returns, break/continue, count snapshots and negative-count
diagnostics against interpreter execution; it also tests exhaustion before
negative-count evaluation and with a maximum signed 64-bit iteration count.
The [mixed loop example](../examples/native_bounded_loops.srp) nests
both forms and runs with `scarp exec examples/native_bounded_loops.srp`.
Pass its function definition alone to the native API.

## Constant expressions and temporary lifetime reuse

The three native function modes fold integer and Boolean operations when all
operands are known and the checked result succeeds. At an expression branch
join, a known value must agree across both paths. The compiler removes unused
literal and copy instructions, then verifies the rewritten expression before
planning its stack slots.

Runtime work charges still occur in source order on the selected path.
Operations that would fail retain their original diagnostic status and byte
span. Match native failure span IDs to the metadata for the object that
produced them.

PR #366 adds deterministic stack layouts for checked and bounded function
expressions. Straight-line expressions use first/last-access intervals.
For short-circuit expressions, the allocator walks forward-only control flow in
reverse, combines live values from both successors, and gives conflicting
temporaries different stack slots. A store preserves all other live values,
and the root remains live through the final load on every path. Simultaneous
operands and destinations remain distinct.

Each plan is computed once per expression and used both to size the frame and
to encode stack accesses.

A regression with 200 successive additions and a second regression with a
200-branch short-circuit chain each verify a 40-byte aligned frame. Both
fixtures use three temporary slots and one parameter slot. Independent host
execution compares values, overflow and short-circuited division with the
interpreter, including exact failure spans.

## Native literal string matching

Standalone Linux x86-64 and Windows x64 entry bodies can use
`match on` with a string literal, or a lazy conditional whose results are
string literals. For example:

```scarp
pure funcra main() -> integer {
    match on (if true { "ready" } else { "" }) {
        case "" { return 2; }
        case "ready" { return 0; }
        case _ { return 1; }
    }
}
```

Cases compare exact UTF-8 content, including empty strings and embedded NUL.
No Unicode normalization, substring matching, or case folding is performed.
The subject is evaluated once, and only reached guards and tried cases consume
work. A tried case costs one unit plus one per started 64 bytes of its literal,
in source order, even when it misses.

The emitter uses match-local integer IDs for literals, not native text objects.
Native text-match literals count toward the 65,536-byte compilation ceiling per
body; the emitted program does not allocate those strings on a text heap.
The interpreter's separate configurable cumulative text allocation quota does
not define a native executable quota. Stored strings, dynamically produced
strings, string-typed calls and general text operations remain interpreter
features. The wildcard fallback remains required.

## Experimental scalar conditional expressions

The checked and bounded integer-function emitters also accept expression-form
`if`, `elif`, and `else` with an integer or Boolean result. Conditions run in
source order until the first true condition. Only the selected value is
evaluated. The existing resolver checks the types and effects of every arm.

```scarp
pure funcra classify(n: integer) -> integer {
    return if n < 0 { -1 } elif n == 0 { 0 } else { 1 };
}
```

The expression IR uses only forward edges. Every incoming path must initialize
the selected value before the join. The bounded emitter charges the
conditional expression, each visited guard and its decision, and the selected
result. Moves and jumps at the join add no work. Checked arithmetic failures
retain their original operator spans.

Run [the mixed conditional example](../examples/native_conditional_function.srp)
with `scarp exec examples/native_conditional_function.srp`. Pass its function
definition alone to either native function API. The C11 emitter and both
binding-only ELF64 kernels still reject conditional expressions. The function
ABI, accepted primitive types and target stay the same.

The bounded function meter subtracts one from its unsigned 32-bit allowance
and branches on borrow. Zero therefore fails at the current event, including
the first event of a zero-budget call. The subtraction and failure check use
two fewer bytes per metered event than the earlier test-and-decrement sequence.

## Experimental bounded direct calls

`native_object::emit_elf64_bounded_integer_entry(source, name, max_work)`
selects a pure function by name from an input containing only function
declarations. Each function takes zero to sixteen required integer parameters
and returns an integer. The accepted scalar bodies include counted loops
and conditional expressions. The resolver maps positional and named
arguments to parameters. Native execution evaluates all supplied argument
expressions in written order and then loads the parameter registers.

In a bounded scalar entry, a direct integer-returning call can also appear
as a statement. The return value is discarded, but argument evaluation,
checked failures, native work, and active stack frames are the same as
when the call result is used. This does not admit unit-returning, indirect,
or impure calls. See [the discarded-call fixture](../examples/native_discarded_calls.srp).

The object exports `scarp_bounded_integer_entry`. The entry uses the selected
function's arity and returns the same value/status/span structure as the
bounded single-function API. The selected entry and its reachable helper
bodies are emitted after all declarations pass verification. The helpers
are private and called at verified offsets in the same `.text` section.
The object has no external references
or relocation entries. The first six arguments use the SysV integer
registers. Each caller plans a disjoint outgoing area for arguments seven
through sixteen below its local and temporary slots. This area is part of
the checked stack limit. RSP remains aligned throughout the call and the
callee reads the extra arguments after the return address. A call returns
a checked result in RAX/RDX.

In this entry API, straight-line expressions with no calls may use R11 for
one group of nonoverlapping temporary lifetimes. Additional live values
use stack slots. Expressions with calls or control-flow joins use stack
slots for all temporaries. The allocator reserves RAX, RCX and RDX for
arithmetic and R10 for the meter. Each expression passes its result in
RAX before the next statement, so no R11 value is live at a call site.

The external entry initializes the R10 work counter. Every helper shares
that counter. Visiting a call expression and dispatching it each cost one
unit, in addition to work in the evaluated arguments and the executed
callee. Charged events use the original byte spans. A callee failure
unwinds each frame immediately and preserves the status and span ID.
The allowance is initialized again for each external invocation.

A static call graph rejects cycles. It limits the input to 32 functions
and a maximum chain of 16 active frames, with at most 64 KiB of combined
frame bytes including return addresses. It also bounds aggregate IR and
machine-code size. Host callbacks, recursive
calls, defaults, contracts, heap-backed values, and arbitrary external
symbols are outside this entry API.

Freestanding callers can use
`emit_elf64_bounded_integer_entry_with_layout(source, name, max_work, max_stack_bytes)`
to enforce their own stack budget. The budget starts below the caller's RSP
immediately before the external call. The result reports the selected
entry's arity and frame size, the maximum simultaneous frame count, and a
static upper bound on peak bytes computed over the reachable call graph.
The bound includes the entry return address and all active private frames,
including their outgoing stack arguments. Sequential calls reuse the same
space. The embedding caller provides its own argument slots and alignment
padding before the external call, along with any interrupt stack it needs.
The compiler still enforces its whole-input limits. A budget equal to the
reported bound emits the same ELF bytes as the original entry API.

Run `scarp exec examples/native_direct_calls.srp` for an interpreter
example. For native emission, use the [standalone call chain](../examples/native_bounded_entry.srp)
with the [bounded-entry object command](native-object-output.md).
This experimental entry ABI is part of the v0.0.7-alpha.2 prerelease.

## Bounded recursion in ELF64 entry objects

Rust hosts can opt into direct self and mutual recursion with
`emit_elf64_recursive_integer_entry(source, name, max_work, max_active_frames, max_stack_bytes)`.
The exported symbol and integer ABI are the same as for bounded direct calls.
Choose a frame allowance from 1 through 64, including the external entry.
The compiler computes the largest stack footprint over call paths of at most
that length, including each return address and frame's outgoing arguments.
It rejects a footprint above the caller's budget or the compiler's 64 KiB
ceiling. The bound is conservative because it includes both branches of
conditional calls.

Each external invocation initializes the shared work meter and frame allowance.
Arguments evaluate in source order before the depth check. If a call would
exceed the allowance, it returns `CHECKED_KERNEL_CALL_DEPTH` (7) with the
call's source span before allocating another frame. Checked failures unwind
through callers with the original status and span. Sequential and sibling
calls reuse their parent's depth allowance. This API counts each native frame,
including terminal self calls. Work and depth budgets are native limits.

Run `scarp exec examples/native_recursive_entry.srp` to see the Euclidean
algorithm used in the interpreter and native differential tests. Pass its
function declarations to the Rust API to emit the recursive object.

The [wide-call example](../examples/native_wide_calls.srp) exercises two
stack-passed arguments to a private helper. The independent Linux x86-64 host
tests cover every mixed register and stack arity from seven through
sixteen, reverse named mappings, repeat loops, and a failure raised by the
last stack argument across multiple frames.

`cargo bench --locked --bench native_calls` reports parser time, resolver
time, end-to-end object emission time, interpreter time, and object sizes.
Emission includes frontend work. The benchmark emits objects for both
fixtures and verifies the interpreter output while the native integration
tests execute the objects through an independent C host.

## Experimental explicit freestanding object target

The Rust API accepts the exact target identifier `x86_64-none` via
`FreestandingTarget::from_str` (or the enum directly). Unknown identifiers
are errors, never a request to compile for the host. The checked and bounded
function modes select the existing byte-compatible ELF64 backends.

```rust
use scarp::native_object::{
    emit_freestanding_function, FreestandingFunctionMode, FreestandingTarget,
};

let target: FreestandingTarget = "x86_64-none".parse()?;
let mode = FreestandingFunctionMode::Checked;
let artifact = emit_freestanding_function(
    "pure funcra f(n: integer) -> integer { return n + 1; }",
    target,
    mode,
)?;
assert_eq!(artifact.mode.symbol(), "scarp_checked_integer_function");
assert_eq!(artifact.target.call_stack_alignment(), 16);
assert!(artifact.kernel.object.starts_with(b"\x7fELF"));
# Ok::<(), Box<dyn std::error::Error>>(())
```

Each artifact also reports its exact callee frame bytes and integer argument
count from the encoder, along with caller-owned stack argument bytes and
callee stack consumption including the return address. Alignment padding and
interrupt frames remain the caller's responsibility. The callee frame bound
is 16 KiB, enforced by the same constant in the encoder. It is not a complete stack requirement: caller-owned argument slots,
return addresses and surrounding kernel/interrupt frames need additional space.
The target is an experimental relocatable object contract, not a general
kernel compilation target, and provides no memory I/O, interrupts, linker,
or bootloader. The verified QEMU integration experiment is
described in [bare-metal smoke harness](../experiments/bare-metal/README.md).

The development CLI can save these relocatable objects through the explicit
[`native-object` command](native-object-output.md#experimental-cli).

## Bounded aggregate locals

Bounded integer functions and entries can use nested fixed arrays, tuples,
and records with one to 32 integer or Boolean leaves per value. Supported operations
include construction, copying to a binding, replacing a mutable binding,
literal tuple subscripts, record field access, and integer array subscripts.
Conditional expressions can select aggregate values of the same type.
Record initializer expressions run in written order. The compiler places
the results in declaration order after all initializers succeed.

The compiler checks each shape against the canonical x86-64 layout planner.
Private frame storage uses one eight-byte lane per leaf. Each aggregate
component occupies a contiguous group of lanes. Tuple and record projections
select the whole group. Fixed-array indexing evaluates the index once and
selects every lane from the same element. The existing
IR verifier checks initialized lanes at joins and retires every lane when the
source binding goes out of scope. Aggregate lanes and temporaries count
toward the normal frame and entry stack limits. Aggregates have no external
calling convention in this release. Integer parameters and results retain
the checked SysV AMD64 ABI.

Bounded scalar functions support nested tuple, fixed-array, and named record
binding patterns over supported inline values. Use `_` to discard a value;
named record fields can appear in any order. The initializer
is evaluated once, including discarded components, before the pattern work is
charged and the selected lanes are published. The usual 32-leaf native layout
limit applies, and one pattern can visit at most 127 nodes below its root.
See the [flat](../examples/native_flat_patterns.srp) and
[nested](../examples/native_nested_patterns.srp) native fixtures.

Bounded scalar `var` tuples also support literal-index member replacement.
A replacement may itself be a supported inline aggregate. The right-hand
side and replacement work are checked before writing the selected lanes;
older tuple bindings keep their snapshots. The existing resolver still
rejects invalid indices and incompatible member types. See
[the tuple member update fixture](../examples/native_tuple_member_updates.srp).

A negative array index or one at or above the array length returns status
`CHECKED_KERNEL_ARRAY_INDEX` (6), with the subscript's source byte span.
Aggregate construction preserves interpreter work charges. Native values use
the stack and do not consume interpreter heap-allocation allowances. Empty
or heap-backed aggregate shapes and tuple component assignment are
outside this slice. Scarp emits relocatable ELF64 objects for an external
linker.

The [nested aggregate example](../examples/native_nested_aggregate_locals.srp)
demonstrates projection, snapshot copies, and reassignment. The native
differential test emits its function declarations and compares each checked
result, work-limit boundary, and failing index with the interpreter.
