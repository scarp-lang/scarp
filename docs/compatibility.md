# Version and API compatibility

`0.0.7-alpha.5` is **a published GitHub prerelease**. Source tensors,
differentiation and fixed-width arithmetic run in the interpreter. The
standalone Linux ELF64 backend accepts a bounded scalar subset.
[Publication verification](releases/v0.0.7-alpha.5-validation.md)

`0.0.7-alpha.1` is **a published GitHub prerelease**. Its Rust object API
accepts up to sixteen integer arguments and bounded scalar loops.
[Public notes](releases/v0.0.7-alpha.1-publication.md) ·
[Publication verification](releases/v0.0.7-alpha.1-validation.md)

`0.0.7-alpha.4` is **a published GitHub prerelease**. Its Rust object API supports
bounded recursion and nested aggregate locals on x86-64 ELF64. The public
entry ABI still uses integer parameters and a checked integer result.
[Publication verification](releases/v0.0.7-alpha.4-validation.md)

`0.0.7-alpha.3` is **a published GitHub prerelease**. It adds generic
functions and bounded native aggregate locals. Native output is experimental
x86-64 ELF64 relocatable object code.
[Publication verification](releases/v0.0.7-alpha.3-validation.md)

`0.0.7-alpha.2` is **a published GitHub prerelease**. Its binaries add
`native-object` for a single source file. The output target is x86-64 ELF64
on all supported compiler hosts.
[Experimental command and ABI metadata](native-object-output.md) ·
[Publication verification](releases/v0.0.7-alpha.2-validation.md)

`0.0.6-alpha.20` is **a published GitHub prerelease**. Its experimental
Linux x86-64 object API accepts one to six required integer arguments.
New projects use `scarp.project`. The CLI also reads legacy `Scarp.project` files.
[Public notes](releases/v0.0.6-alpha.20-publication.md) ·
[Publication verification](releases/v0.0.6-alpha.20-validation.md)

`0.0.6-alpha.19` is **a published GitHub prerelease**. Hosts can use
snapshot-bound named callables, sparse argument binding, export-aware lookup
and cumulative invocation budgets. The source-language call syntax is unchanged.
[Public notes](releases/v0.0.6-alpha.19-publication.md) ·
[Exact-source verification](releases/v0.0.6-alpha.19-validation.md)

`0.0.6-alpha.18` is **a published GitHub prerelease**. Zero-argument
`scarp exec` discovers the project entrypoint and enables bounded typed
input by default; legacy `run` retains its interactive opt-in. Fixed-array
updates and Lifetime empty-view improvements are interpreter/runtime features,
not complete cycle collection.
[Public notes](releases/v0.0.6-alpha.18-publication.md) ·
[Exact-source verification](releases/v0.0.6-alpha.18-validation.md)

`0.0.6-alpha.17` is **a published GitHub prerelease**. Fixed-array queries and
Boolean console input are interpreter features. Ordinary array indexing
retains its existing bounds diagnostic.
[Public notes](releases/v0.0.6-alpha.17-publication.md) ·
[Exact-source verification](releases/v0.0.6-alpha.17-validation.md)

`0.0.6-alpha.16` is **a published GitHub prerelease**. Rust hosts with exhaustive
`numeric::Builtin` matches should handle the new statistics, text, and
integer variants. `ConstantCache` limits can be changed on a live cache.
[Public notes](releases/v0.0.6-alpha.16-publication.md) ·
[Exact-source verification](releases/v0.0.6-alpha.16-validation.md)

`0.0.6-alpha.15` is **a published GitHub prerelease**. Programs with small work
limits may need an adjustment for equal-length string comparisons. Token and AST
inspection apply the CLI's 1 MiB source file cap. Rust hosts should handle
`CachedCompileError::RevisionMismatch` and the checked kernel's new invalid-shift
status. Both ELF64 kernel APIs enforce their documented immutable `bind` subset.
[Public notes](releases/v0.0.6-alpha.15-publication.md) ·
[Exact-source verification](releases/v0.0.6-alpha.15-validation.md)

`0.0.6-alpha.14` is **a published GitHub prerelease**. Nested destructuring
reports more precise errors under the existing diagnostic code. Rust hosts
can resize editor cache quotas and opt into checked arithmetic in the
experimental Linux x86-64 ELF64 kernel API. Existing source syntax, CLI
schemas and the original integer kernel API are preserved.
[Public notes](releases/v0.0.6-alpha.14-publication.md) ·
[Exact-source verification](releases/v0.0.6-alpha.14-validation.md)

`0.0.6-alpha.13` is **a published GitHub prerelease**. It reduces payload
allocations when forwarding Option/Result failures and adds opt-in Rust embedding
APIs for syntax/semantic cache retention changes, targeted semantic revision
eviction, and workspace-generation checks for editor analysis. Hosts own source
identity and generation tracking; stale results are not automatically rejected
without host participation. Compiler/interpreter source syntax and existing CLI
commands remain unchanged; no general native executable compiler is introduced.
[Public notes](releases/v0.0.6-alpha.13-publication.md) ·
[Published source](https://github.com/scarp-lang/scarp/tree/e755fda37cdaeed29434e848cb5dd41f2f2e7eb2)

`0.0.6-alpha.12` is **a published GitHub prerelease**. It adds nominal records,
tagged variants, nested binding patterns,
typed Option and Result with propagation, and immutable typed lists and maps.
Rust hosts with exhaustive matches on `SourceType`, `Value`, AST enums or
`DiagnosticKind` should handle the added variants. Module inventories use schema
4 when a record declaration is present and schema 5 when a variant declaration
is present. These additions run in the interpreter.
[Public notes](releases/v0.0.6-alpha.12-publication.md) ·
[Exact-source verification](releases/v0.0.6-alpha.12-validation.md)

`0.0.6-alpha.11` is **a published GitHub prerelease**. It adds exact
`decimal` values and typed console input. Rust hosts should update exhaustive
matches on `PrimitiveType`, `Value`, `Builtin`, and `DiagnosticKind` where
applicable. Module inventory schemas 1–3 also support the `decimal` type string.
[Public notes](releases/v0.0.6-alpha.11-publication.md)

`0.0.6-alpha.10` is **a published GitHub prerelease**. It adds typed
console I/O, fixed arrays and expanded exact BigInt arithmetic. Rust hosts
using exhaustive execution options need `max_array_bytes` or struct update
syntax. Array-bearing module inventories use JSON schema 3. Project test reports
retain their existing schema versions.
[Public notes](releases/v0.0.6-alpha.10-publication.md)

`0.0.6-alpha.9` is **a published GitHub prerelease**. It adds bounded BigInt
and opt-in `scarp test --json=v2` reports. Rust hosts with exhaustive
`ExecutionOptions` literals need the two BigInt limit fields or struct update
syntax. Exhaustive `Value`, `PrimitiveType`, `numeric::Builtin`, and
`DiagnosticKind` matches need the added variants.
[Public notes](releases/v0.0.6-alpha.9-publication.md)

`0.0.6-alpha.8` is **a published GitHub prerelease** (12 November 2026).
It introduces declarative projects and the project test runner. Rename existing
identifiers named `assert`. Rust hosts with exhaustive matches on `Statement`
or `DiagnosticKind` need the new assertion variants.
[Public notes](releases/v0.0.6-alpha.8-publication.md)

`0.0.6-alpha.7` is **a published GitHub prerelease** (11 November 2026).
Rust embedders with exhaustive matches on `ExpressionKind` must handle
`Conditional`. Conditional expressions are available in interpreter code.
[Public notes](releases/v0.0.6-alpha.7-publication.md)

`0.0.6-alpha.6` is **a published GitHub prerelease** (10 November 2026). Tuple source annotations,
function metadata and `Value::kind()` now use structural `SourceType`; complete
`ExecutionOptions` literals add `max_tuple_bytes`. See [tuple migration](tuples.md).
Module inventories exposing tuple interfaces use schema 2; primitive-only output
and symbol/reference/diagnostic schemas retain version 1. Input uses an independent
`InputLimits` struct and explicit reader APIs.

`0.0.6-alpha.5` is **a published GitHub prerelease** (9 November 2026),
adding pure `top_p`, `top_p_values`, centered `pearson_correlation`,
and a narrow compiler-owned multi-binding ELF64 integer object writer.
These additions are absent from older alpha.4 downloads. See the
[public release](https://github.com/scarp-lang/scarp/releases/tag/v0.0.6-alpha.5)
and [exact-source publication record](releases/v0.0.6-alpha.5-validation.md).
Rust embedding users with exhaustive `numeric::Builtin` matches may need to
handle the additional variants. There is no general native executable
compiler CLI or stable ABI.

`0.0.6-alpha.4` is **a published GitHub prerelease** (8 November 2026)
with finite sampled calculus, cosine similarity and the first narrow,
one-binding, compiler-owned ELF64 integer-kernel object writer.
Its approved source is `f04be0758cbce405ddcdb229699b0ff83c09d207`.
See the [public release](https://github.com/scarp-lang/scarp/releases/tag/v0.0.6-alpha.4)
and [exact-source verification record](releases/v0.0.6-alpha.4-validation.md).
There is still no native executable compiler CLI or stable ABI.

`0.0.6-alpha.3` was **published as an experimental GitHub prerelease on
7 November 2026**. It adds four typed pure numerical built-ins:
`topk`, `topk_values`, `softmax_temp` and `logsoftmax_temp`.
Rust embedders with exhaustive `numeric::Builtin` matches must handle
the new variants. The experimental scalar IR remains private, and no
general native compiler or stable ABI is added. See
[alpha.3 release notes](releases/v0.0.6-alpha.3-publication.md) and
[exact-source verification](releases/v0.0.6-alpha.3-validation.md).

Published v0.0.6-alpha.1 adds the pure `rms` builtin and public
`numeric::Builtin::Rms` variant. Exhaustive Rust host matches need an arm;
user function declarations named `rms` retain precedence. Existing primitive
types, diagnostic codes, runtime options and source syntax remain compatible.
See [RMS semantics and limits](root-mean-square.md). The opt-in
[symbol index](symbol-index.md) is additive, with compilation-local identities
and independent resource limits; it does not change the existing module or
diagnostic JSON schema-v1 contracts.

**Earlier published package:** `0.0.6-alpha.5` is a GitHub prerelease.
It builds on alpha.2's optional Rust embedding caches and dependency
invalidation, adding bounded AI-oriented score operations and internal
compiler verification without changing CLI syntax or enabling a general
native executable compiler. See the
[public release notes](releases/v0.0.6-alpha.5-publication.md) and
[exact-source publication record](releases/v0.0.6-alpha.5-validation.md).
Windows, Linux and macOS archives are available; features remain experimental
and no general native executable compiler or stable ABI is implied.
The opt-in C11 scalar source emitter does not add a native executable CLI;
its supported integer/Boolean subset is documented in
[Proposal 0035](proposals/0035-native-scalar-c11.md).
The latest published prerelease is
[0.0.7-alpha.5](https://github.com/scarp-lang/scarp/releases/tag/v0.0.7-alpha.5).

Published alpha.4 implements `scarp create DIRECTORY`,
`scarp launch DIRECTORY` and static `scarp verify DIRECTORY` using a
bounded `Scarp.project` manifest and the real compiler/interpreter. These
commands are absent from alpha.3 packages and do not provide native
compilation or a registry; see [Scarp projects](project-workflow.md).

The new `scarp inspect ast FILE` is a parser-only frontend development
inspection, distinct from `verify` or `inspect modules`. Its printed Rust
Debug layout is intentionally unstable and must not be parsed as a machine
interface. It does not introduce a top-level `ast` command; JSON diagnostic
errors keep the existing stable schema while successful AST JSON is unavailable.

## Scarp-first CLI migration (published in 0.0.5-alpha.3)

The alpha.3 prerelease includes `scarp diagnose [--json]`, a read-only
environment report of this running compiler's package version, host OS and
architecture, and explicit implemented/unimplemented tool capabilities.
It does not contact external registries or infer the availability of native
code generation from the presence of the Rust compiler.

The new preferred command paths are `scarp exec FILE`, `scarp verify FILE`, `scarp inspect
tokens FILE`, `scarp inspect modules [--json] FILE`, `scarp guide` and
`scarp version`. The existing `scarp explain E####` is unchanged. These
paths use existing internal backends, preserve real diagnostics and status
behavior, and do not introduce native code artifact compilation.
The independent development project workflow is described above.
`verify` statically resolves syntax, imports, symbols and types without running
ordinary program statements. It does not check runtime-only arithmetic or
contracts; `--strict` and success-`--json` are not yet available.
All new source commands honor the current `--diagnostic-format=json|text`
schema-1 error format. `--json` for module metadata is distinct from error
diagnostics and remains an `inspect modules`-only option.

During migration, `run`, `check`, `tokens` and `modules` remain supported
unchanged so existing scripts, documentation, CI and editor extensions continue
to work. These are **legacy entry points**, not new aliases copied from other
ecosystems. A separate maintainer-reviewed release plan is required before
removing them. In particular, historical `check` evaluates selected paths and
cannot be silently changed to the static-only meaning proposed for `verify`.
Program-argument forwarding is not implemented by the current interpreter CLI.
These Scarp-first paths shipped in alpha.3, not in the earlier alpha.1 or
alpha.2 binaries. Check the actual executable version before choosing a command.

The [scalar/text intrinsics](scalar-text.md) add Builtin variants and
NumericConversion/TextIndex diagnostic variants (E0044/E0045). Exhaustive host
matches need new arms. Existing names, codes, ValueType and execution layouts stay
unchanged. Conversion names occupy built-in call position; local funcra declarations
still take precedence, and ordinary binding names retain their value meaning.

Current typed declarations preserve valid existing source. The public AST gains
`Statement::Declaration.annotation: Option<TypeAnnotation>` with kind/type-token
span. Hosts constructing declaration literals must add `annotation: None`; hosts
destructuring all fields must add the field or `..`. This documented AST schema
extension does not change compile entry points, ValueType variants or runtime options.

[Constant expressions](constant-expressions.md) extend module scalar
initializers. Ordinary bindings and literal constants remain compatible. Existing
ModuleLimits and compile signatures are unchanged; ConstantLimits is additive.
Primary error codes/spans stay intact; type errors can include new related notes.

The alpha.2 prerelease introduced the historical `modules` CLI command and
additive module inspection APIs. Alpha.1 has neither; alpha.3 also offers
`scarp inspect modules`. Existing ModuleInfo/SymbolInfo/SymbolKind fields, Span/Diagnostic
layouts, run/check/tokens behavior, source limits and runtime budgets remain
unchanged. Invalid import lists now fail before child-loader callbacks, and
module cycle/typo guidance is more precise. See [inspection](module-inspection.md)
for the exact static-vs-execution and source/metadata ordering contract.

Development declarations use `bind` and `var`; see the [migration guide](syntax-migration.md). Published tags retain their original syntax.

Use this guide before copying an example into a different Scarp executable or
updating a Rust embedding host. It compares the published v0.0.1, v0.0.2,
v0.0.3-beta.1, beta.2, and beta.3 snapshots. Beta.3 uses the syntax described below;
separate feature branches can differ from both main and downloaded binaries.
The earlier v0.0.6-alpha.2 prerelease retains
the alpha.5 project inspection and experimental scalar C11 emitter and
alpha.1 symbol/reference navigation and finite root mean square, and
adds opt-in incremental compiler cache foundations. The emitter
does not add a general `scarp compile` command.
[Alpha.1 preparation notes](releases/v0.0.5-alpha.1.md) remain a historical
snapshot, not an alpha.3 status report.

| Capability added after beta.3 | alpha.1 | alpha.2 | alpha.3 | alpha.4 | 0.0.5-alpha.1 |
| --- | --- | --- | --- | --- | --- |
| Finite binary64 scalars | Yes | Yes | Yes | Yes | Yes |
| Immutable vectors and numerical kernels | No | Yes | Yes | Yes | Yes |
| Scaled norms, terminal self-call reuse and numerical payload quota | No | No | Yes | Yes | Yes |
| Tiles, matrix operations and lexical value retirement | No | No | No | Yes | Yes |
| Source modules and public/private functions/scalar constants | No | No | No | No | Yes |

The four alpha columns above are the 0.0.4 series. Public alpha.4 also contains
windows, log-space and classification kernels integrated after alpha.3.

## Identify the code you are running

`scarp --version` identifies the executable on `PATH`.
`cargo run -- --version` identifies a build from the current checkout. These can
be different commands with different behavior.

For a source snapshot, `git status --short`, `git branch --show-current`, and
`git rev-parse HEAD` identify local changes, the branch, and the commit. A branch
name alone is not an immutable version. The published release is associated with
the corresponding tag: `v0.0.1`, `v0.0.2`, `v0.0.3-beta.1`, or
`v0.0.3-beta.2`, or `v0.0.3-beta.3`. Check that a release archive's BUILD-INFO version and source
commit match the intended tag. A development package's version alone does not
prove its contents are the published release.

## Language and command matrix

| Capability | v0.0.1 | v0.0.2 | v0.0.3-beta.1 | v0.0.3-beta.2 | v0.0.3-beta.3 |
| --- | --- | --- | --- | --- | --- |
| UTF-8 source, comments, backslash/quote/LF escapes | Yes | Yes | Yes | Yes | Yes |
| Checked signed 64-bit arithmetic | Yes | Yes | Yes | Yes | Yes |
| Integer/string/boolean bindings, scopes and decisions | No | Yes | Yes | Yes | Yes |
| Declaration spelling | None | `let` / `let mut` | `let` / `let mut` | `bind` / `var` | `bind` / `var` |
| Line output spelling | `println` | `println` | `println` | `print`, with `println` alias | `print`, with `println` alias |
| Raw output and explicit stderr | No | No | No | `write`, `eprint`, `ewrite` | `write`, `eprint`, `ewrite` |
| Zero/multiple output arguments and trailing commas | No | No | No | Yes | Yes |
| `run`, `tokens`, global help/version | Yes | Yes | Yes | Yes | Yes |
| `check` and per-command help | No | Yes | Yes | Yes | Yes |
| While/repeat, nearest-loop break/continue | No | No | Yes | Yes | Yes |
| Work/output limits and CLI budget options | No | No | Yes | Yes | Yes |
| Tab/carriage-return string escapes | No | No | Yes | Yes | Yes |
| Typed funcra, recursion, named/default arguments and contracts | No | No | No | No | Yes |
| Imports or native compilation | No | No | No | No | No |

To migrate beta.1 source, replace declaration tokens `let` with `bind` and
`let mut` with `var`. `println` continues to work in beta.2; `print` is the
canonical line-output spelling. Strings/comments retain their original text.
See [declaration migration](syntax-migration.md) and [output](output.md).

Integer range, precedence, division truncation, mandatory semicolons, and
no-output-on-invalid-source behavior remain consistent. Development adds
semantic checks before evaluation, so a later unknown name or type mismatch can
precede an earlier arithmetic failure in the reported diagnostic.

The variable milestone is available on main. Its implementation was reviewed in
PRs #7–#15, covering bindings, mutation, scopes, validation, strings, documentation,
booleans, conditionals, and execution workspace improvements. Later feature
branches intentionally remain outside this release.

The boolean extension adds `Boolean` variants, comparison operators, and logical
syntax nodes to the public enums. Rust hosts using exhaustive matches must
handle these additions. `Value::as_boolean` inspects boolean values. See
[the boolean design](proposals/0004-boolean-expressions.md) for precedence and
short-circuit behavior.
The conditional extension adds `Statement::If` and `ConditionalBranch` to syntax.
`statement_count` includes branch guards, while omitting bookkeeping jumps and
block containers. All branches contribute to binding metadata, even if unselected.

## Library migration

| API or type | v0.0.1 | v0.0.3-beta.2 |
| --- | --- | --- |
| `compile(source)` | Returns syntax `Program` | Returns immutable `ResolvedProgram` |
| `parse(source)` convenience function | Absent | Returns unresolved syntax |
| `parser::parse(tokens)` | Parses tokens | Continues to parse tokens |
| `interpreter::execute` input | Syntax program | Resolved program |
| Validation without a writer | No convenience entry point | `check` and `interpreter::validate` |
| `evaluator::evaluate` result | Integer | Integer, retained for compatibility |
| Primitive value evaluation | Integer helper only | `evaluate_value`, `Value`, `ValueType` |
| General print expression variant | `PrintArgument::Integer` | `PrintArgument::Expression` |

Use `parse` when you need syntax inspection or transformation. Use `compile`
before executing complete programs with declarations. Resolved storage plans
remain private so callers cannot change slot assignments independently of the
expressions that reference them.

`statement_count`, `binding_count`, and `binding_types` expose read-only execution
metadata. The counts include declarations inside blocks; statement counts exclude
block containers. Repeated execution always starts with fresh storage.

The host `Value` API does not provide external variable injection. Complete
programs establish their bindings through source declarations.

## Platform and toolchain scope

All five documented releases declare Rust 1.74 as the minimum for source builds.
Their native archives cover Windows x64 MSVC, Linux x64 GNU, and Apple Silicon
macOS. Beta.2 Linux binaries are built on Ubuntu 22.04. Other architectures need
their own source build and validation; a supported OS name is not enough.

A successful source test on one host is not evidence of a universal binary.
Use the matching archive or build with a compatible local Rust toolchain. The
[0.0.5-alpha.1 verification record](releases/v0.0.5-alpha.1-validation.md) describes
the current published archive scope.

## Integration and future changes

Syntax and public Rust APIs remain experimental. Review the
[beta.3 notes](releases/v0.0.3-beta.3.md) when updating a host application. Planned
features in a roadmap or proposal are not available merely because they are named.

The feature stack and this documentation are reviewed through separate PRs.
Documentation review does not integrate implementation into main. Follow the
maintainer's explicit instructions for integration, tagging, and publication;
the documentation work itself performs none of those release actions.

The v0.0.3-beta.1 iteration milestone adds while/break/continue and execution budgets after
the v0.0.2 baseline. See [the loop design](proposals/0006-bounded-loops.md).

Counted `repeat expression as index` adds `Statement::Repeat` to the public AST
and `DiagnosticKind::RepeatCount` (E0019). Update exhaustive Rust enum matches.
No function signatures or ExecutionLimits fields change. Compiled binding
metadata includes a saved count and immutable index slot per repeat, even when
the body does not run. Existing identifier spellings repeat/as remain legal.

Beta.2 retains existing run/check/execute entry-point signatures and the
two-field `ExecutionLimits` struct. Use the additive dual-writer APIs for
`eprint`/`ewrite`. Syntax hosts must replace `Statement::Let` with
`Statement::Declaration` and handle `Statement::Output`, `OutputTarget`, and
`TokenKind::Comma`. Single-argument stdout line forms retain `Statement::Println`.
See [output and dual-writer migration](output.md) for details.

## Function migration from beta.2 to beta.3

Beta.3 adds [typed functions](functions.md) after beta.2, integrated on main.
Existing run/check/execute entry points and the two-field `ExecutionLimits`
struct keep their signatures. They use the default call-depth/count/live-slot
and cumulative output-snapshot limits in `ExecutionOptions`, including for
programs without functions. Hosts needing different caps can select options.
These limits do not bound all parser allocations and are not a sandbox.

Syntax hosts must handle `Statement::Function`, `Return`, `Call`,
`ExpressionKind::UserCall`, `TokenKind::Colon`/`Arrow`, and `ValueType::Unit` /
`Value::Unit` in exhaustive matches. Unit is a function result marker, not a
source value literal. E0001–E0019 retain their assignments; E0020–E0029 are new.
Unknown call names now report E0023 instead of E0005. The newly reserved words
`funcra`, `pure`, `return`, `needs`, `ensures` may require binding renames.
`repeat`/`as` bindings remain compatible; `repeat` cannot be a function name.

## Finite-float alpha

This source checkout extends beta.3 with [finite binary64 scalars](floats.md).
Published beta.3 and earlier tags keep their original integer/string/Boolean
behavior. No existing diagnostic code is renumbered: E0030/E0031 are new.
Previously rejected valid float literals now parse; malformed forms remain errors.
No implicit numeric conversion, local type annotation, CLI rename, or dependency
is introduced. Syntax/embedding hosts must handle float variants in TokenKind,
ExpressionKind, Value and ValueType; FiniteFloat::new checks host values.
The legacy integer evaluate helper keeps its result type. Default execution
options and all six budget fields remain unchanged. Public alpha tagging and
publication require explicit authorization after the final source/package gates.

## Numerical vectors after alpha.1

Alpha.2 adds Vector variants to ValueType/Value, vector/index syntax nodes and
bracket tokens, plus diagnostics E0032–E0035. Exhaustive Rust matches must update.
NumericVector owns shared immutable finite storage, and numeric::evaluate adds
a checked, work-capped host kernel API. The six existing option fields and
integer/scalar entry-point signatures remain unchanged.

Existing user functions named len, sum or another new kernel keep precedence.
Binding names remain separate from call position. New native calls require
positional arguments; existing user named/default calls are unchanged. The old
unreleased #18 fill order is intentionally adapted to fill(value, count).
There is no implicit integer conversion, vector arithmetic operator, element
assignment, tensor or CLI rename. See [vectors](vectors.md).

## Source modules after alpha.4

0.0.5-alpha.1 adds `Statement::Import`, `Statement::Export`, `TokenKind::Dot`
and E0037–E0043; exhaustive Rust matches must handle them. Existing public Span,
Diagnostic, ExecutionOptions and source-string API signatures remain intact.
Imports and public declarations in `scarp::compile/run` require switching to
the explicit `modules` APIs. They never introduce implicit filesystem I/O.
`ModuleProgram` owns source maps and provides source-aware check/execute errors.

CLI run/check load modules with default source limits even for single files:
the new 1 MiB per-file cap applies to those commands. Tokens still lexes only the
entry file. Hosts needing different loading caps can supply `ModuleLimits`.
Runtime budgets, defaults, purity, contracts, numerical kernels, output atomicity
and ordinary lexical shadowing retain their established behavior. `import`,
`pub` and `as` remain usable as ordinary contextual identifiers.

Libraries permit functions and scalar literal constants, with explicit `pub`
visibility. Runtime globals, re-exports and cyclic graphs are unsupported. This
is an experimental language/API extension; see [modules](modules.md).
