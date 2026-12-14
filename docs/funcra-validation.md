# Function implementation and validation record

> Historical engineering record from 2026-10-26. The support and test results below describe only the named snapshots, not the current compiler.

At this checkpoint there was no main merge, tag, release, dependency change, or marketplace publication.

## Branches and scope

- Base: `scarp/output-statements` at
  `4b1b3e2532c7769c5fe011f693fc47c42de1a5a5`, PR #26 and its ordered prerequisites.
- Core: `scarp/funcra-function-system` at
  `f862e64c28fd2f5e5487559f5bb4be35de4a4ba6`, [PR #27](https://github.com/sanskarIN/scarp-lang/pull/27).
- Tooling: `scarp/funcra-inspection`, based on that core commit. Code/package
  verification snapshot: `251de8fb4d8a54c7120915b606edb870a553b5e5`.
  This report and static-limit documentation follow that snapshot.
- The separate `development` project-workflow checkpoint is not integrated.
  Main remains the v0.0.2 variable milestone at
  `4ddace1c4753bca8889271deb7580290c8707158`.

The uploaded brief's sum/add examples overlap existing numerical built-ins.
Explicit function declarations take precedence file-wide, with no overload
selection; files without those declarations retain existing behavior. Preserve
`bind`/`var`, every output form, and the canonical six CLI command groups.

## Actual support status

| Phase/capability | Implemented | Tested | Documented | Interpreter | Native |
| --- | --- | --- | --- | --- | --- |
| A: signatures, colon/arrow grammar, spans, static diagnostics | Yes | Yes | Yes | Yes | Reject functions |
| B: typed named calls, forward/mutual recursion, unit/returns, frames | Yes | Yes | Yes | Yes | E0035 |
| C: named/default arguments, budgets, traces, static inspection | Yes | Yes | Yes | Yes | E0035 |
| D: explicit purity and executable needs/ensures | Yes | Yes | Yes | Yes | E0035 |
| E: function values/types, higher-order calls, closures/captures | No | Rejection tested | Deferral documented | Unsupported | Unsupported |
| F: existing native subset, rejection boundary, integration/docs | Yes | Yes | Yes | Preserved | Existing subset only |

Native function lowering and closure support are **not completed**. They require
typed callable/effect/capture representation or explicit generated native frames,
with lifetime/resource/parity tests. The ordered checklist is in
[the design](proposals/0015-funcra-functions.md). There are no parser-only
placeholders, silent native fallback, or release-readiness claims for those phases.

## Verification performed

The local platform is Windows x86_64. Required native checks used
`SCARP_CC=<path-to-clang.exe>`, `SCARP_REQUIRE_C=1`, and
`SCARP_FREESTANDING=1`. Builds were offline, with incremental compilation disabled.

| Check | Result |
| --- | --- |
| Base `./scripts/check.ps1 -Offline` | 580 test executions passed; 0 failed/ignored |
| Core `./scripts/check.ps1 -Offline` | 636 test executions passed; 0 failed/ignored; 50 target runs |
| Formatting and Clippy `--locked --all-targets -- -D warnings` | Passed on core and tooling |
| Debug/release tests, build, Rustdoc with warnings denied | Passed in full core script |
| Existing C/native differential tests and both freestanding targets | Passed; no undefined symbols on checked targets |
| Tooling `cargo test --locked --offline --test cli_foundation` | 18 passed |
| Same CLI target with `--release` | 18 passed |
| Six `cargo bench --locked --offline --bench runtime -- --quick` workloads | Expected output verified; timings are smoke evidence, not comparisons |
| PowerShell package parser and `sh -n scripts/check.sh` | Passed |
| `git diff --check` | Passed |

The core script includes formatting, Clippy, debug/release test suites, build,
Rustdoc, old example commands, and all three new examples through exec/verify.
Earlier test attempts exposed two obsolete unknown-statement-call expectations
and one exhaustive AST match; these were corrected before the successful full
run. No preexisting baseline failure was found.

Function tests cover the four required result examples, 10,000 calls on a
128 KiB host thread stack, unit restrictions, defaults/named source order,
immutable parameters/fresh frames, local mutation in pure functions, failing
contracts, checked arithmetic, bounded traces, static call cycles, malformed
grammar, and explicit unsupported forms. Four exact diagnostic goldens include
call locations and Unicode. Native CLI rejection leaves no new artifact and
preserves existing files.

## Documentation and distribution

Documentation QA passed 14 positive and 11 negative guide programs, five compiled
Rust embedding programs, seven historical v0.0.1 compatibility programs, six CLI
assertions, three decisions tutorial programs, and four function-guide examples.
The core link pass checked 157 relative links; the tooling update checked 159
before this report was added. The documented function inspection/help/exec-limit
commands were executed successfully. Existing example sources and expected bytes
were not changed.

`./scripts/package.ps1 -Target x86_64-pc-windows-msvc -OutputDirectory dist/funcra-package`
passed against code snapshot `251de8f`. The extracted executable matched all 17
example fixtures as raw bytes and passed separate-stream checks, static function
inspection, call-budget rejection, no-output contract diagnostics, static verify,
native function rejection, legacy command rejection, and existing native checks.

Local inspection artifact, not a published release:

```text
scarp-0.0.3-dev-x86_64-pc-windows-msvc.zip
SHA-256 d01c43ff3eec01617a8d2a6385dca2e3b4f66e223bd6a1fd98ebc8d2b1eb10bc
```

All eight hosted jobs passed for core commit `f862e64`: Windows/Linux/macOS,
Rust 1.74, and freestanding/sanitizer [Rust checks](https://github.com/sanskarIN/scarp-lang/actions/runs/40349289928),
plus all three [extracted platform packages](https://github.com/sanskarIN/scarp-lang/actions/runs/40349289663).
The tooling PR records its own exact-head hosted results separately.

## Compatibility and limits

New public AST, token, diagnostic, and unit variants require exhaustive-match
updates. Existing APIs and two-field `ExecutionLimits` literals remain valid;
additional default safeguards now apply through them. Output snapshot limits
measure logical storage, not encoded bytes or total process memory. Native
output retains its separate queue-free two-pass implementation and existing ABI.
Purity is explicit and checked; it is not inferred or a termination guarantee.
Contracts are executable checks rather than proofs. See [functions](functions.md),
[embedding](embedding.md), and [compatibility](compatibility.md) for details.
