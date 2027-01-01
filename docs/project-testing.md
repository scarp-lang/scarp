# Project test runner

Scarp v0.0.6-alpha.8 introduced `scarp test` for declarative and legacy
projects. Scarp v0.0.6-alpha.9 adds opt-in structured diagnostics.

## Usage

```sh
scarp init calculator
# Create one or more .srp files inside calculator/tests/
scarp test calculator
cd calculator
scarp test
```

The command validates the project's `scarp.project` manifest (or legacy
`Scarp.project`) and its configured entrypoint first. It enumerates direct
`.srp` files under `tests/`, then validates and runs them in UTF-8 filename
order. Invalid file-type errors identify the project-relative test label,
independent of checkout path or directory iteration order. Scarp compiles
and runs each test with the real module resolver and interpreter. Test
files in nested directories are not run.
A legacy v1 project may create its own `tests/` directory. A missing
`tests/` directory is an empty suite, including after cloning a project whose
empty directories were omitted from Git.

Each test is **an ordinary, standalone Scarp program**, not an invented
test-specific language or a Rust unit test. A successful execution is a pass;
a compile-time or runtime diagnostic is a failure. A passing test can import
source modules within the same trusted project root, including imports from
`tests/` into `src/`.

Example files:

```text
calculator/
  scarp.project
  src/
    main.srp
    math.srp
  tests/
    addition.srp
    boundary.srp
```

`src/math.srp`:

```scarp
pub pure funcra add(a: integer, b: integer) -> integer {
    return a + b;
}
```

`tests/addition.srp`:

```scarp
import "../src/math.srp" as math;
assert(math.add(2, 3) == 5, "math.add must produce 5");
```

The `assert` statement checks a Boolean condition during execution.
See the [assertion syntax and failure behavior](assertions.md).

Example status:

```text
PASS tests/addition.srp
PASS tests/boundary.srp
2 passed, 0 failed
```

When a test fails, its line is reported as `FAIL` and a bounded diagnostic
is written to stderr. Failure status is exit code 1. Invalid CLI arguments
return exit code 2. No tests found reports an explicit zero-test message and
returns success. Use `--require-tests` in CI when a nonempty suite is required.

## Discovery and structured reports

The test-reporting implementation adds two optional flags:

```sh
scarp test --list calculator        # Read-only test discovery
scarp test --json calculator        # Execute and return JSON
scarp test --json --list calculator # Read-only discovery as JSON
```

`--list` inspects the same validated manifest, entrypoint and immediate
`tests/*.srp` files as a normal test run, including symlink and 64-test
limits. Both listing and execution inspect at most 4,096 immediate entries
in `tests/`, including non-source files and directories. If both limits are
exceeded, the directory scan limit is reported first. A filter does not
bypass either limit. Move unrelated files into a subdirectory if necessary;
the scanner does not descend into it. It **does not compile or execute any
Scarp test source during listing**. Plain-text
listing prints the sorted relative filenames followed by the test count.
For empty suites it prints an explicit zero-discovered message.

`--json` produces one JSON object on stdout, followed by a newline.
Schema-version-1 example for a successful and failed test:

```json
{
  "schema_version": 1,
  "mode": "run",
  "discovered": 2,
  "passed": 1,
  "failed": 1,
  "tests": [
    { "path": "tests/add.srp", "status": "passed" },
    { "path": "tests/error.srp", "status": "failed", "error": "bounded compiler or runtime diagnostic" }
  ]
}
```

The mode is `"run"` or `"list"`. Listing entries have status
`"discovered"` and counts of zero passed/failed. JSON paths are project-root
relative and properly escaped. When a test fails, its diagnostic is truncated
to at most 1600 Unicode scalar values and stored in its `error` field.
The test program's own output is captured, **not inserted into JSON**;
compiler/runtime diagnostic text may still include an excerpt of the
failing source line, including string literals written in that source.
This is not a secrecy boundary for source code.
Per-test runtime/compile failures return status 1 but still produce a complete
result object. An empty suite reports discovered=0 and returns status 0;
CI users who require tests must explicitly check this count.

Unsafe project/test paths, malformed manifests, and invalid CLI arguments
produce an error on stderr and **no JSON stdout**.
To get machine-readable setup and usage failures on stderr, add
`--diagnostic-format=json`. It is independent of the stdout report flag:
`scarp test --json=v2 --diagnostic-format=json` keeps the schema-2 report
and sends a standalone diagnostic envelope only for setup or usage errors.
With a JSON report, per-test failures still appear only in that report; the human-readable
default and `--diagnostic-format=text` retain ordinary text stderr.

### Structured failure reports

Use `scarp test --json=v2` in v0.0.6-alpha.9 for diagnostic codes and source
ranges in CI or editors. It accepts the same project path, `--filter`, `--case`, `--list`,
and `--require-tests` arguments as `--json`. Use one JSON flag per command.

The outer report has `schema_version: 2` and the same modes, counts, path
ordering, and case statuses as schema 1. A failed case has `phase` and
`diagnostic` fields in place of the schema 1 `error` string.

| `phase` | Cause |
| --- | --- |
| `compile` | Loading, parsing, linking, or statically checking the test or its imports failed |
| `fixture` | The selected test compiled, but a sibling input/output fixture could not be loaded |
| `runtime` | The test failed during execution, including assertion failures, input decoding errors and expected-output mismatches |

`diagnostic` uses the compiler's schema 1 diagnostic envelope. It carries
the original code, message, primary location, related locations, and help.
Fixture setup errors and output mismatches have a null code and primary location. Source locations
use project-relative paths with forward slashes, half-open UTF-8 byte spans,
and one-based Unicode-scalar line and column positions. Unavailable locations
are null. The file loader reports relative paths in its diagnostic messages.
The report omits source excerpts and program stdout and stderr. Diagnostic
messages can still include source text such as an explicit assertion message.

Messages are capped at 1600 Unicode scalar values. Help and each of the first
eight related notes are capped at 512 scalar values. A location path longer
than 4096 UTF-8 bytes is null. A schema-2 report fits in 256 KiB, including
JSON escaping. A large failure is summarized within its share of the budget:
it retains its diagnostic code and a short message; related notes and help
are omitted, and the primary location may be omitted if it cannot fit.
Test paths, counts, phases and statuses are never silently dropped.
Discovery remains read-only. Passing and listed cases carry no failure fields. Project setup errors remain on stderr, while
per-test failures and strict empty selections return status 1 with a complete
JSON report.

## CI guard: require at least one test

The optional `--require-tests` flag makes a valid but empty suite fail.
It prevents a new project from receiving a green CI status before any
test programs have been written.

```sh
scarp test --require-tests calculator
scarp test --require-tests --json calculator
scarp test --require-tests --list calculator
```

When `tests/` is absent or contains zero immediate `.srp` files, this flag returns
exit status **1**, in both execution and read-only listing modes.
The usual zero-test human-readable message or complete JSON report is
still written to stdout; diagnostics and setup errors remain on stderr.
A nonempty suite retains normal pass/fail exit statuses. This option
is safe to combine with `--json` or `--list`, and duplicate flags are
invalid usage.

The default `scarp test` remains backward compatible: an empty,
well-formed suite still reports zero tests and exits successfully.
The option does not change filename ordering, symlink restrictions,
source execution behavior, discovery limits, or the JSON v1 schema.

## Filename substring selection

An optional filter lets a developer run or list only tests whose **filename**
(including the `.srp` suffix) contains a literal, case-sensitive UTF-8
substring. This is not a glob, regex or path selector:

```sh
scarp test --filter math calculator
scarp test --filter हिंदी --list calculator
scarp test --json --require-tests --filter math calculator
```

The filter is 1–128 UTF-8 bytes and cannot begin with `-` or contain
slashes, backslashes, colons or control characters. It is a single CLI
argument following `--filter`; a missing, empty, malformed or duplicate
filter is a usage error (exit status 2). The filter can also occur after
the directory argument, before any `--` separator.

All direct `tests/*.srp` entries are checked for symlinks, safe filenames
and the 64-test maximum **before** filtering. Nonmatching sources are not
compiled, executed or included in the report. Both human-readable
`--list` and schema-version-1 JSON list/run results count selected tests
only, in the same lexicographical order. A valid filter matching nothing
returns the existing zero-test report; with `--require-tests`, its status
is 1. Without `--filter`, behavior and JSON schema remain unchanged.

### Rerun one exact result

Copy the `path` from either JSON report or from `--list`:

```sh
scarp test --case 'tests/math add.srp' calculator
scarp test --json=v2 --list --case 'tests/math add.srp' calculator
```

The label is case-sensitive and must name one immediate `tests/` child with
a `.srp` suffix, using the report’s forward slash on every platform. It is
matched literally, not opened as a path. Discovery still checks every entry
before selecting it. A missing label returns status 1 and a setup diagnostic
without writing a test report, so a stale result cannot silently pass.
A malformed or repeated selector, or using it together with `--filter`,
is a usage error (status 2). The report schema and selected-case failure
status are unchanged.


## Optional per-test stdin fixtures

Scarp already has the `read_line()` intrinsic and a bounded
`execute_with_input` embedding API. A matching sibling fixture supplies input to an individual test:

```text
calculator/
  tests/
    greeting.srp
    greeting.stdin
    arithmetic.srp
```

`tests/greeting.srp`:

```scarp
bind name = read_line();
assert(name == "नमस्ते", "input fixture must match");
```

`tests/greeting.stdin` contains `नमस्ते` followed by an LF newline.
Running `scarp test calculator` makes the fixture available **only** to
`greeting.srp`, not to `arithmetic.srp`. A test with no fixture retains the
existing no-input behavior: calling `read_line()` raises the compiler's
normal input-unavailable diagnostic. Test processes never consume shell stdin.

- Fixtures are optional `tests/NAME.stdin` companions to immediate
  `tests/NAME.srp` files. Use the same spelling for the two stems so the
  fixture also resolves on case-sensitive filesystems.
- Each fixture must be an ordinary, contained file, not a symlink, directory,
  or file outside the canonical project root. Bad fixtures fail their selected
  test with a bounded diagnostic and preserve the complete JSON report.
- Fixture size is limited to **1 MiB**, including line terminators; fixture
  growth is checked during bounded reads. The interpreter independently
  enforces its standard 64 KiB per-line, 1 MiB cumulative and 4096-read limits,
  plus existing execution, text and allocation budgets.
- Input bytes are interpreted by the existing Scarp `read_line()` behavior;
  LF/CRLF, UTF-8 validation, EOF and all other runtime errors are unchanged.
- `scarp test --list` remains read-only and does **not** open or inspect
  `.stdin` files. Filename filtering examines and validates all `.srp`
  entries first; only selected tests read their matching input fixtures.
- `--json`, `--filter`, `--require-tests` and schema-version-1 reports
  preserve their existing semantics. Fixture contents are never emitted as
  program output into trusted PASS/FAIL or structured JSON streams. Diagnostics
  may still contain source-line excerpts.

## Limits and security

- Discovery is nonrecursive and limited to 64 immediate `.srp` files.
- When present, `tests/` must be an ordinary directory inside the project. Each
  discovered `.srp` must be a regular file, not a symlink or directory.
- Module loads use the same project-root containment checks as the existing
  source loader. Out-of-root imports are rejected.
- Every test is subject to the interpreter's existing deterministic default
  execution, text, vector and captured-output budgets.
- No subprocess, registry, install hook or network lookup is introduced.
- Tests **do execute Scarp code** and may perform any capabilities available
  to that code. Only run test files you trust.
- Process stdin is never passed to tests; only an explicit validated sibling
  `.stdin` fixture can supply input. Ordinary program output is captured rather
  than mixed with the trusted PASS/FAIL result stream.
- No test-specific per-case timeout or custom CLI budget flags are available
  yet; these must be added in a separate reviewed change.

## Compatibility

The `scarp run FILE.srp`, `scarp exec FILE.srp`,
`scarp launch DIRECTORY` and `scarp verify DIRECTORY` commands
remain unchanged by this test runner. Existing `Scarp.project` files
are supported without conversion. No automated project discovery in
ancestor directories is performed.

## Optional per-test stdout and stderr fixtures (alpha.10 development)

Use sibling `tests/NAME.stdout` and `tests/NAME.stderr` files alongside
`tests/NAME.srp` to compare the selected streams. Each fixture is optional.
An empty fixture expects an empty stream. Both compare exact UTF-8 bytes,
including spaces and LF line endings. Keep expected bytes intact in version
control. Each fixture is limited to 1 MiB and must be a regular file within
the project root. List mode and filters keep their existing behavior.

An output mismatch reports the stream, zero-based byte offset, expected
length and actual length. Expected and actual bytes are omitted from
both JSON report versions. Project tests run without interactive prompts.

### Split a suite into deterministic CI shards

Use the same project snapshot and filter for every worker:

```text
scarp test --filter math --shard 1/3 .
scarp test --filter math --shard 2/3 .
scarp test --filter math --shard 3/3 .
```

The shard index starts at 1; the shard count must be between 1 and 64.
Scarp validates discovery for the entire suite, applies the optional filename
filter, sorts by filename, then assigns consecutive tests round-robin. For
example, with six filtered tests, shard 2/3 runs the second and fifth.
For a fixed snapshot every selected test belongs to exactly one shard.
Adding or removing a file can change later assignments, so run all shards
on the same revision. `--shard=2/3` is also accepted.

`--list` and both JSON report versions use the same selection. Counts describe
the selected shard, not the whole project, and the schemas are unchanged.
Empty shards succeed by default. Add `--require-tests` to make an empty
selection fail while still emitting its report.
