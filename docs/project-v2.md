# Declarative Scarp projects

Scarp v0.0.6-alpha.8 includes declarative project manifests.

Scarp's new project manifest is **`scarp.project`**, a compact,
declarative format designed for Scarp. It is not TOML, JSON, Rust code, or
executable Scarp source. Reading a manifest never evaluates source code,
opens a network connection, runs dependency scripts, or installs packages.

## Quick start

```sh
scarp init hello
scarp verify hello
scarp run hello
```

From inside `hello`, run `scarp verify`, `scarp run`, or `scarp project info`
with no directory argument. Options do not require a path: for example,
`scarp verify --diagnostic-format=json` and `scarp run --max-steps 2000000`
still select the current directory's manifest. The [calculator example](../examples/projects/calculator/README.md)
shows a project with source imports, tests, and a per-test input fixture.

The generated directory contains:

```text
hello/
├── scarp.project
├── src/
│   └── main.srp
├── tests/
├── examples/
├── README.md
└── .gitignore
```

Both `init` and the updated `create` require a *new* directory and refuse to overwrite even an empty
existing directory. Neither initializes the current directory in this
implementation. The parent directory must already exist. Successful
initialization produces a source file compiled by the actual interpreter,
not example pseudocode.

## Manifest example

```text
project "hello" {
    version: "0.1.0"
    entry: "src/main.srp"
    type: "application"
    dependencies {}
}
```

## Grammar (v2)

The following EBNF is normative for this development format:

```ebnf
manifest      = "project", string, "{", { field }, "}", EOF ;
field         = "version", ":", string
              | "entry", ":", string
              | "type", ":", string
              | "dependencies", "{", "}" ;
string        = '"', { unicode-character | '\"' | '\\' }, '"' ;
```

The lexer ignores Unicode-independent ASCII whitespace and line comments
beginning with `//` outside strings. LF, CRLF, and CR terminate line
comments and each counts as one line break in diagnostics. Unescaped
newlines inside strings are illegal. The two supported escape sequences are quote (`\"`) and backslash
(`\\`); no variables, interpolation, environment substitution, expression
evaluation, or arbitrary user-defined grammar rules are available.

The `version`, `entry`, and `type` fields must occur exactly once each.
Their ordering is not significant. `dependencies {}` is optional; a
nonempty dependencies block is currently rejected with an explicit error.
Other fields and duplicate fields are errors, not silently ignored.

### Field validation

- Project name: 1–96 UTF-8 bytes, no leading/trailing whitespace,
  control characters, colon, or path separator.
- Version: semantic version `MAJOR.MINOR.PATCH`, with optional
  `-PRERELEASE` and `+BUILD` identifiers; canonical nonnegative
  components, no leading zeroes in numeric core/prerelease identifiers.
- Entry: a nonempty relative path of at most 512 UTF-8 bytes ending in
  `.srp`; forward slashes only, no empty, `.` or `..` components,
  drive prefixes, backslashes, colon, or control characters.
- Type: currently the literal `application`.
- Maximum manifest size: 4096 bytes; UTF-8 required. A single optional
  leading UTF-8 byte order mark (BOM) is ignored for both manifest formats
  and counts towards the raw byte limit.

The resolver canonicalizes the project directory and entry path, rejects
manifest symlinks, and rejects an entry symlink that resolves outside the
project root. It does not search ancestor directories or silently adopt
an outside source file. When you run, verify or inspect a project, imports
are relative to the source file that declares them, but are bounded by the
project root. For example, `src/main.srp` may import `../shared/util.srp`
within the project. Parent traversal and symlinks may not escape the root.
Passing `src/main.srp` directly instead of the project directory continues
to use `src/` as the standalone source boundary.

Errors report the manifest's approximate `line:column` for lexical or
syntactic failures and maintain the compiler's established exit status and
schema-v1 JSON error envelope when requested with
`--diagnostic-format=json`. Both manifest formats recognize LF, CRLF and
bare CR line endings. Manifest syntax and field errors include a `primary` location with the relative manifest name and byte span in the
original UTF-8 file, including any BOM. CRLF, LF, and CR are each treated
as line breaks; columns count Unicode scalars. Filesystem and invalid UTF-8
errors do not have a primary source location.

## CLI behavior

| Command | Behavior |
| --- | --- |
| `scarp init DIRECTORY` | Create a fresh v2 project; no overwrite |
| `scarp run DIRECTORY` | Execute declared project entry using existing interpreter |
| `scarp run` | Execute the project in the current directory |
| `scarp verify DIRECTORY` | Compile and type-check project without runtime execution |
| `scarp inspect tokens DIRECTORY` | Show tokens in the manifest entry without following imports |
| `scarp inspect ast DIRECTORY` | Parse the manifest entry without following imports or type-checking |
| `scarp test [DIRECTORY]` | Execute nonrecursive `tests/*.srp` test programs  |
| `scarp project info [OPTIONS] [DIRECTORY]` | Display read-only, validated project metadata  |
| `scarp launch DIRECTORY` | Existing explicit project command, now resolves both manifests |
| `scarp create DIRECTORY` | Development branch: same lowercase v2 scaffold as `init` |
| `scarp run FILE.srp` | Retained single-file interpreter workflow |
| `scarp exec FILE.srp` | Retained canonical explicit source execution |

`run` uses the existing execution budgets, stdout/stderr conventions, and
runtime diagnostics. `verify` does not execute application statements
or create output artifacts. A malformed manifest fails before any
application output is produced.

## Migration and compatibility

Old projects continue using `Scarp.project`:

```text
scarp-project: 1
name: legacy
entry: src/main.srp
```

This legacy manifest is still read with its original strict field order.
Existing legacy manifests, `launch` and project-directory `verify` remain
supported. Development-branch `create` now uses the same v2 scaffold as
`init`; older published binaries retain their previous behavior. On case-insensitive filesystems the two filenames may refer to
the same file; the reader identifies legacy format by its header rather
than relying on filename capitalization.

For a planned migration, create a new `scarp.project` file containing
the declarative fields, verify it, then stop using the old manifest. On
case-sensitive filesystems where both names exist, the lower-case v2
name takes precedence; avoid shipping both manifests.

## Not implemented

No package registry, dependency resolution, lockfile, remote installation,
`scarp fmt` formatting, native build or source
workspace discovery is added here. The empty dependencies block reserves
syntax without pretending those features work. The separate [project test
runner](project-testing.md) defines the `scarp test`
workflow. The separate [project information command](project-info.md)
provides read-only metadata inspection. Broader standard-library and tooling features require independent,
tested development slices.

CI must pass on Windows, Linux, macOS and Rust 1.74 before this format can
be considered ready for merge. This change does not publish a release.
