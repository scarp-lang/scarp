# Read-only project information

`scarp project info` is available in Scarp v0.0.6-alpha.8 and supports both
declarative and legacy project manifests.

## Inspect a project

```sh
scarp project info
scarp project info calculator
scarp project info --json calculator
scarp guide project
```

Without a directory, the command inspects the current working directory.
It reads the manifest using the same bounded, strictly validated reader
used by `scarp run`, `scarp launch` and `scarp verify`. The configured
entry must exist, be a regular `.srp` file, and resolve inside the
canonical project directory. A symlinked manifest is rejected, as is an
entrypoint symlink escaping the project root.

This command **never executes application code**, installs dependencies,
loads imported source files, compiles the module graph, or writes build
artifacts. It reports only validated manifest declarations and the
configured entry label, not inferred program capabilities.

The text format for a version-2 project looks like:

```text
Name: calculator
Version: 0.1.0
Type: application
Manifest: scarp.project (v2)
Entry: src/main.srp
```

## Machine-readable output

The `--json` option prints exactly one JSON object followed by a newline.
Schema version 1 uses the following keys:

```json
{
  "schema_version": 1,
  "name": "calculator",
  "version": "0.1.0",
  "type": "application",
  "entry": "src/main.srp",
  "manifest": "scarp.project",
  "format": "v2"
}
```

- `schema_version` is the output contract version, currently `1`.
- `name` is the validated project name, including international text.
- `version` is the declared semantic version, or JSON `null` for legacy v1.
- `type` is currently `application`; library manifests are not supported.
- `entry` is the declared relative source path, not an absolute host path.
- `manifest` is `scarp.project` or `Scarp.project`, by format.
- `format` is `v2` or `legacy-v1`.

The encoder escapes quotes, backslashes and control characters, preserving
valid Unicode. The JSON layout is deterministic and does not expose the
canonical host path. Unknown fields are **not** silently discarded.
A legacy project returns:

```json
{"schema_version":1,"name":"legacy","version":null,"type":"application","entry":"src/main.srp","manifest":"Scarp.project","format":"legacy-v1"}
```

### Selected manifest lookup spelling (schema 2)

Use `scarp project info --json=v2 [DIRECTORY]` when a tool needs to read the
same manifest the command opened. Schema 2 retains all schema-1 fields and
adds `selected_manifest`, the validated root-relative lookup spelling.
`manifest` remains the canonical spelling associated with the parsed format.

For example, a version-2 manifest saved as `Scarp.project` on a
case-sensitive filesystem yields `format: "v2"`, `manifest: "scarp.project"`,
and `selected_manifest: "Scarp.project"`. On case-insensitive filesystems
the preferred lowercase lookup can refer to the same file; in that case the
field shows the lowercase lookup spelling, not a claim about on-disk case.
The preferred lookup still wins when distinct files exist, and an invalid
preferred manifest is never replaced by the fallback. No directory inventory
or absolute host path is included. The text form and plain `--json` remain
unchanged.

## Errors and compatibility

For invalid project metadata, missing entries or unsafe paths, the command
returns status 1, reports a message to stderr, and writes **no JSON stdout**.
Incorrect command usage returns status 2. With `--json`, these errors
still use human-readable stderr; JSON formatting currently applies only
to successful metadata. Commands such as `scarp run`, `scarp verify`,
`scarp test`, `scarp init` and `scarp launch` retain their interfaces.
