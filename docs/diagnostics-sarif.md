# Exporting Scarp JSON diagnostics as SARIF

Scarp writes schema-1 JSON diagnostics one object per line on stderr when
`--diagnostic-format=json` is used. The dependency-free
`scripts/scarp_diagnostic_sarif.py` adapter turns those records into a
SARIF 2.1.0 report for local review or CI systems that consume SARIF. It
does not run the compiler, open files named in diagnostics, or upload reports.

Run a check and save the JSON diagnostics:

```sh
scarp check --diagnostic-format=json src/main.srp 2> diagnostics.ndjson
python scripts/scarp_diagnostic_sarif.py --root "$PWD" diagnostics.ndjson > diagnostics.sarif
```

For PowerShell, use PowerShell 7.4 or later to preserve native byte
redirection, or save stderr with another byte-preserving runner. Use an
absolute path with `--root`. If a compiler invocation fails, record its
exit status before invoking the adapter. A successful conversion does not
mean the compiler check succeeded. With no inputs, or when one input is
`-`, the adapter reads stdin. Multiple files are processed in argument order.

## Mapping

| Scarp input | SARIF output |
| --- | --- |
| Error code and severity | Rule ID, rule index, and result level |
| Primary span | Physical location and half-open text region |
| Related span and message | Related location and message, retaining order |
| Missing source location | No fabricated file or region |
| Help string | Result property `scarpHelp` |
| UTF-8 byte interval | Region property `scarpUtf8ByteSpan` |

Columns use Unicode code points, not UTF-16 offsets or display widths.
The conversion preserves both one-based positions and the independent
zero-based UTF-8 interval. A combining mark, tab, or supplementary-plane
character is not reinterpreted by the adapter.

With `--root`, absolute paths inside that project become relative URI
references. Paths outside the root, parent components, drive-relative paths,
UNC paths, and Windows device paths are refused. Special characters in local
filenames are URI-encoded; a filename cannot become a URI scheme. No
symlinks are resolved or source contents read. Without a root, a fully
qualified local path becomes a file URI and can expose the local checkout
path if a report is later shared. Use the root option for portable reports.

Unsupported schema metadata, duplicate JSON keys, malformed UTF-8, malformed
ranges, and configured input limits produce an error on stderr and exit
status 2. No report is written for invalid input, including a malformed
record after valid records. Empty inputs produce an empty report. Limits are
256 KiB per record line, 16 MiB total across inputs, and 10,000 records.

To run the converter contract tests and optional real CLI check:

```sh
python -m unittest discover -s scripts -p test_scarp_diagnostic_sarif.py
SCARP_TEST_BIN=/absolute/path/to/scarp python -m unittest discover -s scripts -p test_scarp_diagnostic_sarif.py
```

PowerShell equivalent for setting the executable path:
`$env:SCARP_TEST_BIN = 'C:\path\to\scarp.exe'`.

The format follows the [OASIS SARIF 2.1.0 specification](https://docs.oasis-open.org/sarif/sarif/v2.1.0/os/sarif-v2.1.0-os.html).
