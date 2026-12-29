"""Convert Scarp schema-1 line-delimited diagnostics to SARIF 2.1.0.

The adapter never opens referenced source files or makes network requests.
It converts diagnostics, not the status of the compiler invocation.
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import quote

SCHEMA_URI = "https://docs.oasis-open.org/sarif/sarif/v2.1.0/os/schemas/sarif-schema-2.1.0.json"
MAX_LINE_BYTES = 256 * 1024
MAX_TOTAL_BYTES = 16 * 1024 * 1024
MAX_RECORDS = 10_000
MAX_COORDINATE = (1 << 53) - 1
SEVERITIES = {"error": "error", "warning": "warning", "note": "note"}


class DiagnosticError(ValueError):
    """The input does not match the supported schema or path policy."""


def require(condition, message):
    if not condition:
        raise DiagnosticError(message)


def field(obj, name):
    require(isinstance(obj, dict), f"expected an object containing {name}")
    require(name in obj, f"missing field: {name}")
    return obj[name]


def string(value, name, *, nonempty=False):
    require(isinstance(value, str), f"{name} must be a string")
    require(not nonempty or bool(value), f"{name} must not be empty")
    # Reject lone surrogates, including ones accepted by Python's JSON decoder.
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DiagnosticError(f"{name} contains an invalid Unicode scalar") from exc
    return value


def integer(value, name, lower):
    require(type(value) is int and lower <= value <= MAX_COORDINATE,
            f"{name} must be an integer from {lower} to {MAX_COORDINATE}")
    return value


def point(value, name):
    return (integer(field(value, "line"), f"{name}.line", 1),
            integer(field(value, "column"), f"{name}.column", 1))


def path_value(text, style, *, root_allowed=False):
    string(text, "path", nonempty=True)
    require("\x00" not in text, "path must not contain NUL")
    is_windows = bool(re.match(r"^[A-Za-z]:", text)) or text.startswith("\\\\")
    if is_windows or (style is PureWindowsPath and not text.startswith("/")):
        path = PureWindowsPath(text)
        require(not path.drive.startswith("\\\\"), "UNC and Windows device paths are unsupported")
        if path.anchor:
            require(path.is_absolute(), "Windows paths must be relative or fully drive-qualified")
    else:
        path = PurePosixPath(text)
        require(path.root != "//", "double-root POSIX paths are unsupported")
    require(root_allowed or len(path.parts) > int(path.is_absolute()), "path must refer to a file")
    require(".." not in path.parts, "parent traversal is not allowed in diagnostic paths")
    return path


def artifact_uri(text, root):
    style = type(root) if root is not None else (
        PureWindowsPath if sys.platform == "win32" else PurePosixPath
    )
    path = path_value(text, style)
    if path.is_absolute() and root is not None:
        require(type(path) is type(root), "source path and project root use different path styles")
        try:
            path = path.relative_to(root)
        except ValueError as exc:
            raise DiagnosticError("diagnostic path is outside the project root") from exc
        require(bool(path.parts), "diagnostic path equals the project root")
    if path.is_absolute():
        if isinstance(path, PureWindowsPath):
            tail = quote("/" + "/".join(path.parts[1:]), safe="/")
            return "file:///" + path.drive + tail
        return "file://" + quote(path.as_posix(), safe="/")
    # A leading scheme-like component (e.g. file:example.srp) must remain a
    # path, never become a URI with its own protocol. Encode percent signs too.
    return quote(path.as_posix(), safe="/")


def project_root(text):
    root = path_value(text, None, root_allowed=True)
    require(root.is_absolute(), "--root must be an absolute local path")
    return root


def physical_location(value, root):
    span = field(value, "span")
    require(isinstance(span, list) and len(span) == 2, "span must contain two byte offsets")
    first = integer(span[0], "span[0]", 0)
    last = integer(span[1], "span[1]", 0)
    require(last >= first, "span end precedes start")
    begin = point(field(value, "start"), "start")
    end = point(field(value, "end"), "end")
    require(end >= begin, "end position precedes start")
    return {
        "artifactLocation": {"uri": artifact_uri(field(value, "path"), root)},
        "region": {
            "startLine": begin[0], "startColumn": begin[1],
            "endLine": end[0], "endColumn": end[1],
            # Retain Scarp's original byte range independently of SARIF columns.
            "properties": {"scarpUtf8ByteSpan": [first, last]},
        },
    }


def location_or_none(value, root):
    return None if value is None else physical_location(value, root)


def convert_record(record, root):
    integer(field(record, "schema_version"), "schema_version", 1)
    require(record["schema_version"] == 1, "unsupported Scarp diagnostic schema")
    require(field(record, "span_encoding") == "utf-8-bytes", "unsupported span encoding")
    require(field(record, "column_encoding") == "unicode-scalar", "unsupported column encoding")
    base = field(record, "position_base")
    require(type(base) is int and base == 1, "unsupported position base")
    severity = string(field(record, "severity"), "severity")
    require(severity in SEVERITIES, f"unsupported severity: {severity!r}")
    result = {
        "level": SEVERITIES[severity],
        "message": {"text": string(field(record, "message"), "message", nonempty=True)},
    }
    code = field(record, "code")
    if code is not None:
        result["ruleId"] = string(code, "code", nonempty=True)
    primary = location_or_none(field(record, "primary"), root)
    if primary is not None:
        result["locations"] = [{"physicalLocation": primary}]
    related = field(record, "related")
    require(isinstance(related, list), "related must be an array")
    if related:
        locations = []
        for index, entry in enumerate(related, 1):
            item = {
                "id": index,
                "message": {"text": string(field(entry, "message"), "related message")},
            }
            physical = location_or_none(field(entry, "location"), root)
            if physical is not None:
                item["physicalLocation"] = physical
            locations.append(item)
        result["relatedLocations"] = locations
    help_text = field(record, "help")
    if help_text is not None:
        result["properties"] = {"scarpHelp": string(help_text, "help")}
    return result


def reject_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def reject_constant(value):
    raise DiagnosticError(f"{value} is not valid JSON")


@dataclass
class Budget:
    remaining_bytes: int = MAX_TOTAL_BYTES
    remaining_records: int = MAX_RECORDS

    def spend_bytes(self, count):
        require(count <= self.remaining_bytes, "diagnostics exceed the total byte limit")
        self.remaining_bytes -= count

    def spend_record(self):
        require(self.remaining_records > 0, "diagnostics exceed the record limit")
        self.remaining_records -= 1


def read_results(stream, label, root, budget):
    line_number = 0
    while raw := stream.readline(MAX_LINE_BYTES + 1):
        line_number += 1
        try:
            require(len(raw) <= MAX_LINE_BYTES, "diagnostic exceeds the per-line byte limit")
            budget.spend_bytes(len(raw))
            if not raw.strip():
                continue
            budget.spend_record()
            record = json.loads(raw.decode("utf-8"), object_pairs_hook=reject_duplicate_keys,
                                parse_constant=reject_constant)
            yield convert_record(record, root)
        except (ValueError, RecursionError) as exc:
            raise DiagnosticError(f"{label}:{line_number}: {exc}") from exc


def document(results):
    rule_ids = sorted({result["ruleId"] for result in results if "ruleId" in result})
    rule_indexes = {rule_id: index for index, rule_id in enumerate(rule_ids)}
    indexed = [
        {**result, "ruleIndex": rule_indexes[result["ruleId"]]}
        if "ruleId" in result else result
        for result in results
    ]
    return {
        "$schema": SCHEMA_URI,
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {"name": "Scarp", "rules": [{"id": key} for key in rule_ids]}},
            "columnKind": "unicodeCodePoints",
            "results": indexed,
        }],
    }


def main(argv=None, *, stdin=None, stdout=None, stderr=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", nargs="*", default=["-"],
                        help="UTF-8 diagnostic files (default: stdin; '-' also means stdin)")
    parser.add_argument("--root", metavar="ABSOLUTE_PATH",
                        help="emit project-relative URIs; reject outside-root diagnostics")
    options = parser.parse_args(argv)
    stdin = sys.stdin.buffer if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    budget = Budget()
    results = []
    try:
        root = project_root(options.root) if options.root is not None else None
        require(options.input.count("-") <= 1, "stdin may be read only once")
        for name in options.input:
            if name == "-":
                results.extend(read_results(stdin, "<stdin>", root, budget))
            else:
                with Path(name).open("rb") as stream:
                    results.extend(read_results(stream, name, root, budget))
        # Format only after all records validate. A malformed final input must
        # never leave apparently valid but incomplete SARIF on stdout.
        stdout.write(json.dumps(document(results), ensure_ascii=True, indent=2) + "\n")
    except (DiagnosticError, OSError) as exc:
        print(f"scarp-diagnostic-sarif: {exc}", file=stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
