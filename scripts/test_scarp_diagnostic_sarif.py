"""Contract tests for the dependency-free Scarp SARIF adapter."""

import copy
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import scarp_diagnostic_sarif as adapter


def location(path="src/example.srp"):
    return {
        "path": path,
        "span": [4, 8],
        "start": {"line": 1, "column": 3},
        "end": {"line": 1, "column": 4},
    }


def diagnostic(code="E0015", primary=None):
    return {
        "schema_version": 1,
        "severity": "error",
        "code": code,
        "message": "Type mismatch: expected integer",
        "position_base": 1,
        "span_encoding": "utf-8-bytes",
        "column_encoding": "unicode-scalar",
        "primary": primary,
        "related": [],
        "help": None,
    }


def records(*items):
    return b"".join((json.dumps(item) + "\n").encode("utf-8") for item in items)


def invoke(data=b"", args=()):
    output, errors = io.StringIO(), io.StringIO()
    result = adapter.main(args, stdin=io.BytesIO(data), stdout=output, stderr=errors)
    return result, output.getvalue(), errors.getvalue()


class AdapterTests(unittest.TestCase):
    def assert_valid(self, data, args=()):
        status, out, err = invoke(data, args)
        self.assertEqual((status, err), (0, ""))
        return json.loads(out)

    def assert_invalid(self, data, fragment, args=()):
        status, output, errors = invoke(data, args)
        self.assertEqual((status, output), (2, ""))
        self.assertIn(fragment, errors)

    def test_sarif_coordinates_are_unicode_and_endpoints_stay_half_open(self):
        p = location("src/#test%1?.srp")
        p["end"] = {"line": 2, "column": 1}
        data = self.assert_valid(records(diagnostic(primary=p)))
        self.assertEqual(data["version"], "2.1.0")
        run, = data["runs"]
        self.assertEqual(run["columnKind"], "unicodeCodePoints")
        result, = run["results"]
        where, = result["locations"]
        self.assertEqual(where["physicalLocation"], {
            "artifactLocation": {"uri": "src/%23test%251%3F.srp"},
            "region": {
                "startLine": 1,
                "startColumn": 3,
                "endLine": 2,
                "endColumn": 1,
                "properties": {"scarpUtf8ByteSpan": [4, 8]},
            },
        })

    def test_rule_indexes_are_deterministic_and_locationless_errors_stay_locationless(self):
        first = diagnostic("E0099", location())
        first.update(related=[
            {"location": location("library.srp"), "message": "related occurrence"},
            {"location": None, "message": "note without file"},
        ], help="Change the declared type.")
        second = diagnostic(None)
        second["message"] = 'invalid usage \t"argument"\ntry again'
        third = diagnostic("E0001", location())
        run, = self.assert_valid(records(first, second, third, first))["runs"]
        self.assertEqual(run["tool"]["driver"]["rules"], [{"id": "E0001"}, {"id": "E0099"}])
        first, second, third, fourth = run["results"]
        self.assertEqual(first, fourth)
        self.assertEqual(first["ruleIndex"], 1)
        self.assertEqual(third["ruleIndex"], 0)
        self.assertNotIn("ruleId", second)
        self.assertNotIn("ruleIndex", second)
        self.assertNotIn("locations", second)
        self.assertEqual(second["message"]["text"], 'invalid usage \t"argument"\ntry again')
        self.assertEqual(first["properties"]["scarpHelp"], "Change the declared type.")
        related = first["relatedLocations"]
        self.assertEqual([item["id"] for item in related], [1, 2])
        self.assertEqual(related[0]["physicalLocation"]["artifactLocation"]["uri"], "library.srp")
        self.assertNotIn("physicalLocation", related[1])

    def test_windows_and_posix_roots_and_scheme_like_names(self):
        cases = [
            (r"C:\Work Space\Pkg\src\Å #.srp", r"c:\work space\pkg", "src/%C3%85%20%23.srp"),
            ("/work/a#b.srp", "/work", "a%23b.srp"),
            ("/work/a#b.srp", "/", "work/a%23b.srp"),
            ("src/https:example.srp", "/work", "src/https%3Aexample.srp"),
            ("https:example.srp", "/work", "https%3Aexample.srp"),
        ]
        for path, root, uri in cases:
            with self.subTest(path=path, root=root):
                run, = self.assert_valid(records(diagnostic(primary=location(path))),
                                         ["--root", root])["runs"]
                where = run["results"][0]["locations"][0]["physicalLocation"]
                self.assertEqual(where["artifactLocation"]["uri"], uri)
        self.assertEqual(adapter.artifact_uri(r"C:\a b.srp", None), "file:///C:/a%20b.srp")
        self.assertEqual(adapter.artifact_uri("/home/a♥.srp", None), "file:///home/a%E2%99%A5.srp")
        self.assertEqual(adapter.artifact_uri("x/%2e%2e/a.srp", PurePosixPath("/root")),
                         "x/%252e%252e/a.srp")

    def test_traversal_outside_root_windows_ambiguous_and_unc_are_rejected(self):
        cases = [
            ("src/../../a.srp", "/work", "traversal"),
            ("/work2/file.srp", "/work", "outside"),
            (r"D:\x.srp", r"C:\work", "outside"),
            (r"C:relative.srp", r"C:\work", "fully drive-qualified"),
            (r"\relative.srp", r"C:\work", "fully drive-qualified"),
            (r"\\server\share\x.srp", r"C:\work", "UNC"),
            ("/work", "/work", "equals"),
            ("a\0.srp", "/work", "NUL"),
        ]
        for path, root, message in cases:
            with self.subTest(path=path):
                self.assert_invalid(records(diagnostic(primary=location(path))),
                                    message, ["--root", root])
        self.assert_invalid(b"", "must be an absolute local path", ["--root", "relative"])

    def test_unsupported_metadata_and_malformed_byte_ranges_are_rejected(self):
        original = diagnostic(primary=location())
        for key, replacement, fragment in [
            ("schema_version", 2, "unsupported Scarp"),
            ("schema_version", True, "integer"),
            ("span_encoding", "utf-16", "span encoding"),
            ("column_encoding", "bytes", "column encoding"),
            ("position_base", True, "position base"),
            ("severity", "fatal", "severity"),
            ("message", "", "must not be empty"),
        ]:
            with self.subTest(key=key, replacement=replacement):
                self.assert_invalid(records({**original, key: replacement}), fragment)
        for part, value, fragment in [
            ("span", [8, 4], "span end precedes"),
            ("span", [False, 7], "span[0] must be an integer"),
            ("span", [1 << 54, 1 << 54], "span[0] must be an integer"),
            ("span", [8], "two byte offsets"),
            ("end", {"line": 0, "column": 5}, "end.line must be an integer"),
            ("end", {"line": 1, "column": 1}, "end position precedes"),
        ]:
            with self.subTest(part=part, value=value):
                bad = copy.deepcopy(original)
                bad["primary"][part] = value
                self.assert_invalid(records(bad), fragment)

    def test_malformed_trailing_input_never_emits_partial_sarif(self):
        good = records(diagnostic())
        for rest, fragment in [
            (b'{"schema_version":1,"schema_version":1}\n', "duplicate JSON key"),
            (b'{"schema_version":NaN}\n', "not valid JSON"),
            (b'[]\n', "expected an object"),
            (b'\xff\n', "invalid start byte"),
            (records(diagnostic() | {"message": "\ud800"}), "invalid Unicode scalar"),
        ]:
            with self.subTest(fragment=fragment):
                self.assert_invalid(good + rest, "<stdin>:2:")
                self.assert_invalid(good + rest, fragment)
        self.assertEqual(self.assert_valid(b" \r\n\t\n")["runs"][0]["results"], [])

    def test_record_and_line_budgets_are_finite(self):
        with patch.object(adapter, "Budget", side_effect=lambda: original_budget(4096, 1)):
            self.assert_invalid(records(diagnostic(), diagnostic()), "record limit")
        with patch.object(adapter, "MAX_LINE_BYTES", 32):
            self.assert_invalid(records(diagnostic()), "per-line byte limit")
        with patch.object(adapter, "Budget", side_effect=lambda: original_budget(30, 10)):
            self.assert_invalid(records(diagnostic()), "total byte limit")

    def test_file_inputs_and_stdin_share_order_and_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.diags"
            last = Path(directory) / "last.diags"
            first.write_bytes(records(diagnostic("first")))
            last.write_bytes(records(diagnostic("last")))
            args = [str(first), "-", str(last)]
            run, = self.assert_valid(records(diagnostic("stdin")), args)["runs"]
            self.assertEqual([row["ruleId"] for row in run["results"]], ["first", "stdin", "last"])
            self.assert_invalid(b"", "only once", ["-", "-"])
            self.assert_invalid(b"", "missing.diags", [str(last.parent / "missing.diags")])


original_budget = adapter.Budget


@unittest.skipUnless(os.environ.get("SCARP_TEST_BIN"), "set SCARP_TEST_BIN to test the built compiler")
class ActualCompilerTests(unittest.TestCase):
    def test_compiler_unicode_crlf_error_maps_to_same_region(self):
        binary = str(Path(os.environ["SCARP_TEST_BIN"]).resolve(strict=True))
        with tempfile.TemporaryDirectory() as directory:
            name = "native #unicode.srp"
            path = Path(directory) / name
            source = '// \u00e9 \U0001f30d\r\nbind bad: integer = "wrong";\r\n'.encode()
            path.write_bytes(source)
            run = subprocess.run(
                [binary, "check", "--diagnostic-format=json", name],
                cwd=directory, capture_output=True, timeout=20,
            )
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertEqual(run.stdout, b"")
        raw, = run.stderr.splitlines()
        emitted = json.loads(raw)
        status, sarif, errors = invoke(run.stderr, ["--root", directory])
        self.assertEqual((status, errors), (0, ""))
        result, = json.loads(sarif)["runs"][0]["results"]
        self.assertEqual(result["ruleId"], emitted["code"])
        physical = result["locations"][0]["physicalLocation"]
        self.assertEqual(physical["artifactLocation"]["uri"], "native%20%23unicode.srp")
        begin, end = physical["region"]["properties"]["scarpUtf8ByteSpan"]

        def oracle(byte_index):
            prefix = source[:byte_index].decode("utf-8").split("\n")
            return len(prefix), len(prefix[-1].rstrip("\r")) + 1

        region = physical["region"]
        self.assertEqual((region["startLine"], region["startColumn"]), oracle(begin))
        self.assertEqual((region["endLine"], region["endColumn"]), oracle(end))
        self.assertGreater(end, begin)
        self.assertIn(b'"wrong"', source[begin:end])


if __name__ == "__main__":
    unittest.main()
