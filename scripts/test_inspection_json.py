"""Independent JSON/schema/source-span checks against a built development CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

EXECUTABLE = None
ROOT = Path(__file__).resolve().parents[1]

def invoke(*arguments, cwd=ROOT):
    return subprocess.run([str(EXECUTABLE), *arguments], cwd=cwd, capture_output=True, check=False)

class InspectionJsonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if EXECUTABLE is None:
            raise unittest.SkipTest("pass the built Scarp executable to this script")

    def parse(self, *arguments, cwd=ROOT):
        result = invoke("modules", "--json", *arguments, cwd=cwd)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8"))
        self.assertEqual(result.stderr, b"")
        self.assertTrue(result.stdout.endswith(b"\n"))
        return json.loads(result.stdout)

    def test_complete_graph_and_file_local_spans(self):
        obj = self.parse("examples/constant_expressions.srp")
        self.assertEqual(set(obj), {"schema_version", "entry", "modules", "constant_dependencies"})
        self.assertEqual((obj["schema_version"], obj["entry"]), (1, 0))
        modules = obj["modules"]
        self.assertEqual([module["id"] for module in modules], [0, 1, 2])
        sources = [(ROOT / module["path"]).read_bytes() for module in modules]
        def token(source, span):
            start, end = span
            self.assertTrue(0 <= start <= end <= len(sources[source]))
            return sources[source][start:end].decode("utf-8")
        for module in modules:
            source = module["id"]
            for record in module["imports"]:
                self.assertEqual(token(source, record["path_span"]), '"' + record["path"] + '"')
                self.assertEqual(token(source, record["alias_span"]), record["alias"])
                self.assertTrue(token(source, record["span"]).startswith("import "))
            self.assertEqual(module["dependencies"], list(dict.fromkeys(record["target"] for record in module["imports"])))
            for symbol in module["symbols"]:
                self.assertEqual(token(source, symbol["span"]), symbol["name"])
                self.assertNotIn("value", symbol)
                for parameter in symbol.get("parameters", []):
                    self.assertEqual(token(source, parameter["span"]), parameter["name"])
                    self.assertIsInstance(parameter["has_default"], bool)
                    self.assertNotIn("default", parameter)
        self.assertGreater(len(obj["constant_dependencies"]), 0)
        for edge in obj["constant_dependencies"]:
            self.assertTrue(token(edge["source"], edge["declaration"]).isidentifier())
            self.assertTrue(token(edge["target"], edge["target_declaration"]).isidentifier())
            if edge["source"] != edge["target"]:
                self.assertIn(".", token(edge["source"], edge["span"]))

    def test_unicode_crlf_and_dash_paths(self):
        with tempfile.TemporaryDirectory(prefix="scarp-json-") as folder:
            path = Path(folder) / "-caf\u00e9.srp"
            path.write_bytes('// caf\u00e9 \U0001f30d\r\npub bind answer: integer=6*7;'.encode("utf-8"))
            obj = self.parse("--", path.name, cwd=folder)
            module = obj["modules"][0]
            self.assertEqual(module["path"], path.name)
            symbol = module["symbols"][0]
            self.assertEqual(path.read_bytes()[slice(*symbol["span"])], b"answer")

    def test_failed_source_has_no_partial_json(self):
        result = invoke("modules", "--json", "tests/fixtures/constants/division.srp")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, b"")
        self.assertTrue(result.stderr.startswith(b"error[E0008]"))

    def test_fixed_array_inventory_and_downstream_schema_selection(self):
        inventories = [
            self.parse("examples/inspection_json.srp"),
            self.parse("examples/tuples.srp"),
            self.parse("examples/fixed_arrays.srp"),
        ]
        self.assertEqual([obj["schema_version"] for obj in inventories], [1, 2, 3])
        modules = inventories[2]["modules"]
        self.assertEqual(len(modules), 1)
        module = modules[0]
        source = (ROOT / module["path"]).read_bytes()
        self.assertEqual(len(module["symbols"]), 1)
        function = module["symbols"][0]
        self.assertEqual(source[slice(*function["span"])], b"labels")
        self.assertEqual(function["result"], "array<string, 2>")
        parameter = function["parameters"][0]
        self.assertEqual(source[slice(*parameter["span"])], b"values")
        self.assertEqual(parameter["type"], "array<string, 2>")
        self.assertTrue(parameter["has_default"])

    def test_type_introspection_package_fixture_keeps_generic_schema_and_spans(self):
        path = ROOT / "examples/type_introspection.srp"
        inventory = self.parse(str(path))
        self.assertEqual((inventory["schema_version"], inventory["entry"]), (2, 0))
        module, = inventory["modules"]
        self.assertEqual(module["id"], 0)
        describe, = [
            item for item in module["symbols"]
            if item["name"] == "describe" and item["kind"] == "function"
        ]
        self.assertEqual(describe["result"], "string")
        parameter, = describe["parameters"]
        type_parameter, = describe["type_parameters"]
        self.assertEqual((parameter["name"], parameter["type"]), ("value", "T"))
        self.assertEqual(type_parameter["name"], "T")
        self.assertIn("constraint", type_parameter)
        self.assertIsNone(type_parameter["constraint"])
        raw = path.read_bytes()
        self.assertEqual(raw[slice(*parameter["span"])], b"value")
        self.assertEqual(raw[slice(*type_parameter["span"])], b"T")

    def test_type_of_does_not_upgrade_primitive_inventory_schema(self):
        with tempfile.TemporaryDirectory(prefix="scarp-type-of-primitive-") as folder:
            root = Path(folder)
            (root / "primitive.srp").write_text(
                "pub pure funcra describe(value: integer) -> string { "
                "return type_of([array: value]); } print(describe(1));",
                encoding="utf-8",
            )
            inventory = self.parse("primitive.srp", cwd=root)
        self.assertEqual((inventory["schema_version"], inventory["entry"]), (1, 0))
        describe, = inventory["modules"][0]["symbols"]
        self.assertEqual(describe["result"], "string")
        self.assertEqual(describe["parameters"][0]["type"], "integer")
        self.assertNotIn("type_parameters", describe)
        self.assertEqual(self.parse("examples/hello.srp")["schema_version"], 1)

    def test_structured_signatures_and_nominal_symbols_keep_file_local_spans(self):
        with tempfile.TemporaryDirectory(prefix="scarp-structured-json-") as folder:
            root = Path(folder)
            entry = root / "main.srp"
            library = root / "library.srp"
            entry.write_bytes(b'import "library.srp" as lib;\r\nprint(1 / 0);\r\n')
            prefix = '// café 🌍\r\n'.encode("utf-8")
            signature = (
                b'pub pure funcra same(values: map<string, list<integer>>)'
                b' -> map<string, list<integer>> { return values; }\r\n'
            )
            library.write_bytes(prefix + signature)
            inventory = self.parse(entry.name, cwd=root)
            self.assertEqual(inventory["schema_version"], 3)
            same, = inventory["modules"][1]["symbols"]
            self.assertEqual(same["result"], "map<string, list<integer>>")
            self.assertEqual(same["parameters"][0]["type"], same["result"])

            record = b'pub record Entry { count: integer, title: string }\r\n'
            library.write_bytes(prefix + record + signature)
            self.assertEqual(self.parse(entry.name, cwd=root)["schema_version"], 4)

            variant = b'pub variant Update { Idle, Ready(option<record Entry>) }\r\n'
            library.write_bytes(prefix + record + variant + signature)
            inventory = self.parse(entry.name, cwd=root)
            self.assertEqual(inventory["schema_version"], 5)
            symbols = {s["name"]: s for s in inventory["modules"][1]["symbols"]}
            self.assertEqual(symbols["Entry"]["fields"], [
                {"name": "count", "type": "integer"},
                {"name": "title", "type": "string"},
            ])
            self.assertEqual(symbols["Update"]["cases"], [
                {"name": "Idle", "payload": None},
                {"name": "Ready", "payload": "variant option<record Entry>"},
            ])
            generated = symbols["option<record Entry>"]
            self.assertFalse(generated["public"])
            self.assertEqual(generated["cases"], [
                {"name": "None", "payload": None},
                {"name": "Some", "payload": "record Entry"},
            ])
            source_bytes = library.read_bytes()
            for symbol, token in (
                (symbols["Entry"], b"Entry"),
                (symbols["Update"], b"Update"),
                (symbols["same"], b"same"),
                (symbols["same"]["parameters"][0], b"values"),
                (generated, b"option"),
            ):
                self.assertEqual(source_bytes[slice(*symbol["span"])], token)

    def test_json_is_repeatable_and_old_text_mode_still_works(self):
        first = invoke("modules", "--json", "examples/inspection_json.srp")
        second = invoke("modules", "--json", "examples/inspection_json.srp")
        self.assertEqual(first.returncode, 0)
        self.assertEqual(first.stdout, second.stdout)
        text = invoke("modules", "examples/inspection_json.srp")
        self.assertTrue(text.stdout.startswith(b"modules: 1, imports: 0\n"))

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python test_inspection_json.py <scarp executable>")
    EXECUTABLE = Path(sys.argv.pop()).resolve()
    unittest.main()
