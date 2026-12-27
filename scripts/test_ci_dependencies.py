import copy
import unittest
from ci_dependencies import validate


class DependencyPolicyTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {"workspace_members": ["local"], "packages": [
            {"id": "local", "name": "scarp", "version": "0.1.0",
             "source": None, "dependencies": []}
        ]}
        self.lock = {"package": [{"name": "scarp", "version": "0.1.0"}]}

    def test_clean(self):
        self.assertEqual(validate(self.metadata, self.lock), [])

    def test_optional_target_dev_dependency(self):
        for kind in (None, "dev", "build"):
            with self.subTest(kind=kind):
                metadata = copy.deepcopy(self.metadata)
                metadata["packages"][0]["dependencies"].append({
                    "name": "outside", "source": "registry+example", "path": None,
                    "optional": True, "kind": kind, "target": "cfg(windows)"})
                self.assertTrue(validate(metadata, self.lock))

    def test_external_path_dependency(self):
        self.metadata["packages"][0]["dependencies"].append({
            "name": "outside", "path": "/external", "source": None})
        self.assertTrue(validate(self.metadata, self.lock))

    def test_extra_lock_package(self):
        self.lock["package"].append({"name": "external", "version": "1.0.0"})
        self.assertTrue(validate(self.metadata, self.lock))

    def test_registry_source(self):
        self.lock["package"][0]["source"] = "registry+example"
        self.assertTrue(validate(self.metadata, self.lock))

    def test_missing_metadata(self):
        self.metadata["packages"] = []
        self.assertTrue(validate(self.metadata, self.lock))

    def test_nonworkspace_package(self):
        self.metadata["packages"].append({"id": "other", "name": "other",
            "version": "1.0.0", "source": None, "dependencies": []})
        self.assertTrue(validate(self.metadata, self.lock))


if __name__ == "__main__":
    unittest.main()
