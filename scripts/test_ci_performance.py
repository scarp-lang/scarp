"""Test the performance gate without assuming Linux /usr/bin/time is installed."""

import importlib.util
import hashlib
import json
import sys
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    "ci_performance", Path(__file__).with_name("ci_performance.py")
)
performance = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(performance)


class PerformanceGateTests(unittest.TestCase):
    def test_new_workloads_preserve_a_common_baseline(self):
        workloads = {w.name: w for w in performance.workloads()}
        self.assertEqual(set(workloads), {
            "scalar-check", "scalar-exec", "collection-check",
            "collection-exec", "snapshot-exec", "native-strided-emit",
        })
        self.assertEqual(workloads["collection-exec"].expected_stdout, b"128\n")
        self.assertEqual(workloads["collection-exec"].source.count("identity::<integer>"), 128)
        work = workloads["native-strided-emit"]
        self.assertEqual(work.source.count("bind group"), 32)
        self.assertEqual(performance.compiler_arguments("scarp", work, "source", "program"), [
            "scarp", "native-exe", "linux-x86_64", "100000", "65536",
            "source", "-o", "program",
        ])

    def test_same_sample_count_and_alternating_trials(self):
        order = []

        def trial(binary, workload, source, root):
            order.append(binary)
            return (0.010, 4096) if binary == "base" else (0.012, 4112)

        before, after = performance.paired_samples(
            ["base", "head"], performance.workloads()[0], "source", "root", trial
        )
        self.assertEqual(order[:2], ["base", "head"])
        self.assertEqual(order[2:6], ["base", "head", "head", "base"])
        self.assertEqual(order.count("base"), 10)  # nine measured, one warmup
        self.assertEqual(order.count("head"), 10)
        self.assertEqual((before, after), ((0.010, 4096), (0.012, 4112)))

    def test_timings_are_not_accepted_without_correct_output_and_fresh_rss(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = Path(tmp) / "rss"
            memory.write_text("8192\n", encoding="ascii")

            def fake_run(argv, **kwargs):
                self.assertFalse(memory.exists())
                self.assertEqual(argv[-2:], ["scarp", "exec"])
                memory.write_text("5120\n", encoding="ascii")
                return subprocess.CompletedProcess(argv, 0, b"ok\n", b"")

            with patch.object(performance.subprocess, "run", side_effect=fake_run):
                elapsed, rss = performance.run_timed(["scarp", "exec"], b"ok\n", memory, "fixture")
                self.assertGreaterEqual(elapsed, 0)
                self.assertEqual(rss, 5120)
                with self.assertRaisesRegex(RuntimeError, "incorrect output"):
                    performance.run_timed(["scarp", "exec"], b"wrong\n", memory, "fixture")

            with patch.object(performance.subprocess, "run",
                              return_value=subprocess.CompletedProcess([], 0, b"ok\n", b"")):
                with self.assertRaisesRegex(RuntimeError, "invalid peak RSS"):
                    performance.run_timed(["scarp", "exec"], b"ok\n", memory, "fixture")

    def test_generated_artifacts_are_checked_and_cleaned_even_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = performance.workloads()[-1]

            def emit(arguments, expected, memory, label):
                (root / "native-program").write_bytes(b"\x7fELF\x02fixture")
                return (0.01, 2048)

            with patch.object(performance, "run_timed", side_effect=emit), \
                 patch.object(performance, "verify_executable", side_effect=RuntimeError("bad program")):
                with self.assertRaisesRegex(RuntimeError, "bad program"):
                    performance.exercise("scarp", work, root / "fixture.srp", root)
            self.assertFalse((root / "native-program").exists())

    def test_threshold_requires_both_a_relative_and_absolute_regression(self):
        self.assertFalse(performance.regression(0.005, 0.020, 1.5, 0.020))
        self.assertFalse(performance.regression(1, 1.2, 1.5, 0.020))
        self.assertTrue(performance.regression(0.03, 0.06, 1.5, 0.020))


class ReportTests(unittest.TestCase):
    def test_snapshot_oracle_preserves_old_binding_and_projects_new_value(self):
        work = performance.edit_workload()
        self.assertIn("repeat 128 as i", work.source)
        self.assertIn("base[1]", work.source)
        self.assertEqual(work.expected_stdout, b"8896\n")

    def test_independent_gates_and_strict_thresholds(self):
        work = performance.workloads()[0]
        for value, expected in [
            ((1.5, 16384), (False, False)),
            ((1.5001, 16384), (True, False)),
            ((0.99, 16385), (False, True)),
            ((2.0, 20000), (True, True)),
        ]:
            with self.subTest(candidate=value):
                report = performance.comparison(work, (1.0, 8192), value)
                metrics = report["metrics"]
                self.assertEqual(metrics["seconds"]["regression"], expected[0])
                self.assertEqual(metrics["rss_kib"]["regression"], expected[1])
                self.assertEqual(metrics["seconds"]["delta"], value[0] - 1)

    def test_bad_medians_fail_closed(self):
        for index in range(4):
            for invalid in (0, -1, float("inf"), float("nan")):
                with self.subTest(index=index, value=invalid):
                    numbers = [1.0, 1200, 1.0, 1300]
                    numbers[index] = invalid
                    with self.assertRaises(ValueError):
                        performance.comparison(performance.workloads()[0], numbers[:2], numbers[2:])

    def test_no_partial_duplicate_or_reordered_reports(self):
        results = [performance.comparison(w, (1, 2), (1, 2)) for w in performance.workloads()]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "performance.json"
            for invalid in ([], results[1:], results[::-1], results + results[:1]):
                with self.assertRaises(ValueError):
                    performance.write_report(target, ["base", "candidate"], invalid, [])
                self.assertFalse(target.exists())

    def test_cli_records_failed_gate_but_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new, report = (root / name for name in ("old", "new", "report.json"))
            old.write_bytes(b"old")
            new.write_bytes(b"new")
            args = ["compare", str(old), str(new), "--report", str(report)]
            with patch.object(sys, "argv", args), patch.object(
                performance, "paired_samples", return_value=((0.01, 500), (0.08, 501))
            ), patch("builtins.print"):
                with self.assertRaisesRegex(SystemExit, "elapsed time regression"):
                    performance.main()
            content = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(content["binary_sha256"]["candidate"], hashlib.sha256(b"new").hexdigest())
            self.assertEqual(len(content["failures"]), len(performance.workloads()))
            self.assertNotIn(str(root), report.read_text(encoding="utf-8"))
            with self.assertRaises(FileExistsError):
                performance.write_report(report, ["x", "y"], content["workloads"], [])

    def test_no_report_for_binary_replacement_or_failed_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "results.json"
            new = root / "compiler"
            new.write_bytes(b"first")
            args = ["compare", str(new), str(new), "--report", str(report)]

            def replace(*_):
                new.write_bytes(b"second")
                return (1, 2), (1, 2)

            for error in [RuntimeError("trial failed"), replace]:
                with patch.object(sys, "argv", args), patch.object(
                    performance, "paired_samples", side_effect=error
                ), patch("builtins.print"), self.assertRaises(RuntimeError):
                    performance.main()
                self.assertFalse(report.exists())


if __name__ == "__main__":
    unittest.main()
