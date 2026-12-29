"""Test the performance gate without assuming Linux /usr/bin/time is installed."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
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
            "collection-exec", "native-strided-emit",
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


    def test_report_keeps_paired_measurements_and_full_commit_ids(self):
        calls = {"base": 0, "head": 0}

        def exercise(binary, workload, source, root):
            key = binary.name
            calls[key] += 1
            elapsed = (0.050 if key == "base" else 0.200) + calls[key] / 1000
            return elapsed, 4096 + calls[key]

        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "evidence" / "paired.json"
            work = performance.workloads()[0]
            real_paired_samples = performance.paired_samples

            def run(binaries, workload, source, root, *, observations=None):
                return real_paired_samples(binaries, workload, source, root, exercise,
                                           observations=observations)

            argv = ["ci_performance.py", "base", "head", "--baseline-commit", "a" * 40,
                    "--candidate-commit", "b" * 40, "--report", str(report)]
            with patch.object(sys, "argv", argv), \
                 patch.object(performance, "workloads", return_value=(work,)), \
                 patch.object(performance, "paired_samples", side_effect=run):
                with self.assertRaisesRegex(SystemExit, "elapsed time regression"):
                    performance.main()
                data = json.loads(report.read_text(encoding="utf-8"))
                self.assertEqual(data["schema_version"], 1)
                self.assertEqual(data["baseline_commit"], "a" * 40)
                self.assertEqual(data["candidate_commit"], "b" * 40)
                row, = data["workloads"]
                self.assertEqual(row["name"], work.name)
                self.assertEqual(len(row["trial_order"]), 9)
                self.assertEqual(row["trial_order"][:4],
                                 ["baseline-first", "candidate-first"] * 2)
                self.assertEqual(row["baseline"]["trials"][0]["peak_rss_kib"], 4098)
                self.assertEqual(row["candidate"]["peak_rss_kib_median"], 4102)
                self.assertEqual(data["failures"], [f"{work.name}: elapsed time regression"])
                self.assertEqual(list(report.parent.iterdir()), [report])
                with self.assertRaises(SystemExit):
                    performance.main()
                self.assertEqual(json.loads(report.read_text(encoding="utf-8")), data)

    def test_commit_identity_rejects_short_or_nonhex_values(self):
        for bad in ("abcdef0", "z" * 40, "A" * 40, "a" * 41):
            with self.assertRaises(performance.argparse.ArgumentTypeError):
                performance.git_commit(bad)


if __name__ == "__main__":
    unittest.main()
