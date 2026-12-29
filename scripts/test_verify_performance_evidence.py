"""Contract and subprocess tests for independent performance evidence replay."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import ci_performance as producer
import verify_performance_evidence as consumer


BASE = "a" * 40
HEAD = "b" * 40
SCRIPT = Path(__file__).with_name("verify_performance_evidence.py")


def observed(baseline, candidate):
    """Drive the real sampling/report producer with deterministic fake timings."""
    reports, failures = [], []
    limits = {"ratio": 1.5, "wall_seconds_floor": 0.020, "peak_rss_kib_floor": 8192}
    for index, workload in enumerate(producer.workloads()):
        observations = {}
        pending = [iter((samples[0], *samples)) for samples in (baseline(index), candidate(index))]

        def trial(binary, *_):
            return next(pending[binary])

        before, after = producer.paired_samples(
            [0, 1], workload, None, None, trial, observations=observations
        )
        reports.append(observations)
        for label, floor, base, head in zip(
            ("elapsed time", "peak RSS"), (0.020, 8192), before, after,
        ):
            if producer.regression(base, head, 1.5, floor):
                failures.append(f"{workload.name}: {label} regression")
    return {
        "schema_version": 1,
        "baseline_commit": BASE,
        "candidate_commit": HEAD,
        "thresholds": limits,
        "workloads": reports,
        "failures": failures,
    }


def samples(seconds=0.125, rss=8192):
    # Anti-correlate metric orders; they have distinct medians in each trial.
    return [(seconds + offset, rss + 8 - index)
            for index, offset in enumerate((.003, .004, .001, .002, 0, -.001, -.002, -.004, -.003))]


def fixture():
    return observed(lambda _: samples(), lambda _: samples())


def run_cli(path, *flags):
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), str(path), *flags],
        capture_output=True, text=True, check=False, timeout=15,
    )


class Validation(unittest.TestCase):
    def invalid_mutations(self, changes):
        original = fixture()
        for label, mutate, message in changes:
            with self.subTest(label=label):
                changed = copy.deepcopy(original)
                mutate(changed)
                with self.assertRaisesRegex(consumer.InvalidEvidence, message):
                    consumer.verify(changed)

    def test_independent_medians_and_default_workloads(self):
        summary = consumer.verify(fixture(), baseline=BASE, candidate=HEAD)
        self.assertTrue(summary["commit_pins_checked"])
        self.assertEqual(len(summary["workloads"]), 5)
        for workload, row in zip(producer.workloads(), summary["workloads"]):
            self.assertEqual(row["name"], workload.name)
            self.assertEqual(row["baseline_medians"], [.125, 8196])
            self.assertEqual(row["candidate_medians"], [.125, 8196])
        self.assertEqual(summary["failures"], [])

    def test_wrong_schema_commit_or_release_threshold_fails_closed(self):
        self.invalid_mutations([
            ("version", lambda d: d.update(schema_version=2), "only v1"),
            ("boolean version", lambda d: d.update(schema_version=True), "only v1"),
            ("one null ID", lambda d: d.update(baseline_commit=None), "both"),
            ("abbreviated ID", lambda d: d.update(baseline_commit="abc"), "40-character"),
            ("uppercase ID", lambda d: d.update(candidate_commit="A" * 40), "lowercase"),
            ("permissive ratio", lambda d: d["thresholds"].update(ratio=200.0), "release threshold"),
            ("wrong RSS type", lambda d: d["thresholds"].update(peak_rss_kib_floor=8192.0),
             "release threshold"),
            ("missing keys", lambda d: d.pop("failures"), "missing: failures"),
            ("unexpected keys", lambda d: d.update(unexpected={}), "extra: 'unexpected'"),
        ])

    def test_unpinned_local_report_can_be_replayed_but_does_not_match_commit_pins(self):
        report = fixture()
        report.update(baseline_commit=None, candidate_commit=None)
        self.assertFalse(consumer.verify(report)["commit_pins_checked"])
        with self.assertRaisesRegex(consumer.InvalidEvidence, "expected commit ID"):
            consumer.verify(report, baseline=BASE, candidate=HEAD)

    def test_rejects_dropped_reordered_or_renamed_workloads(self):
        self.invalid_mutations([
            ("dropped", lambda d: d["workloads"].pop(), "exactly 5"),
            ("reordered", lambda d: d["workloads"].reverse(), "workload order"),
            ("renamed", lambda d: d["workloads"][0].update(name="native"), "workload order"),
            ("wrong trial order", lambda d: d["workloads"][0]["trial_order"].__setitem__(0, "candidate-first"), "does not alternate"),
        ])

    def test_invalid_trials_and_tampered_medians(self):
        def baseline(report):
            return report["workloads"][0]["baseline"]

        def first(report):
            return baseline(report)["trials"][0]

        self.invalid_mutations([
            ("missing trial", lambda d: baseline(d)["trials"].pop(), "expected 9 samples"),
            ("boolean elapsed", lambda d: first(d).update(wall_seconds=False), "finite"),
            ("negative elapsed", lambda d: first(d).update(wall_seconds=-1), "finite"),
            ("unbounded elapsed", lambda d: first(d).update(wall_seconds=10**400), "finite"),
            ("infinite elapsed", lambda d: first(d).update(wall_seconds=float("inf")), "finite"),
            ("float RSS", lambda d: first(d).update(peak_rss_kib=1024.25), "KiB integer"),
            ("boolean RSS", lambda d: first(d).update(peak_rss_kib=True), "KiB integer"),
            ("zero RSS", lambda d: first(d).update(peak_rss_kib=0), "KiB integer"),
            ("median time", lambda d: baseline(d).update(wall_seconds_median=1), "retained trials"),
            ("median RSS", lambda d: baseline(d).update(peak_rss_kib_median=5), "retained trials"),
        ])

    def test_strict_thresholds_and_two_conditions_per_regression(self):
        base = [
            (.125, 8192),
            (.015625, 8192),
            (.125, 16384),
            (.125, 8192),
            (.015625, 16384),
        ]
        head = [
            (.1875, 16384),          # Exact elapsed ratio and exact RSS floor.
            (.03125, 16385),         # Elapsed absolute floor only; RSS regression.
            (.25, 24576),            # Elapsed regression; exact RSS ratio/floor.
            (.25, 16385),            # Both regressions.
            (.03125, 24577),         # Time below absolute floor; RSS regression.
        ]
        report = observed(lambda i: [base[i]] * 9, lambda i: [head[i]] * 9)
        self.assertEqual(consumer.verify(report)["failures"], [
            "scalar-exec: peak RSS regression",
            "collection-check: elapsed time regression",
            "collection-exec: elapsed time regression",
            "collection-exec: peak RSS regression",
            "native-strided-emit: peak RSS regression",
        ])
        report["failures"].reverse()
        with self.assertRaisesRegex(consumer.InvalidEvidence, "recomputed"):
            consumer.verify(report)

    def test_nesting_guard_ignores_brackets_inside_json_strings(self):
        literal = '[[[[{"escaped":' * 40 + '\\\\"' + ']"'
        encoded = json.dumps({"message": literal}).encode("utf-8")
        self.assertEqual(consumer.decode(encoded), {"message": literal})

    def test_strict_json_input_is_bounded_and_does_not_suppress_bad_documents(self):
        for source, detail in [
            (b'\xff', "UTF-8 JSON"),
            (b'{"x":1,"x":2}', "duplicate JSON key"),
            (b'{"x":{"metric":0,"metric":1}}', "duplicate JSON key"),
            (b'{"value":NaN}', "numeric constant"),
            (b'{"value":Infinity}', "numeric constant"),
            (b'{"value":-Infinity}', "numeric constant"),
            (b'{}{}', "UTF-8 JSON"),
            (b'[' * 2000 + b']' * 2000, "JSON nesting"),
            (b' ' * (consumer.MAX_BYTES + 1), "exceeds"),
        ]:
            with self.subTest(detail=detail), self.assertRaisesRegex(consumer.InvalidEvidence, detail):
                consumer.decode(source)


class ConsumerCli(unittest.TestCase):
    def test_producer_writer_and_consumer_cli_replay_clean_evidence_with_pins(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "report.json"
            producer.write_report(path, fixture())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            output = run_cli(
                path, "--json", "--baseline-commit", BASE, "--candidate-commit", HEAD,
                "--report-sha256", digest,
            )
            self.assertEqual((output.returncode, output.stderr), (0, ""))
            report = json.loads(output.stdout)
            self.assertEqual(report["verdict"], "pass")
            self.assertEqual(report["report_sha256"], digest)
            self.assertTrue(report["commit_pins_checked"] and report["digest_pin_checked"])
            text = run_cli(path)
            self.assertEqual((text.returncode, text.stderr), (0, ""))
            self.assertIn("native-strided-emit:", text.stdout)
            self.assertIn("No threshold regressions", text.stdout)

    def test_regression_is_a_distinct_nonzero_verdict_and_input_is_immutable(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "report.json"
            producer.write_report(path, observed(lambda _: samples(), lambda _: samples(.25, 16384)))
            original = path.read_bytes()
            result = run_cli(path, "--json")
            self.assertEqual((result.returncode, result.stderr), (1, ""))
            summary = json.loads(result.stdout)
            self.assertEqual(summary["verdict"], "regression")
            self.assertEqual(len(summary["failures"]), 5)
            self.assertEqual(path.read_bytes(), original)

    def test_bad_evidence_and_bad_pin_are_not_reported_as_a_regression(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "report.json"
            producer.write_report(path, fixture())
            for flags, message in [
                (("--report-sha256", "0" * 64), "expected digest"),
                (("--baseline-commit", HEAD, "--candidate-commit", BASE), "expected commit ID"),
                (("--baseline-commit", BASE), "both commit pins"),
                (("--report-sha256", "abc"), "64 lowercase hexadecimal"),
            ]:
                with self.subTest(flags=flags):
                    result = run_cli(path, "--json", *flags)
                    self.assertEqual((result.returncode, result.stdout), (2, ""))
                    self.assertIn(message, result.stderr)
            path.write_bytes(b' ' * (consumer.MAX_BYTES + 1))
            result = run_cli(path)
            self.assertEqual((result.returncode, result.stdout), (2, ""))
            self.assertIn("exceeds", result.stderr)
            result = run_cli(Path(scratch) / "missing.json")
            self.assertEqual((result.returncode, result.stdout), (2, ""))
            self.assertIn("invalid benchmark evidence", result.stderr)


if __name__ == "__main__":
    unittest.main()
