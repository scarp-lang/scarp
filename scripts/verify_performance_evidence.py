"""Independently replay a retained Scarp performance report, without a compiler.

This checks the v1 report contract and the release threshold decisions. It
does not establish that trials ran, authenticate a CI artifact, or replace
same-runner CI. Always obtain reports through the appropriate trusted channel.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import stat
import sys


MAX_BYTES = 64 * 1024
MAX_DEPTH = 12
WORKLOADS = (
    "scalar-check", "scalar-exec", "collection-check", "collection-exec",
    "native-strided-emit",
)
ORDER = ("baseline-first", "candidate-first") * 4 + ("baseline-first",)
METRICS = ("wall_seconds", "peak_rss_kib")
THRESHOLDS = {"ratio": 1.5, "wall_seconds_floor": 0.020, "peak_rss_kib_floor": 8192}
LABELS = ("elapsed time", "peak RSS")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")


class InvalidEvidence(ValueError):
    """Evidence did not satisfy the supported report contract."""


def object_once(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InvalidEvidence(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def reject_constant(token):
    raise InvalidEvidence(f"invalid JSON numeric constant: {token}")


def invalid(path, message):
    raise InvalidEvidence(f"{path}: {message}")


def check_depth(text):
    # Bound parser nesting independently of the interpreter recursion limit.
    # Brackets inside strings, including strings with escaped quotes, are data.
    depth = 0
    quoted = False
    escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                invalid("report", f"JSON nesting exceeds {MAX_DEPTH} levels")
        elif char in "]}":
            depth -= 1
            if depth < 0:
                invalid("report", "expected a UTF-8 JSON document")


def decode(data):
    if len(data) > MAX_BYTES:
        invalid("report", f"exceeds {MAX_BYTES} bytes")
    try:
        text = data.decode("utf-8")
        check_depth(text)
        return json.loads(
            text, object_pairs_hook=object_once,
            parse_constant=reject_constant,
        )
    except InvalidEvidence:
        raise
    except (UnicodeError, ValueError, RecursionError) as error:
        raise InvalidEvidence("report: expected a UTF-8 JSON document") from error


def fields(value, expected, path):
    if type(value) is not dict:
        invalid(path, "expected an object")
    if set(value) != set(expected):
        missing = ", ".join(sorted(set(expected) - set(value)))
        extra = ", ".join(repr(key) for key in sorted(set(value) - set(expected)))
        invalid(path, f"fields differ (missing: {missing or '-'}; extra: {extra or '-'})")


def checked_number(value, path, *, integer):
    if integer:
        # The producer measures integral KiB; keep the value exactly comparable
        # even when a release decision mixes it with the float ratio.
        if type(value) is not int or not 0 < value <= 2**53 - 1:
            invalid(path, "expected a positive, exactly representable KiB integer")
    else:
        if type(value) not in (int, float):
            invalid(path, "expected a finite, non-negative duration")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite or value < 0:
            invalid(path, "expected a finite, non-negative duration")
        value = float(value)
    return value


def revisions(report, baseline, candidate):
    if (baseline is None) != (candidate is None):
        invalid("expected commits", "supply both pins or neither")
    if (report["baseline_commit"] is None) != (report["candidate_commit"] is None):
        invalid("report", "baseline and candidate commit IDs must both be present or both null")
    for side, expected in (("baseline", baseline), ("candidate", candidate)):
        field = f"{side}_commit"
        actual = report[field]
        if actual is not None and (type(actual) is not str or not COMMIT.fullmatch(actual)):
            invalid(field, "expected a 40-character lowercase commit ID or null")
        if expected is not None and actual != expected:
            invalid(field, "does not match the expected commit ID")


def check_thresholds(thresholds):
    path = "thresholds"
    fields(thresholds, THRESHOLDS, path)
    for key, expected in THRESHOLDS.items():
        actual = thresholds[key]
        if type(actual) is not type(expected) or actual != expected:
            invalid(f"{path}.{key}", f"expected the v1 release threshold {expected}")


def check_trials(side, path):
    fields(side, ("trials", *(name + "_median" for name in METRICS)), path)
    rows = side["trials"]
    if type(rows) is not list or len(rows) != len(ORDER):
        invalid(f"{path}.trials", f"expected {len(ORDER)} samples")
    columns = [[], []]
    for index, sample in enumerate(rows):
        location = f"{path}.trials[{index}]"
        fields(sample, METRICS, location)
        for column, metric in enumerate(METRICS):
            columns[column].append(
                checked_number(sample[metric], f"{location}.{metric}", integer=column == 1)
            )
    medians = []
    # The v1 sample count is fixed and odd. Sorting each column independently
    # avoids accidentally reusing the order for the other measurement.
    for column, metric in enumerate(METRICS):
        name = metric + "_median"
        reported = checked_number(side[name], f"{path}.{name}", integer=column == 1)
        observed = sorted(columns[column])[len(ORDER) // 2]
        if reported != observed:
            invalid(f"{path}.{name}", f"does not match the median of the retained trials ({observed})")
        medians.append(observed)
    return medians


def verify(report, *, baseline=None, candidate=None):
    fields(
        report,
        ("schema_version", "baseline_commit", "candidate_commit", "thresholds",
         "workloads", "failures"),
        "report",
    )
    if type(report["schema_version"]) is not int or report["schema_version"] != 1:
        invalid("schema_version", "only v1 evidence is supported")
    revisions(report, baseline, candidate)
    check_thresholds(report["thresholds"])
    workloads = report["workloads"]
    if type(workloads) is not list or len(workloads) != len(WORKLOADS):
        invalid("workloads", f"expected exactly {len(WORKLOADS)} workload records")
    rows = []
    failures = []
    for index, name in enumerate(WORKLOADS):
        item = workloads[index]
        path = f"workloads[{index}]"
        fields(item, ("name", "trial_order", "baseline", "candidate"), path)
        if item["name"] != name:
            invalid(f"{path}.name", f"expected {name!r} in the v1 workload order")
        if item["trial_order"] != list(ORDER):
            invalid(f"{path}.trial_order", "does not alternate baseline and candidate")
        before = check_trials(item["baseline"], f"{path}.baseline")
        after = check_trials(item["candidate"], f"{path}.candidate")
        for metric, label, base, head in zip(METRICS, LABELS, before, after):
            if head > base * THRESHOLDS["ratio"] and head - base > THRESHOLDS[metric + "_floor"]:
                failures.append(f"{name}: {label} regression")
        rows.append({"name": name, "baseline_medians": before, "candidate_medians": after})
    if report["failures"] != failures:
        invalid("failures", "does not match the decisions recomputed from the retained trials")
    return {
        "schema_version": 1,
        "baseline_commit": report["baseline_commit"],
        "candidate_commit": report["candidate_commit"],
        "commit_pins_checked": baseline is not None,
        "workloads": rows,
        "failures": failures,
    }


def pin(pattern):
    def parse(value):
        if not pattern.fullmatch(value):
            raise argparse.ArgumentTypeError(
                f"expected exactly {40 if pattern is COMMIT else 64} lowercase hexadecimal characters"
            )
        return value
    return parse


def load(path):
    if not stat.S_ISREG(path.stat().st_mode):
        invalid("report", "expected a regular file")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        invalid("report", f"exceeds {MAX_BYTES} bytes")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--baseline-commit", type=pin(COMMIT), help="expected baseline commit")
    parser.add_argument("--candidate-commit", type=pin(COMMIT), help="expected candidate commit")
    parser.add_argument("--report-sha256", type=pin(DIGEST), help="expected digest of the exact input bytes")
    parser.add_argument("--json", action="store_true", help="emit machine-readable replay results")
    args = parser.parse_args(argv)
    if (args.baseline_commit is None) != (args.candidate_commit is None):
        parser.error("supply both commit pins or neither")
    try:
        data = load(args.report)
        digest = hashlib.sha256(data).hexdigest()
        if args.report_sha256 is not None and digest != args.report_sha256:
            invalid("report SHA-256", "does not match the expected digest")
        summary = verify(
            decode(data), baseline=args.baseline_commit, candidate=args.candidate_commit
        )
    except (OSError, InvalidEvidence) as error:
        print(f"invalid benchmark evidence: {error}", file=sys.stderr)
        return 2
    summary["report_sha256"] = digest
    summary["digest_pin_checked"] = args.report_sha256 is not None
    summary["verdict"] = "regression" if summary["failures"] else "pass"
    if args.json:
        print(json.dumps(summary, ensure_ascii=True, allow_nan=False, sort_keys=True))
    else:
        print(f"Validated report SHA-256: {digest}")
        for row in summary["workloads"]:
            base = row["baseline_medians"]
            head = row["candidate_medians"]
            print(f"{row['name']}: baseline={base[0]:.6f}s/{base[1]} KiB "
                  f"candidate={head[0]:.6f}s/{head[1]} KiB")
        for failure in summary["failures"]:
            print(f"Regression: {failure}")
        if not summary["failures"]:
            print("No threshold regressions in the supplied evidence.")
    return int(bool(summary["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
