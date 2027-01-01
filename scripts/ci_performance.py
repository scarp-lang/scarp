"""Same-runner, paired compiler performance and correctness gate (Linux)."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


@dataclass(frozen=True)
class Workload:
    name: str
    source: str
    command: str
    expected_stdout: bytes | None
    emits_executable: bool = False


def scalar_workload():
    return "var total: integer=0;\n" + "".join(
        f"bind v{i}: integer={i}; total+=v{i};\n" for i in range(512)
    ) + "print(total);\n"


def collection_workload():
    # Explicit arguments are intentional: both the published baseline and
    # the candidate must accept the same source before any comparison.
    items = ", ".join(f"identity::<integer>({i})" for i in range(128))
    return (
        "pure funcra identity<T>(value: T) -> T { return value; }\n"
        f"bind values = [list: {items}];\n"
        "print(list_len(values));\n"
    )


def native_workload():
    preamble = """pure funcra bias(a: integer, b: integer, c: integer, d: integer,
                 e: integer, f: integer) -> integer {
    return a+b+c+d+e+f;
}
pure funcra pick(index: integer) -> integer {
    bind preserved = bias(1, 2, 3, 4, 5, 6);
    bind lanes = [array: (4, 11), (7, 16), (10, 21), (13, 26), (16, 31)];
    bind pair = lanes[index];
    return preserved + pair[0] + pair[1];
}
pure funcra main() -> integer {
"""
    groups = [[(i * 3 + j) % 5 for j in range(6)] for i in range(32)]
    declarations = "".join(
        f"    bind group{i} = " + " + ".join(f"pick({j})" for j in xs) + ";\n"
        for i, xs in enumerate(groups)
    )
    expression = " + ".join(f"group{i}" for i in range(len(groups)))
    expected = sum(36 + 8 * j for xs in groups for j in xs)
    return preamble + declarations + f"    return {expression} - {expected};\n}}\n"


def edit_workload():
    """An aliased list and a chain of temporary map + list edits."""
    source = """bind base = [list: 8, 2, 4, 6];
var total = 0;
repeat 128 as i {
    bind items = list_reverse(list_push(list_remove(base, 1), i));
    bind pairs = map_remove(map_set([map: 0: 7, 2: 1], 1, items[0]), 2);
    total += map_get_or(pairs, 1, -1) + items[2] + base[1];
}
print(total);
"""
    expected = sum(i + 4 + 2 for i in range(128))
    return Workload("snapshot-exec", source, "exec", f"{expected}\n".encode())


def workloads():
    scalar = scalar_workload()
    collection = collection_workload()
    return (
        Workload("scalar-check", scalar, "check", b""),
        Workload("scalar-exec", scalar, "exec", b"130816\n"),
        Workload("collection-check", collection, "check", b""),
        Workload("collection-exec", collection, "exec", b"128\n"),
        edit_workload(),
        Workload("native-strided-emit", native_workload(), "native-exe", None, True),
    )


def compiler_arguments(binary, workload, source, executable):
    if workload.emits_executable:
        return [
            str(binary),
            workload.command,
            "linux-x86_64",
            "100000",
            "65536",
            str(source),
            "-o",
            str(executable),
        ]
    return [str(binary), workload.command, str(source)]


def run_timed(arguments, expected, memory_file, label):
    # Remove the previous reading so a stale RSS value cannot pass a trial.
    memory_file.unlink(missing_ok=True)
    start = time.perf_counter()
    result = subprocess.run(
        ["/usr/bin/time", "-f", "%M", "-o", str(memory_file), *arguments],
        capture_output=True,
        timeout=30,
        check=True,
    )
    elapsed = time.perf_counter() - start
    if (expected is not None and result.stdout != expected) or result.stderr:
        raise RuntimeError(f"incorrect output from {label}: {result!r}")
    try:
        measurement = memory_file.read_text(encoding="ascii").strip()
        if not measurement.isascii() or not measurement.isdecimal():
            raise ValueError("one decimal RSS result is required")
        rss = int(measurement)
    except (OSError, UnicodeError, ValueError) as error:
        raise RuntimeError(f"missing or invalid peak RSS for {label}") from error
    if rss <= 0:
        raise RuntimeError(f"missing peak RSS for {label}")
    return elapsed, rss


def verify_executable(executable):
    with executable.open("rb") as image:
        if image.read(5) != b"\x7fELF\x02":
            raise RuntimeError(f"invalid generated ELF64 image: {executable}")
    result = subprocess.run(
        [str(executable)],
        capture_output=True,
        timeout=10,
        check=False,
    )
    if result.returncode or result.stdout or result.stderr:
        raise RuntimeError(f"incorrect generated program result: {result!r}")


def exercise(binary, workload, source, root):
    executable = root / "native-program"
    if executable.exists():
        raise RuntimeError(f"stale executable at {executable}")
    try:
        sample = run_timed(
            compiler_arguments(binary, workload, source, executable),
            workload.expected_stdout,
            root / "rss",
            f"{workload.name} ({binary})",
        )
        if workload.emits_executable:
            # Do not include this correctness check in the compiler timing.
            verify_executable(executable)
        return sample
    finally:
        if workload.emits_executable:
            executable.unlink(missing_ok=True)


def paired_samples(binaries, workload, source, root, trial=exercise):
    samples = [[], []]
    for binary in binaries:
        trial(binary, workload, source, root)
    for sample in range(9):
        # Alternate order to reduce thermal and host-load bias.
        for index in (0, 1) if sample % 2 == 0 else (1, 0):
            samples[index].append(trial(binaries[index], workload, source, root))
    return tuple(tuple(statistics.median(column) for column in zip(*rows)) for rows in samples)


def regression(before, after, ratio, floor):
    return after > before * ratio and after - before > floor


def binary_id(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def comparison(workload, before, after):
    """Record the exact decision made by the gate, without rounding medians."""
    if any(not math.isfinite(value) or value <= 0 for value in (*before, *after)):
        raise ValueError(f"invalid timing or RSS for {workload.name}")
    metrics = {}
    for index, (key, floor) in enumerate((("seconds", 0.020), ("rss_kib", 8192))):
        left, right = before[index], after[index]
        metrics[key] = {
            "baseline": left,
            "candidate": right,
            "ratio": right / left,
            "delta": right - left,
            "regression": regression(left, right, 1.5, floor),
        }
    return {
        "name": workload.name,
        "command": workload.command,
        "source_sha256": hashlib.sha256(workload.source.encode("utf-8")).hexdigest(),
        "metrics": metrics,
    }


def write_report(target, identities, results, failures):
    # A missing trial or failed correctness check must never look like a pass.
    names = [item["name"] for item in results]
    if names != [w.name for w in workloads()]:
        raise ValueError("incomplete or reordered performance report")
    payload = {
        "format": "scarp-paired-performance-v1",
        "binary_sha256": dict(zip(("baseline", "candidate"), identities)),
        "statistic": "median",
        "warmup_pairs": 1,
        "measured_pairs": 9,
        "thresholds": {"ratio": 1.5, "seconds": 0.020, "rss_kib": 8192},
        "workloads": results,
        "failures": list(failures),
    }
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, allow_nan=False, indent=2, sort_keys=True)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--report", type=Path, help="Write a new JSON report of all paired medians")
    args = parser.parse_args()
    if args.report is not None and args.report.exists():
        parser.error("report already exists; choose a new path")
    binaries = [args.baseline.resolve(), args.candidate.resolve()]
    failures = []
    results = []
    identities = [binary_id(path) for path in binaries] if args.report else []
    with tempfile.TemporaryDirectory(prefix="scarp-perf-") as temp:
        root = Path(temp)
        for workload in workloads():
            source = root / (workload.name + ".srp")
            source.write_text(workload.source, encoding="utf-8")
            before, after = paired_samples(binaries, workload, source, root)
            print(f"{workload.name}: base={before[0]:.6f}s/{before[1]} KiB "
                  f"head={after[0]:.6f}s/{after[1]} KiB")
            # Conservative gates on shared runners: 50% plus an absolute
            # 20ms / 8MiB change. Not a microbenchmark speed claim.
            result = comparison(workload, before, after)
            results.append(result)
            if result["metrics"]["seconds"]["regression"]:
                failures.append(f"{workload.name}: elapsed time regression")
            if result["metrics"]["rss_kib"]["regression"]:
                failures.append(f"{workload.name}: peak RSS regression")
    if args.report:
        if identities != [binary_id(path) for path in binaries]:
            raise RuntimeError("compiler binary changed during measurement")
        write_report(args.report, identities, results, failures)
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
