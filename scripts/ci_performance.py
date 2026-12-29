"""Same-runner, paired compiler performance and correctness gate (Linux)."""

import argparse
import json
import re
from dataclasses import dataclass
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


def workloads():
    scalar = scalar_workload()
    collection = collection_workload()
    return (
        Workload("scalar-check", scalar, "check", b""),
        Workload("scalar-exec", scalar, "exec", b"130816\n"),
        Workload("collection-check", collection, "check", b""),
        Workload("collection-exec", collection, "exec", b"128\n"),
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


def paired_samples(binaries, workload, source, root, trial=exercise, *, observations=None):
    samples = [[], []]
    for binary in binaries:
        trial(binary, workload, source, root)
    for sample in range(9):
        # Alternate order to reduce thermal and host-load bias.
        for index in (0, 1) if sample % 2 == 0 else (1, 0):
            samples[index].append(trial(binaries[index], workload, source, root))
    medians = tuple(tuple(statistics.median(column) for column in zip(*rows)) for rows in samples)
    if observations is not None:
        def describe(index):
            elapsed, rss = medians[index]
            return {
                "wall_seconds_median": elapsed,
                "peak_rss_kib_median": rss,
                "trials": [
                    {"wall_seconds": wall, "peak_rss_kib": peak}
                    for wall, peak in samples[index]
                ],
            }

        observations.update({
            "name": workload.name,
            "trial_order": ["baseline-first" if i % 2 == 0 else "candidate-first"
                            for i in range(len(samples[0]))],
            "baseline": describe(0),
            "candidate": describe(1),
        })
    return medians


def regression(before, after, ratio, floor):
    return after > before * ratio and after - before > floor


def git_commit(value):
    if re.fullmatch(r"[0-9a-f]{40}", value) is None:
        raise argparse.ArgumentTypeError("expected a full lowercase Git commit SHA")
    return value


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--report", type=Path, help="write paired trial evidence as JSON")
    parser.add_argument("--baseline-commit", type=git_commit)
    parser.add_argument("--candidate-commit", type=git_commit)
    args = parser.parse_args()
    if (args.baseline_commit is None) != (args.candidate_commit is None):
        parser.error("supply both commit IDs or neither")
    if args.report is not None and args.report.exists():
        parser.error("refuse to overwrite an existing benchmark report")
    binaries = [args.baseline.resolve(), args.candidate.resolve()]
    limits = {"ratio": 1.5, "wall_seconds_floor": 0.020, "peak_rss_kib_floor": 8192}
    failures = []
    evidence = []
    with tempfile.TemporaryDirectory(prefix="scarp-perf-") as temp:
        root = Path(temp)
        for workload in workloads():
            source = root / (workload.name + ".srp")
            source.write_text(workload.source, encoding="utf-8")
            observations = {}
            before, after = paired_samples(
                binaries, workload, source, root,
                observations=observations if args.report is not None else None,
            )
            if args.report is not None:
                evidence.append(observations)
            print(f"{workload.name}: base={before[0]:.6f}s/{before[1]} KiB "
                  f"head={after[0]:.6f}s/{after[1]} KiB")
            # Conservative gates on shared runners: 50% plus an absolute
            # 20ms / 8MiB change. Not a microbenchmark speed claim.
            if regression(before[0], after[0], limits["ratio"], limits["wall_seconds_floor"]):
                failures.append(f"{workload.name}: elapsed time regression")
            if regression(before[1], after[1], limits["ratio"], limits["peak_rss_kib_floor"]):
                failures.append(f"{workload.name}: peak RSS regression")
    if args.report is not None:
        write_report(args.report, {
            "schema_version": 1,
            "baseline_commit": args.baseline_commit,
            "candidate_commit": args.candidate_commit,
            "thresholds": limits,
            "workloads": evidence,
            "failures": failures,
        })
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
