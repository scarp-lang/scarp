"""Same-runner, paired compiler performance regression gate (Linux)."""
import argparse
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


def run(binary, command, source, expected, memory_file):
    start = time.perf_counter()
    result = subprocess.run(
        ["/usr/bin/time", "-f", "%M", "-o", str(memory_file),
         str(binary), command, str(source)],
        capture_output=True, timeout=30, check=True,
    )
    elapsed = time.perf_counter() - start
    if result.stdout != expected or result.stderr:
        raise RuntimeError(f"incorrect {command} output from {binary}: {result!r}")
    rss = int(memory_file.read_text().strip())
    if rss <= 0:
        raise RuntimeError("missing peak RSS measurement")
    return elapsed, rss


def regression(before, after, ratio, floor):
    return after > before * ratio and after - before > floor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    binaries = [args.baseline.resolve(), args.candidate.resolve()]
    failures = []
    with tempfile.TemporaryDirectory(prefix="scarp-perf-") as temp:
        root = Path(temp)
        source = root / "workload.srp"
        source.write_text("var total: integer=0;\n" + "".join(
            f"bind v{i}: integer={i}; total+=v{i};\n" for i in range(512)
        ) + "print(total);\n", encoding="utf-8")
        for command, expected in (("check", b""), ("exec", b"130816\n")):
            samples = [[], []]
            for binary in binaries:
                run(binary, command, source, expected, root / "rss")
            # Alternate order to reduce thermal and host-load bias.
            for sample in range(9):
                for index in (0, 1) if sample % 2 == 0 else (1, 0):
                    samples[index].append(run(
                        binaries[index], command, source, expected, root / "rss"
                    ))
            before, after = (tuple(statistics.median(column) for column in zip(*rows))
                             for rows in samples)
            print(f"{command}: base={before[0]:.6f}s/{before[1]} KiB "
                  f"head={after[0]:.6f}s/{after[1]} KiB")
            # Deliberately conservative gates on shared runners: 50% plus an
            # absolute 20ms / 8MiB change. Not a microbenchmark speed claim.
            if regression(before[0], after[0], 1.5, 0.020):
                failures.append(f"{command}: elapsed time regression")
            if regression(before[1], after[1], 1.5, 8192):
                failures.append(f"{command}: peak RSS regression")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
