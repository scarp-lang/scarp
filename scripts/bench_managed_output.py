"""Bounded Scarp CLI benchmark; one invocation, no ever-growing capture."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scarp", type=Path)
    parser.add_argument("--lines", type=int, default=10_000)
    parser.add_argument("--mode", choices=("limited", "save"), default="save")
    args = parser.parse_args()
    n = args.lines
    if not 1 <= n <= 1_000_000:
        parser.error("--lines must be between 1 and 1000000")
    expected = hashlib.sha256()
    byte_count = 0
    for i in range(1, n + 1):
        data = f"{i}\n".encode()
        byte_count += len(data)
        expected.update(data)
    with tempfile.TemporaryDirectory(prefix="scarp-managed-bench-") as work:
        root = Path(work)
        source = root / "bench.srp"
        source.write_text(f"var i = 1; while i <= {n} {{ print(i); i += 1; }}", encoding="utf-8")
        output = root / "report.txt"
        command = [
            str(args.scarp.resolve()), "exec", "--output-mode", args.mode,
            "--max-steps", str(n * 32 + 100), "--max-prints", str(n),
        ]
        if args.mode == "save":
            command += ["--output-file", str(output), "--max-output-file-bytes", str(byte_count)]
        else:
            command += ["--max-output-lines", "10"]
        command.append(str(source))
        start = time.monotonic()
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                stdin=subprocess.DEVNULL, check=True, timeout=120)
        wall = time.monotonic() - start
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        if args.mode == "save":
            with output.open("rb") as handle:
                assert hashlib.file_digest(handle, "sha256").digest() == expected.digest()
            assert output.stat().st_size == byte_count and not result.stdout
        else:
            assert result.stdout == "".join(f"{i}\n" for i in range(1, min(n,10)+1)).encode()
            if n > 10:
                assert b"output is incomplete" in result.stderr
        print(json.dumps({
            "mode": args.mode, "logical_lines": n, "logical_utf8_bytes": byte_count,
            "oracle_sha256": expected.hexdigest(), "full_file_verified": args.mode == "save",
            "wall_s": wall, "cpu_s": usage.ru_utime + usage.ru_stime, "host": sys.platform,
            "peak_rss": usage.ru_maxrss, "peak_rss_units": "bytes" if sys.platform == "darwin" else "KiB",
        }, sort_keys=True))


if __name__ == "__main__":
    main()
