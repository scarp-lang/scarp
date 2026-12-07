"""Check Scarp's signed magnitude widths against Python integers."""

import argparse
from pathlib import Path
import random
import subprocess
import tempfile


def test_values():
    rng = random.Random(20261206)
    yield from (0, 1, -1)
    # Tight binary chunk boundaries, the switch to wide chunks, and values
    # with empty low words exercise truncation and the top remainder.
    for n in (31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 448, 449,
              479, 480, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 4096):
        for delta in (-1, 0, 1):
            positive = (1 << n) + delta
            yield positive
            yield -positive
        for _ in range(5):
            yield rng.getrandbits(n)
            yield -rng.getrandbits(n)
    for decimal_length in (134, 135, 136, 137, 143, 144, 145, 999, 1000):
        yield 10**decimal_length - 1
        yield -(10**decimal_length)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path)
    compiler = parser.parse_args().compiler.resolve(strict=True)
    values = list(test_values())
    with tempfile.TemporaryDirectory(prefix="scarp-bigint-width-") as folder:
        source = Path(folder) / "widths.srp"
        source.write_text(
            "".join(f'print(bigint_bit_length(bigint("{v}")));\n' for v in values),
            encoding="utf8",
        )
        result = subprocess.run(
            [str(compiler), "exec", "--max-steps", "100000000", str(source)],
            capture_output=True, text=True, check=False,
        )
    if result.returncode != 0 or result.stderr:
        raise SystemExit(result.stderr or f"compiler exited with {result.returncode}")
    lines = result.stdout.splitlines()
    if len(lines) != len(values):
        raise SystemExit(f"expected {len(values)} results, got {len(lines)}")
    for value, line in zip(values, lines):
        if int(line) != value.bit_length():
            raise SystemExit(f"incorrect bit length for {value}: {line}")
    print(f"{len(lines)} signed exact bit lengths match the Python oracle")


if __name__ == "__main__":
    main()
