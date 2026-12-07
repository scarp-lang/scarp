"""Check aliased integer products in an explicitly supplied Scarp checkout."""

import argparse
from pathlib import Path
import random
import subprocess
import sys
import tempfile


BASE = 10**9


def values():
    rng = random.Random(20261206)
    yield from (0, 1, -1, -(2**63), 2**63 - 1)
    for limbs in (7, 8, 9, 31, 32, 63, 64, 65, 127, 128, 129, 255, 257):
        yield BASE**limbs - 1
        yield -BASE**(limbs - 1)
        yield -(BASE**(limbs - 1) + rng.randrange(BASE**(limbs - 1)))
        yield BASE**(limbs - 1) + rng.randrange(BASE**(limbs - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path)
    args = parser.parse_args()
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(6000)  # Bounded generated fixtures exceed 4,300 digits.
    compiler = args.compiler.resolve(strict=True)
    source = []
    expected = []
    for index, value in enumerate(values()):
        x, y = f"x{index}", f"y{index}"
        source.extend((
            f'bind {x}=bigint("{value}");',
            f'bind {y}=bigint("{value}");',
            f"print(bigint_to_text({x}*{x}));",
            f"print(bigint_to_text({x}*{y}));",
            f"print(bigint_to_text({x}*(-{x})));",
            f"print(bigint_to_text(bigint_pow({x},2)));",
        ))
        square = value * value
        expected.extend(map(str, [square, square, -square, square]))
    with tempfile.TemporaryDirectory(prefix="scarp-bigint-squares-") as folder:
        path = Path(folder) / "squares.srp"
        path.write_text("\n".join(source) + "\n", encoding="utf-8")
        run = subprocess.run(
            [str(compiler), "exec", "--max-steps", "100000000", str(path)],
            text=True, capture_output=True, check=False,
        )
    if run.returncode != 0 or run.stderr:
        raise SystemExit(run.stderr or f"compiler exited with {run.returncode}")
    actual = run.stdout.splitlines()
    if len(actual) != len(expected):
        raise SystemExit(f"expected {len(expected)} results, got {len(actual)}")
    for index, (found, wanted) in enumerate(zip(actual, expected)):
        if found != wanted:
            raise SystemExit(f"result {index}: expected {wanted}, found {found}")
    print(f"{len(actual)} exact integer results across {len(actual) // 4} magnitudes")


if __name__ == "__main__":
    main()
