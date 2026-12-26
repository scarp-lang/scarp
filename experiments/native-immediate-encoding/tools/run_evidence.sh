#!/usr/bin/env bash
# Rerun the self-contained x86-64 native evidence without cloning or using credentials.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo 'ERROR: Native machine-code tests require Linux x86_64' >&2
  exit 2
fi
: "${CC:=cc}"
command -v python3 >/dev/null
command -v "$CC" >/dev/null
command -v objdump >/dev/null
mkdir -p logs vectors build
mode=${1:---quick}
if [[ "$mode" == '--full' ]]; then
  endpoint=1500; bits=1000; division=1000; branches=500; flags=1000; casts=1000; unaries=1000; sweep=512; clz=2500
elif [[ "$mode" == '--quick' ]]; then
  endpoint=80; bits=80; division=80; branches=40; flags=80; casts=80; unaries=80; sweep=32; clz=80
else
  echo 'usage: bash tools/run_evidence.sh [--quick|--full]' >&2
  exit 2
fi
printf 'mode=%s utc=%s\n' "$mode" "$(date -u +'%FT%TZ')"
python3 tools/compare_endpoint.py --seed 20261217 --random-per-shape "$endpoint" --out vectors/full-endpoint.csv --manifest logs/full-endpoint-opcodes.csv --log logs/full-endpoint.log
python3 tools/bits_probe.py --seed 82123 --random-per-shape "$bits" --out vectors/full-bits.csv --log logs/full-bits.log
python3 tools/compare_leading_zeros.py --seed 20261222 --random-per-shape "$clz" --out vectors/full-leading-zeros.csv --log logs/full-leading-zeros.log
python3 tools/constant_sweep.py --seed 20261224 --random-values-per-register "$sweep" --out vectors/full-constant-sweep.csv --log logs/full-constant-sweep.log
python3 tools/div_shift_probe.py --seed 20261215 --random-per-shape "$division" --out vectors/full-div-shift.csv --log logs/full-div-shift.log
python3 tools/failure_branch_probe.py --seed 20261216 --random-per-variant "$branches" --out vectors/full-failure-branches.csv --log logs/full-failure-branches.log
python3 tools/flags_preservation_probe.py --seed 20261218 --random-per-variant "$flags" --out vectors/full-flags.csv --log logs/full-flags.log
python3 tools/cast_probe.py --seed 20261220 --random-per-variant "$casts" --out vectors/full-cast.csv --log logs/full-cast.log
python3 tools/unary_compare_probe.py --seed 20261221 --random-per-variant "$unaries" --out vectors/full-unary-compare.csv --log logs/full-unary-compare.log
"$CC" -std=gnu11 -O2 -Wall -Wextra -Werror -fsanitize=undefined tools/crosscheck_arithmetic.c -o build/crosscheck_arithmetic
build/crosscheck_arithmetic vectors/full-endpoint.csv | tee logs/full-endpoint-c-oracle.log
"$CC" -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=undefined tools/crosscheck_leading_zeros.c -o build/crosscheck_leading_zeros
build/crosscheck_leading_zeros vectors/full-leading-zeros.csv | tee logs/full-leading-zeros-c-oracle.log
"$CC" -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=undefined tools/crosscheck_constant_mov.c -o build/crosscheck_constant_mov
build/crosscheck_constant_mov vectors/full-constant-sweep.csv | tee logs/full-constant-sweep-c-oracle.log
python3 tools/disassemble_samples.py
python3 tools/disassemble_leading_zeros.py
python3 tools/negative_controls.py
python3 tools/check_oracle_mutations.py
python3 tools/verify_bitvector_identity.py
python3 tools/verify_binary_delta.py
python3 tools/audit_vectors.py
python3 tools/verify_evidence.py --root .
python3 -m py_compile tools/*.py
printf 'SUCCESS: independent native evidence checks passed. Not a Scarp compiler build.\n'
