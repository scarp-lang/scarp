#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CC:=cc}"
mkdir -p build logs
"$CC" -std=c11 -O2 -Wall -Wextra -Werror tools/benchmark_endpoints.c -o build/benchmark_endpoints
# Disassemble samples first if running on a clean replay.
if [[ ! -f samples/sat-add-unsigned8-original.bin ]]; then python3 tools/disassemble_samples.py; fi
printf 'label,variant,trial,iterations,total_ns,ns_per_call,checksum\n' > logs/native-benchmarks.csv
for spec in 'sat-add-unsigned8 8 0' 'sat-subtract-unsigned64 64 0' 'sat-multiply-signed32 32 1' 'sat-add-signed64 64 1'; do
  read -r label width signed <<< "$spec"
  # Drop each sub-command's header.
  build/benchmark_endpoints "samples/${label}-original.bin" "samples/${label}-optimized.bin" "$label" "$width" "$signed" 1500000 7 | tail -n +2 >> logs/native-benchmarks.csv
done
python3 tools/summarize_benchmarks.py
python3 tools/verify_benchmarks.py
