#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
printf 'started_utc=%s\n' "$(date -u +'%FT%TZ')" > logs/long-stress-status.txt
for phase in arithmetic bits division branches flags; do
    seconds=300
    if [[ $phase == flags ]]; then seconds=120; fi
    printf 'START %s utc=%s duration=%s\n' "$phase" "$(date -u +'%FT%TZ')" "$seconds" | tee -a logs/long-stress-status.txt
    python3 tools/stress_runner.py --phase "$phase" --seconds "$seconds" --checkpoint-seconds 15 \
        --seed 20261219 --out "logs/stress-${phase}-long.json" > "logs/stress-${phase}-long.console.log" 2>&1
    printf 'PASS %s utc=%s\n' "$phase" "$(date -u +'%FT%TZ')" | tee -a logs/long-stress-status.txt
done
printf 'COMPLETE utc=%s\n' "$(date -u +'%FT%TZ')" | tee -a logs/long-stress-status.txt
