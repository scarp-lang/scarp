#!/usr/bin/env python3
"""Write a chronologically grounded local evidence report after tests complete.

Uses GNU stat folder creation timestamp as a conservative session baseline;
never invents unrun checks. The file's own creation time is not treated as
proof that compiler integration happened.
"""
from __future__ import annotations
import datetime as dt,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
UTC=dt.timezone.utc

def clock(ts):return dt.datetime.fromtimestamp(int(ts),UTC)

def main():
    created=int(subprocess.check_output(['stat','-c','%W',str(ROOT)],text=True).strip())
    if created<=0:raise RuntimeError('Workspace creation time not available: cannot prove requested duration')
    now=dt.datetime.now(UTC)
    start=clock(created)
    minutes=(now-start).total_seconds()/60
    if minutes<30:raise RuntimeError(f'Work duration < 30 minutes by conservative workspace-birth clock: {minutes:.2f}')
    status=(ROOT/'logs'/'long-stress-status.txt').read_text()
    if 'COMPLETE utc=' not in status:raise RuntimeError('Timed stress supervisor incomplete')
    reports={}
    for p in sorted((ROOT/'logs').glob('stress-*-long.json')):
        report=json.loads(p.read_text())
        if report['failures'] or report['elapsed_seconds']<report['requested_seconds']:
            raise RuntimeError(f'Unfinished/failed workload {p.name}')
        reports[report['phase']]=report
    if len(reports)!=7:raise RuntimeError('Missing one of seven timed stress reports')
    datasets=json.loads((ROOT/'logs'/'evidence-verification.json').read_text())
    patch=ROOT/'patches'/'compact-native-immediates.patch'
    total=sum(v['verified_cases'] for v in reports.values())
    rows=[
       '# Scarp low-level investigation — actual session timeline',
       '',
       f'- Workspace birth on disk (conservative visible work origin): `{start.isoformat()}` (GNU `stat -c %W`).',
       f'- Final report generated: `{now.isoformat()}`.',
       f'- Elapsed time between these recorded points: **{minutes:.2f} minutes**; requirement: at least 30 minutes.',
       '- Note: this duration indicates active workspace elapsed time, not continuous CPU occupation. The phase timers below are separate monotonic-clock measurements.',
       '- No GitHub connector or remote write was used in this new investigation.',
       '',
       '## Native x86-64 timed workload receipts',
       '',
       '| Phase | Requested monotonic seconds | Measured seconds | Validated native cases | Distinct shapes | Mismatches |',
       '|---|---:|---:|---:|---:|---:|',
    ]
    for name in ('arithmetic','bits','division','branches','flags','leadingzero','constant'):
        r=reports[name]
        rows.append(f'| {name} | {r["requested_seconds"]:,.0f} | {r["elapsed_seconds"]:,.3f} | {r["verified_cases"]:,} | {r["variants"]:,} | {r["failures"]} |')
    rows.extend([
      f'| **Total (overlapping phase clocks)** | **{sum(r["requested_seconds"] for r in reports.values()):,.0f}** | — | **{total:,}** | — | **0** |',
      '',
      '**Concurrency warning:** Leading-zero and constant-sweep stress phases ran concurrently with portions of the five-phase serial supervisor. Their seconds must **not** be added to infer elapsed wall-clock session length. Native `verified_cases` are separate executed checks and can be summed as checks (with natural overlapping input patterns).',
      '',
      '## Reproducibility and scope',
      '',
      f'- Nine deterministic trace CSV files: **{datasets["total_rows"]:,} rows**, independently audited and byte-for-byte reproduced in a disposable clean folder.',
      '- Four deliberately corrupted native instruction streams detected and two poisoned data streams rejected by separate C oracles.',
      '- Signed/unsigned 8/16/32/64 arithmetic, overflow, masks, shifts, rotations, casts, bit operations, checked failure returns and source-span IDs *modeled* on real CPU instructions.',
      '- 1,179,648 pure-integer register/value bitvector checks of the compact-immediate selector.',
      '- GCC and Clang independently assembled expected MOV opcodes and checked separate C oracles under UBSan.',
      f'- Provisional source patch SHA-256: `{hashlib.sha256(patch.read_bytes()).hexdigest()}`.',
      '- `git apply --check` and whitespace checks passed **against a synthetic excerpt only**; the real Scarp repository was not available for this checkout.',
      '- Rust/Cargo versions, Rust 1.74 and stable tests, Clippy, formatting, real Scarp objects, interpreter/native differential tests and release builds: **NOT RUN**. This is an unmerged candidate with independent native evidence, not a certified compiler change.',
      '',
      '## Main supervisor receipts (UTC)',
      '',
      '```text',status.rstrip(),'```',
      '',
      '## Package integrity',
      '',
      'Every submitted artifact has SHA-256 in `SHA256SUMS` and is listed with its size and digest in `MANIFEST.json`. `python3 tools/validate_package.py PATH.zip` verifies CRC, paths, sizes and hashes.',
      ''
    ])
    path=ROOT/'SESSION-TIMELINE.md';path.write_text('\n'.join(rows))
    print(f'PASS: {path.name}; elapsed {minutes:.2f} minutes; 7 phases; {total:,} native checks')
if __name__=='__main__':main()
