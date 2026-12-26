#!/usr/bin/env python3
"""Reproducibly package real compiler engineering evidence, excluding build caches."""
from pathlib import Path
import hashlib,json,zipfile,time

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT.parent/'Scarp-Low-Level-Compiler-Engineering-Evidence.zip'
PREFIX='Scarp-Low-Level-Compiler-Engineering-Evidence/'

def selected_files():
    for p in (ROOT/'START-HERE.md',ROOT/'PR-SUGGESTION.txt',ROOT/'SESSION-TIMELINE.md'):
        if p.is_file():yield p
    for folder,patterns in (
       ('documents',('*.md',)),
       ('patches',('*.patch',)),
       ('tools',('*.py','*.sh','*.c','*.S')),
       ('samples',('*.bin',)),
       ('vectors',('full-*.csv',)),
       ('logs',(
           'full-*.log','full-*.csv','*-opcode-manifest.csv',
           'disassembly-*.txt','disassembly-*.csv','asm-*.txt','llvm-asm-*.txt','assembler-verification.log','negative-controls.json','bitvector-proof-audit.json','binary-delta-audit.json','c-oracle-mutation-checks.json','patch-validation.txt',
           'clean-quick-replay.log','clean-full-replay.log','final-static-quality-gate.log','seeded-replay-verification.log','tool-versions.txt',
           'unrun-compiler-checks.txt','evidence-verification.json',
           'independent-vector-audit.json',
           'long-stress-status.txt','long-stress-supervisor.log',
           'stress-*-long.console.log','stress-*-long.json',
           'native-benchmarks.csv','native-benchmarks-summary.md','native-benchmarks-audit.json','native-benchmark-run.log',
       )),
    ):
        base=ROOT/folder
        for pattern in patterns:
            if base.exists():yield from base.glob(pattern)

def main():
    paths=sorted(set(p for p in selected_files() if p.is_file()))
    assert (ROOT/'START-HERE.md') in paths
    assert (ROOT/'SESSION-TIMELINE.md') in paths
    assert (ROOT/'patches/compact-native-immediates.patch') in paths
    assert sum(p.name.startswith('full-') and p.parent.name=='vectors' for p in paths)==9
    # Audit the five staged stress phases plus the separately timed leading-zero and constant-sweep phases.
    status=(ROOT/'logs/long-stress-status.txt').read_text()
    if 'COMPLETE utc=' not in status:
        raise RuntimeError('Cannot package an unfinished long-running validation')
    results=[p for p in paths if p.name.startswith('stress-') and p.name.endswith('-long.json')]
    if len(results)!=7:
        raise RuntimeError(f'Expected seven completed stress JSON reports, got {len(results)}')
    assert {p.name.removeprefix('stress-').removesuffix('-long.json') for p in results} == {
        'arithmetic','bits','division','branches','flags','leadingzero','constant'
    }
    for p in results:
        obj=json.loads(p.read_text())
        if obj['failures']!=0 or obj['elapsed_seconds'] < obj['requested_seconds']:
            raise RuntimeError(f'Incomplete or failed stress test: {p.name}')
    audit=json.loads((ROOT/'logs/independent-vector-audit.json').read_text())
    verification=json.loads((ROOT/'logs/evidence-verification.json').read_text())
    if audit['total_audited'] < 500_000:
        raise RuntimeError('Missing large recorded-data validation')
    for p in paths:
        if p.parent.name=='vectors' and p.name.startswith('full-') and p.suffix=='.csv':
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            if digest!=audit['files'][p.name]['sha256'] or digest!=verification['files'][p.name]['sha256']:
                raise RuntimeError(f'CSV was edited after independent audit: {p.name}')
            if audit['files'][p.name]['audited_rows']!=verification['files'][p.name]['rows']:
                raise RuntimeError(f'CSV count audit conflicts with independent verification: {p.name}')
    if len(verification['files'])!=9 or audit['total_audited']!=verification['total_rows']:
        raise RuntimeError('Conflicting evidence manifests')
    if 'PASS: 9 full seeded CSVs exactly reproduced byte-for-byte' not in (ROOT/'logs/seeded-replay-verification.log').read_text():
        raise RuntimeError('Full byte-for-byte independent replay check missing')
    if not (ROOT/'logs/native-benchmarks-audit.json').is_file():
        raise RuntimeError('Exploratory benchmark integrity report missing')
    bench=json.loads((ROOT/'logs/native-benchmarks-audit.json').read_text())
    if bench.get('result')!='PASS' or bench.get('paired_trials')!=28 or bench.get('rows')!=56:
        raise RuntimeError('Benchmark evidence incomplete or inconsistent')
    entries=[]
    for p in paths:
        if p.is_symlink():raise RuntimeError('No symlinks allowed')
        entries.append({'path':p.relative_to(ROOT).as_posix(),
            'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
            'size_bytes':p.stat().st_size})
    manifest={'archive_intent':'Independent, source-scoped low-level evidence; Rust compiler integration NOT run.',
        'repository':'https://github.com/scarp-lang/scarp',
        'last_verified_base':'56e1e5f9386df4b7428e4f0d56214b1bac46f988',
        'files':entries,'file_count':len(entries)}
    (ROOT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    paths.append(ROOT/'MANIFEST.json')
    sums=''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n' for p in sorted(paths))
    (ROOT/'SHA256SUMS').write_text(sums)
    paths.append(ROOT/'SHA256SUMS')
    with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in sorted(paths):
            ar=PREFIX+p.relative_to(ROOT).as_posix()
            zi=zipfile.ZipInfo(ar,date_time=(2026,12,14,0,0,0))
            zi.compress_type=zipfile.ZIP_DEFLATED
            zi.external_attr=0o100644 <<16
            z.writestr(zi,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(OUT) as z:
        failed=z.testzip()
        assert failed is None,failed
        assert len(z.namelist())==len(paths)
    print(f'Created: {OUT}')
    print(f'Files: {len(paths)}; compressed MB: {OUT.stat().st_size/1_000_000:.3f}; size bytes: {OUT.stat().st_size}')
    print(f'SHA256: {hashlib.sha256(OUT.read_bytes()).hexdigest()}')
if __name__=='__main__':main()
