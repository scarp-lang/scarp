#!/usr/bin/env python3
"""Audit checksum and paired-trial integrity of exploratory native timings."""
import csv,json,statistics
from collections import defaultdict
from pathlib import Path
root=Path(__file__).resolve().parent.parent
source=root/'logs'/'native-benchmarks.csv';groups=defaultdict(dict)
with source.open(newline='') as f:
    for row in csv.DictReader(f):
        key=(row['label'],int(row['trial']))
        if row['variant'] not in ('original','optimized') or row['variant'] in groups[key]:
            raise RuntimeError(f'Duplicate/invalid benchmark row: {row}')
        if int(row['iterations'])!=1_500_000 or float(row['ns_per_call'])<=0:
            raise RuntimeError(f'Bad timing metadata: {row}')
        groups[key][row['variant']]=row
labels=sorted({label for label,_ in groups})
if len(labels)!=4 or len(groups)!=28:raise RuntimeError('Incomplete benchmark matrix')
summary={}
for label in labels:
    originals=[];candidates=[]
    for trial in range(7):
        pair=groups[(label,trial)]
        if set(pair)!={'original','optimized'}:raise RuntimeError('Missing counterpart')
        orig,opt=pair['original'],pair['optimized']
        if orig['checksum']!=opt['checksum']:raise RuntimeError(f'Native value checksum mismatch: {label}, trial {trial}')
        originals.append(float(orig['ns_per_call']))
        candidates.append(float(opt['ns_per_call']))
    summary[label]={'trials':7,'median_original_ns':statistics.median(originals),
                    'median_candidate_ns':statistics.median(candidates),
                    'median_ratio':statistics.median(candidates)/statistics.median(originals)}
path=root/'logs'/'native-benchmarks-audit.json'
path.write_text(json.dumps({'result':'PASS','paired_trials':28,'rows':56,'labels':summary,
 'note':'Standalone machine-byte specimens, NOT Scarp compiled artifacts or product speedup evidence.'},indent=2,sort_keys=True)+'\n')
print('PASS 56 timed rows / 28 checksum-matched pairs / 4 native-body specimens')
