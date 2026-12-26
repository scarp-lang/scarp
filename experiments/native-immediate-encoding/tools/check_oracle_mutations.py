#!/usr/bin/env python3
"""Demonstrate that two independent C11 oracles reject deliberately poisoned CSV.

Uses scratch copies only; the original evidence vectors are never modified.
The corruption is test-only, not evidence of any Scarp compiler defect.
"""
import csv,json,os,subprocess,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent.parent
results=[]
with tempfile.TemporaryDirectory(prefix='scarp-c-oracle-mutations-') as temp:
    t=Path(temp)
    for stem,cfile,field in (
        ('leading-zeros','crosscheck_leading_zeros.c','optimized'),
        ('constant-sweep','crosscheck_constant_mov.c','orig_flags_hex'),
    ):
        rows=list(csv.DictReader((root/'vectors'/f'full-{stem}.csv').open(newline='')))
        assert len(rows)>0
        if stem=='leading-zeros':
            target=next(i for i,r in enumerate(rows) if int(r['value_raw'],16)&((1<<int(r['bits']))-1)==0)
            rows[target][field]=str(int(rows[target][field])+1)
        else:
            target=0
            rows[target][field]=f'{int(rows[target][field],16)^1:04x}'
        candidate=t/f'poisoned-{stem}.csv'
        with candidate.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        executable=t/('oracle-'+stem)
        cc=os.environ.get('CC','cc')
        subprocess.run([cc,'-std=c11','-O2','-Wall','-Wextra','-Werror','-fsanitize=undefined',
                        str(root/'tools'/cfile),'-o',str(executable)],check=True,capture_output=True,text=True)
        check=subprocess.run([str(executable),str(candidate)],capture_output=True,text=True)
        if check.returncode==0:raise RuntimeError(f'{stem} oracle did not reject test corruption')
        results.append({'fixture':stem,'field_mutated':field,'mutated_row':target,
                        'rejected_exit_code':check.returncode,'stderr':check.stderr.strip(),
                        'detected':True})
(root/'logs'/'c-oracle-mutation-checks.json').write_text(json.dumps({'tests':results,'passed':len(results),
   'note':'Poisoned disposable CSV copies only; originals remain intact.'},indent=2)+'\n')
print(f'PASS: {len(results)} intentional C-oracle data corruptions rejected; originals unchanged')
