#!/usr/bin/env python3
"""Create reproducible ELF-independent raw opcode specimens for objdump."""
from pathlib import Path
import subprocess,csv,hashlib
from arith_probe import make_blob

root=Path(__file__).resolve().parent.parent
out=root/'samples';out.mkdir(exist_ok=True)
rows=[]
for signed in (False,True):
 for width in (8,16,32,64):
  for op in ('add','subtract','multiply'):
   for optimized in (False,True):
    blob=make_blob(op,'saturate',width,signed,optimized)
    name=f"sat-{op}-{'signed' if signed else 'unsigned'}{width}-{'optimized' if optimized else 'original'}"
    p=out/f'{name}.bin';p.write_bytes(blob)
    rows.append((name,len(blob),hashlib.sha256(blob).hexdigest()))
manifest=root/'logs'/'disassembly-manifest.csv';manifest.write_text('name,size_bytes,sha256\n'+'\n'.join(','.join(map(str,row)) for row in rows)+'\n')
output=[]
for name,size,_ in rows:
 p=out/f'{name}.bin'
 cmd=['objdump','-D','-b','binary','-m','i386:x86-64','-M','intel',str(p)]
 r=subprocess.run(cmd,capture_output=True,text=True)
 if r.returncode:raise RuntimeError(r.stderr)
 output.append(f'### {name} ({size} bytes)\n'+r.stdout)
(root/'logs'/'disassembly-saturation.txt').write_text('\n'.join(output))
print(f'Wrote {len(rows)} raw machine code specimens and disassembly; bytes total={sum(x[1] for x in rows)}')
