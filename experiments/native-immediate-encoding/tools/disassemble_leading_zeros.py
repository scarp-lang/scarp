#!/usr/bin/env python3
"""Produce real baseline/candidate BSR-zero-sentinel code bytes and disassembly."""
import csv,hashlib,subprocess
from pathlib import Path
from bits_probe import emit_bits

root=Path(__file__).resolve().parent.parent
output=root/'samples';output.mkdir(exist_ok=True)
manifest=[];assembly=[]
for width in (8,16,32,64):
    for signed in (False,True):
        for candidate in (False,True):
            label=f'clz-{width}-{ "signed" if signed else "unsigned" }-{ "candidate" if candidate else "baseline" }'
            blob=emit_bits('leading_zeros',width,signed,candidate)
            path=output/(label+'.bin');path.write_bytes(blob)
            manifest.append((label,len(blob),hashlib.sha256(blob).hexdigest()))
            cmd=['objdump','-D','-b','binary','-m','i386:x86-64','-M','intel',str(path)]
            proc=subprocess.run(cmd,text=True,capture_output=True,check=True)
            assembly.append(f'### {label} ({len(blob)} bytes)\n'+proc.stdout)
with (root/'logs'/'disassembly-leading-zeros-manifest.csv').open('w',newline='') as fp:
    writer=csv.writer(fp);writer.writerow(['label','size_bytes','sha256']);writer.writerows(manifest)
(root/'logs'/'disassembly-leading-zeros.txt').write_text('\n'.join(assembly))
print(f'PASS {len(manifest)} raw baseline/candidate BSR/CMOVZ specimens and disassemblies')
