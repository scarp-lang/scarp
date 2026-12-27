#!/usr/bin/env python3
"""Pure-integer property audit for 32-to-64 bit register-immediate encodings.

This is a finite machine-executed arithmetic audit, not Lean/SMT formal proof
and not Rust compiler integration. It tests the implementation's selection
algorithm and the two's-complement representation identity on boundary grids.
"""
import hashlib,json,random,time
from pathlib import Path
MASK=(1<<64)-1

def selector(value,reg):
    assert 0<=value<=MASK and reg in (2,8,9)
    signed=value if value<1<<63 else value-(1<<64)
    if value<=0xffffffff:
        size=5 if reg==2 else 6
        recovered=value&0xffffffff
        which='zeroextend32'
    elif -(1<<31)<=signed<=(1<<31)-1:
        size=7
        lo=value&0xffffffff
        recovered=lo if lo<1<<31 else lo|(0xffffffff<<32)
        which='signextend32'
    else:
        size=10
        recovered=value
        which='movabs64'
    return which,size,recovered

def expected(value,reg):
    if value<=0xffffffff:return 'zeroextend32',5 if reg==2 else 6
    if value>=0xffffffff80000000:return 'signextend32',7
    return 'movabs64',10

def main():
    p=Path(__file__).resolve().parent.parent/'logs'/'bitvector-proof-audit.json'
    start=time.monotonic();rng=random.Random(20261225)
    counts={};h=hashlib.sha256();n=0
    for region in range(6):
        for v in range(65536):
            if region==0:value=v
            elif region==1:value=0x80000000|v
            elif region==2:value=0xffffffff80000000|v
            elif region==3:value=0xffffffff00000000|v
            elif region==4:value=(1<<63)|v
            else:value=rng.getrandbits(64)
            for reg in (2,8,9):
                kind,length,recovered=selector(value,reg)
                assert recovered==value,(region,reg,value)
                assert (kind,length)==expected(value,reg),(region,reg,value,kind,length)
                counts[kind]=counts.get(kind,0)+1;n+=1
                if n%1024==0:h.update(f'{region}:{reg}:{value:016x}:{kind}:{length}'.encode())
    report={'tested_register_value_pairs':n,'seed':20261225,'per_encoding_case':counts,
       'sample_digest':h.hexdigest(),'elapsed_seconds':round(time.monotonic()-start,3),
       'note':'Finite bit-vector identity audit, NOT exhaustive 64-bit formal verification and NOT a compiler build.'}
    p.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    print('PASS bit-vector identity audit:',n,'register-value cases across 3 encodings')
if __name__=='__main__':main()
