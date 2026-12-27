#!/usr/bin/env python3
"""Validate packed checked ABI return and MOV-flag-preserving branch sequences.

Standalone exact machine-code patterns. Does NOT invoke Scarp or prove source spans.
"""
import argparse,csv,hashlib,random,time
from pathlib import Path
from arith_probe import Code,Executable,MASK

CONDITIONS={"overflow":0x80,"below":0x82,"above_equal":0x83,"equal":0x84,"not_equal":0x85,"above":0x87,"sign":0x88,"greater_equal":0x8d}

def emit(operation,condition,status,span_id):
    c=Code()
    c.move(0,7);c.move(1,6)
    if operation=='test':c.push(0x48,0x85,0xc8)  # test rax, rcx
    elif operation=='cmp':c.push(0x48,0x39,0xc8)
    elif operation=='add':c.push(0x48,0x01,0xc8)
    else:raise AssertionError(operation)
    c.imm64(2,((span_id&0xffffffff)<<32)|(status&0xffffffff)) # preserve FLAGS
    c.push(0x0f,CONDITIONS[condition]);where=len(c.code);c.code.extend(b'\x00'*4)
    c.push(0x31,0xd2,0xc3) # success: no error
    failure=len(c.code);c.push(0x31,0xc0,0xc3)
    c.code[where:where+4]=(failure-(where+4)).to_bytes(4,'little',signed=True)
    return bytes(c.code)

def flags(operation,a,b):
    if operation=='test':
        r=a&b; cf=0;of=0
    elif operation=='add':
        t=a+b;r=t&MASK;cf=int(t>MASK);of=int(bool(((~(a^b))&(a^r))&(1<<63)))
    else:
        r=(a-b)&MASK;cf=int(a<b);of=int(bool(((a^b)&(a^r))&(1<<63)))
    sf=int(bool(r&(1<<63)));zf=int(r==0)
    value = r if operation=='add' else a  # TEST and CMP do not write RAX.
    return dict(overflow=of,below=cf,above_equal=1-cf,equal=zf,not_equal=1-zf,above=int(not cf and not zf),sign=sf,greater_equal=int(sf==of)),value

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--log',required=True);ap.add_argument('--seed',type=int,default=20261216);ap.add_argument('--random-per-variant',type=int,default=300);args=ap.parse_args()
    rng=random.Random(args.seed);start=time.monotonic();cnt=0;fails=[];shapes=0
    cases=[(0,0),(0,1),(1,0),(1,1),(MASK,0),(MASK,1),(1,MASK),(MASK,MASK),(1<<63,1<<63),((1<<63)-1,1),(1<<63,MASK)]
    with open(args.out,'w',newline='') as f:
        w=csv.writer(f);w.writerow(['operation','condition','status','span_id','a','b','want_value','want_packed','seen_value','seen_packed','pass'])
        for op in ('test','cmp','add'):
            for cond in CONDITIONS:
                # Include maximum u32 span IDs and all significant status bits.
                for status,span_id in ((1,0),(2,1),(3,0xffff),(5,0x7fffffff),(14,0xffffffff)):
                    m=Executable(emit(op,cond,status,span_id));shapes+=1
                    for i in range(args.random_per_variant+len(cases)):
                        a,b=cases[i] if i<len(cases) else (rng.getrandbits(64),rng.getrandbits(64))
                        fgs,r=flags(op,a,b)
                        active=fgs[cond]
                        packed=((span_id<<32)|status) if active else 0
                        expected=(0 if active else r,packed)
                        got=m.call(a,b)
                        ok=expected==got
                        cnt+=1
                        w.writerow([op,cond,status,span_id,f'{a:016x}',f'{b:016x}',f'{expected[0]:016x}',f'{expected[1]:016x}',f'{got[0]:016x}',f'{got[1]:016x}',int(ok)])
                        if not ok and len(fails)<25:fails.append((op,cond,status,span_id,a,b,expected,got))
    Path(args.log).write_text('\n'.join([f'seed={args.seed}',f'variants={shapes}',f'cases={cnt}',f'failures={len(fails)}',f'elapsed_seconds={time.monotonic()-start:.4f}']+['FAIL '+repr(z) for z in fails])+'\n')
    print(Path(args.log).read_text())
    if fails:raise SystemExit(1)
if __name__=='__main__':main()
