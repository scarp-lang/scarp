#!/usr/bin/env python3
"""Time-bounded native machine-code stress validation; bounded summaries only.

No generated multi-gigabyte traces. Ordinary CSV vectors are produced separately
by the deterministic full-evidence scripts. This stress audit remains independent
of any Rust compiler build and should never be treated as Scarp integration CI.
"""
from __future__ import annotations
import argparse,hashlib,random,time,platform,sys,json
from pathlib import Path
from arith_probe import Executable,make_blob,oracle as arith_oracle,canon,MASK
from bits_probe import emit_bits,oracle as bits_oracle,METHODS
from div_shift_probe import guarded_binary,oracle as div_oracle
from failure_branch_probe import emit as emit_branch,flags as branch_flags,CONDITIONS
from flags_preservation_probe import make_code,FLAGS_MASK
from audit_vectors import cmp_flags

def register_variants(phase):
    variants=[]
    if phase=='arithmetic':
        for bits in (8,16,32,64):
            for signed in (False,True):
                for op in ('add','subtract','multiply'):
                    for mode in ('wrap','overflow','saturate'):
                        variants.append(((op,mode,bits,signed),
                            (Executable(make_blob(op,mode,bits,signed,False)),
                             Executable(make_blob(op,mode,bits,signed,True)))))
    elif phase=='bits':
        for bits in (8,16,32,64):
            for signed in (False,True):
                for op in METHODS:
                    variants.append(((op,bits,signed),Executable(emit_bits(op,bits,signed))))
    elif phase=='division':
        for bits in (8,16,32,64):
            for signed in (False,True):
                for op in ('divide','remainder','shift_left','shift_right','unsigned_right'):
                    variants.append(((op,bits,signed),Executable(guarded_binary(op,bits,signed))))
    elif phase=='branches':
        for op in ('test','cmp','add'):
            for cond in CONDITIONS:
                for status,span in ((1,0),(2,1),(3,0xffff),(5,0x7fffffff),(14,0xffffffff)):
                    variants.append(((op,cond,status,span),Executable(emit_branch(op,cond,status,span))))
    elif phase=='constant':
        values=[0,1,2,127,128,255,0x7fffffff,0x80000000,0xffffffff,
                0x100000000,0xffffffff7fffffff,0xffffffff80000000,
                0xffffffffffffffff,0x7fffffffffffffff,0x8000000000000000]
        generator=random.Random(20261224)
        for reg in (2,8,9):
            for value in values+[generator.getrandbits(64) for _ in range(512)]:
                variants.append(((reg,value),
                    (Executable(make_code(reg,value,False)),
                     Executable(make_code(reg,value,True)))))
    elif phase=='leadingzero':
        for bits in (8,16,32,64):
            for signed in (False,True):
                variants.append(((bits,signed),
                    (Executable(emit_bits('leading_zeros',bits,signed,False)),
                     Executable(emit_bits('leading_zeros',bits,signed,True)))))
    elif phase=='flags':
        for reg in (2,8,9):
            for value in (0,1,255,0x7fffffff,0x80000000,0xffffffff,MASK,(1<<63)-1,0xffffffff80000000):
                variants.append(((reg,value),(
                    Executable(make_code(reg,value,False)),Executable(make_code(reg,value,True)))))
    return variants

def scenario(rng,bits):
    mask=(1<<bits)-1
    edges=[0,1,2,3,7,15,16,31,32,63,64,127,128,255,256,65535,
        (1<<(bits-1))-1,1<<(bits-1),mask-1,mask,MASK]
    choice=rng.randrange(7)
    if choice==0:return rng.choice(edges),rng.choice(edges)
    if choice==1:return rng.choice(edges),rng.getrandbits(bits)
    if choice==2:return rng.getrandbits(bits),rng.choice(edges)
    if choice==3:return rng.getrandbits(bits),rng.getrandbits(bits)
    if choice==4:return rng.getrandbits(bits),rng.randrange(-4,260)
    if choice==5:return rng.getrandbits(bits),0
    return rng.getrandbits(bits),rng.getrandbits(bits)

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',required=True,choices=('arithmetic','bits','division','branches','flags','leadingzero','constant'))
    p.add_argument('--seconds',type=float,default=120);p.add_argument('--seed',type=int,default=20261219)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint-seconds',type=float,default=15)
    a=p.parse_args()
    assert platform.system()=='Linux' and platform.machine()=='x86_64'
    if a.seconds<0:raise SystemExit('seconds must be >=0')
    variants=register_variants(a.phase); rng=random.Random(a.seed);n=0;failure=None;start=time.monotonic();checkpoint=start+a.checkpoint_seconds
    counters={str(key):0 for key,_ in variants}
    history=[];h=hashlib.sha256()
    while time.monotonic()-start<a.seconds:
        # Loop all shapes so the phase never starves an edge variant.
        for key, machine in variants:
            if a.phase=='arithmetic':
                op,mode,bits,sign=key;x,y=scenario(rng,bits)
                exp=arith_oracle(x,y,op,mode,bits,sign)
                l,r=canon(x,bits,sign),canon(y,bits,sign)
                result=machine[0].call(l,r)
                second=machine[1].call(l,r)
                good=(exp==result==second)
            elif a.phase=='bits':
                op,bits,sign=key;x,y=scenario(rng,bits)
                exp=bits_oracle(op,bits,sign,x,y)
                result=machine.call(canon(x,bits,sign),y&MASK)
                good=(exp==result)
            elif a.phase=='division':
                op,bits,sign=key;x,y=scenario(rng,bits)
                exp=div_oracle(op,bits,sign,x,y)
                result=machine.call(canon(x,bits,sign),canon(y,bits,sign))
                good=(exp==result)
            elif a.phase=='branches':
                op,cond,status,span=key;x,y=rng.getrandbits(64),rng.getrandbits(64)
                if rng.randrange(10)==0: y=rng.choice([0,1,x,MASK])
                fgs,r=branch_flags(op,x,y);active=fgs[cond]
                exp=(0 if active else r,((span<<32)|status) if active else 0)
                result=machine.call(x,y);good=(exp==result)
            elif a.phase=='constant':
                reg,value=key;x,y=scenario(rng,64)
                result=machine[0].call(x,y);second=machine[1].call(x,y)
                exp=(value,cmp_flags(x,y))
                good=(result[0]==second[0]==value and
                      (result[1]&FLAGS_MASK)==(second[1]&FLAGS_MASK)==exp[1])
            elif a.phase=='leadingzero':
                bits,sign=key;x,y=scenario(rng,bits)
                exp=bits_oracle('leading_zeros',bits,sign,x,0)
                result=machine[0].call(canon(x,bits,sign),0)
                second=machine[1].call(canon(x,bits,sign),0)
                good=(exp==result==second)
            else:
                reg,value=key;x,y=rng.getrandbits(64),rng.getrandbits(64)
                result=machine[0].call(x,y);second=machine[1].call(x,y)
                exp=(value,result[1]&FLAGS_MASK)
                good=(result[0]==second[0]==value and (result[1]&FLAGS_MASK)==(second[1]&FLAGS_MASK))
            n+=1;counters[str(key)]+=1
            if n%1000==0:
                h.update(repr((key,x,y,exp,result,good)).encode())
            if not good:
                failure={'variant':repr(key),'a':x,'b':y,'expected':repr(exp),'actual':repr(result),'alternative':repr(second) if a.phase in ('arithmetic','flags','leadingzero','constant') else None}
                break
        now=time.monotonic()
        if now>=checkpoint:
            msg={'phase':a.phase,'elapsed_seconds':round(now-start,2),'verified_cases':n,'failures':0 if failure is None else 1}
            history.append(msg)
            print(json.dumps(msg),flush=True)
            checkpoint=now+a.checkpoint_seconds
        if failure is not None:break
    total=time.monotonic()-start
    report={'phase':a.phase,'seed':a.seed,'requested_seconds':a.seconds,'elapsed_seconds':round(total,6),
        'variants':len(variants),'verified_cases':n,'minimum_per_variant':min(counters.values()),
        'maximum_per_variant':max(counters.values()),'failures':0 if failure is None else 1,
        'stream_sample_sha256':h.hexdigest(),'checkpoints':history,'first_failure':failure,
        'platform':platform.platform(),'python':sys.version.split()[0]}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('checkpoints','first_failure')},sort_keys=True),flush=True)
    if failure is not None:raise SystemExit(1)

if __name__=='__main__':main()
