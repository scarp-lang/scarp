#!/usr/bin/env python3
"""Differential x86-64 CPU test of 7-byte BSR-zero sentinel MOV vs 10-byte MOVABS."""
import argparse,csv,hashlib,random,time
from pathlib import Path
from arith_probe import Executable,canon,MASK
from bits_probe import emit_bits,oracle

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--log',required=True);p.add_argument('--seed',type=int,default=20261222);p.add_argument('--random-per-shape',type=int,default=2500);a=p.parse_args()
 rng=random.Random(a.seed);start=time.monotonic();count=0;fails=[];sizes=[]
 with open(a.out,'w',newline='') as f:
  w=csv.writer(f);w.writerow(['bits','signed','value_raw','expected','original','optimized','pass'])
  for bits in (8,16,32,64):
   for signed in (False,True):
    base=emit_bits('leading_zeros',bits,signed,False)
    opt=emit_bits('leading_zeros',bits,signed,True)
    assert len(base)-len(opt)==3
    sizes.append((bits,int(signed),len(base),len(opt),hashlib.sha256(base).hexdigest(),hashlib.sha256(opt).hexdigest()))
    old=Executable(base);new=Executable(opt)
    edges=[0,1,2,3,7,15,127,128,255,256,32767,32768,65535,(1<<(bits-1))-1,1<<(bits-1),(1<<bits)-1,MASK]
    for v in edges+[rng.getrandbits(bits) for _ in range(a.random_per_shape)]:
     expected=oracle('leading_zeros',bits,signed,v,0)
     observed=old.call(canon(v,bits,signed),0)
     optimized=new.call(canon(v,bits,signed),0)
     okay=expected==observed==optimized
     w.writerow([bits,int(signed),f'{v&MASK:016x}',expected[0],observed[0],optimized[0],int(okay)])
     count+=1
     if not okay and len(fails)<20:fails.append((bits,signed,v,expected,observed,optimized))
 Path(a.log).write_text('\n'.join([f'seed={a.seed}',f'variants={len(sizes)}',f'cases={count}',f'failures={len(fails)}',f'saved_bytes_per_variant=3',f'elapsed_seconds={time.monotonic()-start:.4f}']+['FAIL '+repr(x) for x in fails])+'\n')
 Path(a.log).with_name('leading_zero_opcode_manifest.csv').write_text('bits,signed,original_bytes,optimized_bytes,original_sha256,candidate_sha256\n'+'\n'.join(','.join(map(str,t)) for t in sizes)+'\n')
 print(Path(a.log).read_text())
 if fails:raise SystemExit(1)
if __name__=='__main__':main()
