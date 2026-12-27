#!/usr/bin/env python3
"""Independent baseline/candidate native-machine differential and size evidence."""
import argparse,csv,hashlib,random,time
from pathlib import Path
from arith_probe import Executable,make_blob,oracle,canon,cases_for,MASK

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--log',required=True);p.add_argument('--manifest',required=True);p.add_argument('--random-per-shape',type=int,default=5000);p.add_argument('--seed',type=int,default=20261217);args=p.parse_args()
 rng=random.Random(args.seed);start=time.monotonic();shapes=0;cases=0;failed=[];saved=0;count_changed=0
 with open(args.out,'w',newline='') as out,open(args.manifest,'w',newline='') as man:
  w=csv.writer(out);w.writerow(['operation','mode','bits','signed','a_hex','b_hex','oracle_hex','oracle_flag','original_hex','original_flag','optimized_hex','optimized_flag','pass'])
  mw=csv.writer(man);mw.writerow(['operation','mode','bits','signed','original_size','optimized_size','saved','original_sha256','optimized_sha256'])
  for bits in (8,16,32,64):
   for signed in (False,True):
    for op in ('add','subtract','multiply'):
     for mode in ('wrap','overflow','saturate'):
      original_bytes=make_blob(op,mode,bits,signed,False)
      optimized_bytes=make_blob(op,mode,bits,signed,True)
      saved+=len(original_bytes)-len(optimized_bytes)
      count_changed+=int(original_bytes!=optimized_bytes)
      mw.writerow([op,mode,bits,int(signed),len(original_bytes),len(optimized_bytes),len(original_bytes)-len(optimized_bytes),hashlib.sha256(original_bytes).hexdigest(),hashlib.sha256(optimized_bytes).hexdigest()])
      old=Executable(original_bytes);new=Executable(optimized_bytes);shapes+=1
      for a,b in cases_for(rng,bits,signed,args.random_per_shape):
       l,r=canon(a,bits,signed),canon(b,bits,signed)
       expectation=oracle(a,b,op,mode,bits,signed)
       before=old.call(l,r);after=new.call(l,r)
       ok=(expectation==before==after)
       w.writerow([op,mode,bits,int(signed),f'{a&MASK:016x}',f'{b&MASK:016x}',f'{expectation[0]:016x}',expectation[1],f'{before[0]:016x}',before[1],f'{after[0]:016x}',after[1],int(ok)])
       cases+=1
       if not ok and len(failed)<20:failed.append((op,mode,bits,signed,a,b,expectation,before,after))
 Path(args.log).write_text('\n'.join([f'seed={args.seed}',f'random_per_shape={args.random_per_shape}',f'shapes={shapes}',f'cases={cases}',f'failures={len(failed)}',f'changed_shapes={count_changed}',f'combined_bytes_saved_over_all_variants={saved}',f'elapsed_seconds={time.monotonic()-start:.4f}']+['FAIL '+repr(x) for x in failed])+'\n')
 print(Path(args.log).read_text())
 if count_changed!=21 or saved!=82:raise SystemExit(f'Unexpected opcode size matrix: {count_changed=} {saved=}')
 if failed:raise SystemExit(1)
if __name__=='__main__':main()
