#!/usr/bin/env python3
"""Independent machine-code fixed-width cast parity check (status 14, no Scarp compiler)."""
import argparse,csv,hashlib,random,time
from pathlib import Path
from arith_probe import Code,Executable,canon,MASK

def branch(c,cond):
 c.push(0x0f,cond);where=len(c.code);c.code.extend(b'\0'*4);return where

def emit_cast(from_bits,from_signed,to_bits,to_signed):
 c=Code();c.move(0,7);failure=[]
 if from_signed!=to_signed:
  c.push(0x48,0x85,0xc0) # test rax,rax
  c.imm64(2,14)
  failure.append(branch(c,0x88)) # js
 if to_bits!=64:
  c.move(1,0) # mov rcx,rax
  c.normalize(to_bits,to_signed)
  c.push(0x48,0x39,0xc8) # cmp rax,rcx
  c.imm64(2,14)
  failure.append(branch(c,0x85)) # jne
 c.push(0x31,0xd2,0xc3) # success status=0; ret
 end=len(c.code);c.push(0x31,0xc0,0xc3) # failure value0; ret
 for where in failure:c.code[where:where+4]=(end-(where+4)).to_bytes(4,'little',signed=True)
 return bytes(c.code)

def oracle(x,fb,fs,tb,ts):
 val=canon(x,fb,fs)
 lo=-(1<<(tb-1)) if ts else 0
 hi=(1<<(tb-1))-1 if ts else (1<<tb)-1
 if val<lo or val>hi: return 0,14
 return val&MASK,0

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--log',required=True);p.add_argument('--seed',type=int,default=20261220);p.add_argument('--random-per-variant',type=int,default=3000);a=p.parse_args()
 t0=time.monotonic();rng=random.Random(a.seed);cnt=0;fail=[];shapes=0;size=[]
 with open(a.out,'w',newline='') as fd:
  w=csv.writer(fd);w.writerow(['from_bits','from_signed','to_bits','to_signed','raw_hex','expected_hex','expected_status','observed_hex','observed_status','pass'])
  for fb in (8,16,32,64):
   for fs in (False,True):
    for tb in (8,16,32,64):
     for ts in (False,True):
      code=emit_cast(fb,fs,tb,ts);m=Executable(code);shapes+=1;size.append((fb,fs,tb,ts,len(code),hashlib.sha256(code).hexdigest()))
      fm=(1<<fb)-1
      edges=[0,1,2,3,7,127,128,255,256,32767,32768,65535,65536,(1<<(fb-1))-1,1<<(fb-1),fm-1,fm,MASK]
      for x in edges+[rng.getrandbits(fb) for _ in range(a.random_per_variant)]:
       exp=oracle(x,fb,fs,tb,ts)
       got=m.call(canon(x,fb,fs),0)
       good=exp==got
       w.writerow([fb,int(fs),tb,int(ts),f'{x&MASK:016x}',f'{exp[0]:016x}',exp[1],f'{got[0]:016x}',got[1],int(good)])
       cnt+=1
       if not good and len(fail)<25:fail.append((fb,fs,tb,ts,x,exp,got))
 Path(a.log).write_text('\n'.join([f'seed={a.seed}',f'variants={shapes}',f'cases={cnt}',f'failures={len(fail)}',f'elapsed_seconds={time.monotonic()-t0:.4f}']+['FAIL '+repr(x) for x in fail])+'\n')
 Path(a.log).with_name('cast_opcode_manifest.csv').write_text('from_bits,from_signed,to_bits,to_signed,size,sha256\n'+'\n'.join(','.join(map(str,x)) for x in size)+'\n')
 print(Path(a.log).read_text())
 if fail:raise SystemExit(1)
if __name__=='__main__':main()
