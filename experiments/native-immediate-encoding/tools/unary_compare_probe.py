#!/usr/bin/env python3
"""Independent machine-code x86-64 fixed unary and signed/unsigned comparisons."""
import argparse,random,time,csv,hashlib
from pathlib import Path
from arith_probe import Code,Executable,canon,MASK

OPS=('eq','ne','lt','le','gt','ge')
COND_S={'eq':0x94,'ne':0x95,'lt':0x9c,'le':0x9e,'gt':0x9f,'ge':0x9d}
COND_U={'eq':0x94,'ne':0x95,'lt':0x92,'le':0x96,'gt':0x97,'ge':0x93}

def branch(c,cond):
 c.push(0x0f,cond);where=len(c.code);c.code.extend(b'\x00'*4);return where

def emitter(op,width,signed):
 c=Code();c.move(0,7);c.move(1,6);failure=[]
 if op in OPS:
  cc=(COND_S if signed else COND_U)[op]
  c.push(0x48,0x39,0xc8) # cmp rax,rcx
  c.push(0x0f,cc,0xc0) # setcc al
  c.push(0x0f,0xb6,0xc0) # movzx eax,al
 elif op=='bitnot':
  c.push(0x48,0xf7,0xd0);c.normalize(width,signed)
 elif op=='negate':
  if signed:
   c.push(0x48,0xf7,0xd8) # neg rax
   c.imm64(2,1);failure.append(branch(c,0x80)) # jo
   if width!=64:
    c.move(1,0);c.normalize(width,True)
    c.push(0x48,0x39,0xc8);c.imm64(2,1);failure.append(branch(c,0x85))
  else:
   c.push(0x48,0x85,0xc0);c.imm64(2,1);failure.append(branch(c,0x85))
 else:raise AssertionError(op)
 c.push(0x31,0xd2,0xc3);end=len(c.code)
 c.push(0x31,0xc0,0xc3)
 for w in failure:c.code[w:w+4]=(end-(w+4)).to_bytes(4,'little',signed=True)
 return bytes(c.code)

def oracle(op,width,signed,a,b):
 a=canon(a,width,signed);b=canon(b,width,signed)
 if op in OPS:
  value={'eq':lambda:a==b,'ne':lambda:a!=b,'lt':lambda:a<b,'le':lambda:a<=b,'gt':lambda:a>b,'ge':lambda:a>=b}[op]()
  return int(value),0
 if op=='bitnot': return canon(~a,width,signed)&MASK,0
 if op=='negate':
  minv=-(1<<(width-1)) if signed else 0
  if not signed:return (0,0) if a==0 else (0,1)
  if a==minv:return 0,1
  return canon(-a,width,signed)&MASK,0
 raise AssertionError(op)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--log',required=True);p.add_argument('--seed',type=int,default=20261221);p.add_argument('--random-per-variant',type=int,default=1000);a=p.parse_args()
 rng=random.Random(a.seed);start=time.monotonic();variants=0;checks=0;fails=[];size=[]
 with open(a.out,'w',newline='') as f:
  w=csv.writer(f);w.writerow(['op','width','signed','a_hex','b_hex','expected_hex','expected_status','observed_hex','observed_status','pass'])
  for width in (8,16,32,64):
   mx=(1<<width)-1
   edges=[0,1,2,3,7,127,128,255,256,32767,32768,65535,(1<<(width-1))-1,1<<(width-1),mx-1,mx,MASK]
   for signed in (False,True):
    for op in (*OPS,'bitnot','negate'):
     code=emitter(op,width,signed);machine=Executable(code);variants+=1
     size.append((op,width,int(signed),len(code),hashlib.sha256(code).hexdigest()))
     cases=[(x,y) for x in edges for y in edges]
     cases += [(rng.getrandbits(width),rng.choice(edges) if rng.randrange(2) else rng.getrandbits(width)) for _ in range(a.random_per_variant)]
     for x,y in cases:
      exp=oracle(op,width,signed,x,y)
      got=machine.call(canon(x,width,signed),canon(y,width,signed))
      good=exp==got
      w.writerow([op,width,int(signed),f'{x&MASK:016x}',f'{y&MASK:016x}',f'{exp[0]:016x}',exp[1],f'{got[0]:016x}',got[1],int(good)])
      checks+=1
      if not good and len(fails)<20:fails.append((op,width,signed,x,y,exp,got))
 Path(a.log).write_text('\n'.join([f'seed={a.seed}',f'variants={variants}',f'cases={checks}',f'failures={len(fails)}',f'elapsed_seconds={time.monotonic()-start:.3f}']+['FAIL '+repr(t) for t in fails])+'\n')
 Path(a.log).with_name('unary_compare_opcode_manifest.csv').write_text('op,width,signed,size,sha256\n'+'\n'.join(','.join(map(str,s)) for s in size)+'\n')
 print(Path(a.log).read_text())
 if fails:raise SystemExit(1)
if __name__=='__main__':main()
