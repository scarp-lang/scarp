#!/usr/bin/env python3
"""Independent MOV RDX/R8/R9 encoding and EFLAGS-preservation CPU test."""
import argparse,csv,random,hashlib,time
from pathlib import Path
from arith_probe import Code,Executable,MASK

FLAGS_MASK=0x8d5 # OF,SF,ZF,AF,PF,CF; ignore caller-controlled nonarithmetic flags.

def make_code(register,value,optimized):
 c=Code();c.move(0,7);c.move(1,6)
 c.push(0x48,0x39,0xc8) # cmp rax,rcx sets every arithmetic flag
 c.endpoint_imm(register,value,optimized)
 if register==2:
  c.push(0x9c,0x41,0x58) # pushfq / pop r8, leaving sentinel RDX intact
  c.move(0,2)           # return loaded endpoint RDX -> RAX
  c.move(2,8)           # put captured CPU flags into returned RDX
 else:
  c.push(0x9c,0x5a)     # pushfq / pop rdx
  c.move(0,register)   # return loaded endpoint in RAX
 c.push(0xc3)
 return bytes(c.code)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--log',required=True);p.add_argument('--seed',type=int,default=20261218);p.add_argument('--random-per-variant',type=int,default=1000);args=p.parse_args()
 rng=random.Random(args.seed);t0=time.monotonic();ok=0;failed=[];variant=0
 endpoints=(0,1,255,0x7fffffff,0x80000000,0xffffffff,0xffffffffffffffff,0x7fffffffffffffff,0xffffffff80000000)
 with open(args.out,'w',newline='') as f:
  w=csv.writer(f);w.writerow(['reg','endpoint','a','b','before_value','before_flags','after_value','after_flags','pass'])
  for reg in (2,8,9):
   for value in endpoints:
    legacy=Executable(make_code(reg,value,False));opt=Executable(make_code(reg,value,True));variant+=1
    cases=[(0,0),(0,1),(1,0),(1,1),(MASK,0),(MASK,MASK),(1<<63,(1<<63)-1)]
    for _ in range(args.random_per_variant):cases.append((rng.getrandbits(64),rng.getrandbits(64)))
    for a,b in cases:
     before=legacy.call(a,b);after=opt.call(a,b)
     passed=(before[0]==after[0]==value and (before[1]&FLAGS_MASK)==(after[1]&FLAGS_MASK))
     w.writerow([reg,f'{value:016x}',f'{a:016x}',f'{b:016x}',f'{before[0]:016x}',f'{before[1]&FLAGS_MASK:04x}',f'{after[0]:016x}',f'{after[1]&FLAGS_MASK:04x}',int(passed)])
     ok+=1
     if not passed and len(failed)<20:failed.append((reg,value,a,b,before,after))
 Path(args.log).write_text('\n'.join([f'variants={variant}',f'cases={ok}',f'failures={len(failed)}',f'elapsed_seconds={time.monotonic()-t0:.3f}',f'flags_mask={FLAGS_MASK:#x}']+['FAIL '+repr(x) for x in failed])+'\n')
 print(Path(args.log).read_text())
 if failed:raise SystemExit(1)
if __name__=='__main__': main()
