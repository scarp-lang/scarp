#!/usr/bin/env python3
"""CPU-executed randomized MOV encoding sweep for compiler-owned RDX/R8/R9.

Tests actual x86-64 bytes, their preserved arithmetic flags, length reduction,
and bit-exact values. Independent of a Rust compiler build.
"""
import argparse,csv,hashlib,random,time
from pathlib import Path
from arith_probe import Executable,MASK
from flags_preservation_probe import make_code,FLAGS_MASK

def expected_savings(register,value):
    if value<=0xffffffff:return 5 if register==2 else 4
    if value>=0xffffffff80000000:return 3
    return 0

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=20261224)
    p.add_argument('--random-values-per-register',type=int,default=512)
    p.add_argument('--random-arguments-per-value',type=int,default=16)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--log',type=Path,required=True)
    args=p.parse_args();rng=random.Random(args.seed);start=time.monotonic()
    edges=[0,1,2,127,128,255,0x7ffffffe,0x7fffffff,0x80000000,0xfffffffe,
      0xffffffff,0x100000000,0x100000001,0xffffffff7fffffff,0xffffffff80000000,
      0xffffffff80000001,0xfffffffffffffffe,MASK,0x7fffffffffffffff,0x8000000000000000]
    args.out.parent.mkdir(parents=True,exist_ok=True);args.log.parent.mkdir(parents=True,exist_ok=True)
    total=0;changed=0;variants=0;failures=[];saved=0;manifest=[]
    with args.out.open('w',newline='') as csvfile:
        writer=csv.writer(csvfile)
        writer.writerow(['register','value_hex','a_hex','b_hex','orig_value_hex','new_value_hex',
                         'orig_flags_hex','new_flags_hex','orig_bytes','new_bytes','pass'])
        for register in (2,8,9):
            values=edges+[rng.getrandbits(64) for _ in range(args.random_values_per_register)]
            for value in values:
                baseline=make_code(register,value,False);candidate=make_code(register,value,True)
                expected=expected_savings(register,value)
                assert len(baseline)-len(candidate)==expected,(register,value)
                variants+=1;saved+=expected;changed+=bool(expected)
                manifest.append([register,f'{value:016x}',len(baseline),len(candidate),
                                 hashlib.sha256(baseline).hexdigest(),hashlib.sha256(candidate).hexdigest()])
                old,new=Executable(baseline),Executable(candidate)
                pairs=[(0,0),(0,1),(1,0),(MASK,0),(0,MASK),(1<<63,(1<<63)-1),
                       (MASK,MASK),(1<<63,1<<63)]
                pairs += [(rng.getrandbits(64),rng.getrandbits(64)) for _ in range(args.random_arguments_per_value)]
                for a,b in pairs:
                    before=old.call(a,b);after=new.call(a,b)
                    ok=(before[0]==after[0]==value and (before[1]&FLAGS_MASK)==(after[1]&FLAGS_MASK))
                    total+=1
                    writer.writerow([register,f'{value:016x}',f'{a:016x}',f'{b:016x}',
                        f'{before[0]:016x}',f'{after[0]:016x}',f'{before[1]&FLAGS_MASK:04x}',
                        f'{after[1]&FLAGS_MASK:04x}',len(baseline),len(candidate),int(ok)])
                    if not ok and len(failures)<16:failures.append((register,value,a,b,before,after))
    with args.log.with_name('constant-sweep-opcode-manifest.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['register','value_hex','orig_bytes','new_bytes','original_sha256','candidate_sha256']);w.writerows(manifest)
    info=[f'seed={args.seed}',f'variants={variants}',f'changed_variants={changed}',
          f'total_instruction_bytes_saved_over_individual_variants={saved}',
          f'cases={total}',f'failures={len(failures)}',f'elapsed_seconds={time.monotonic()-start:.3f}',
          'note=Separate randomized MOV specimens; do not interpret saved bytes as a real ELF program reduction']
    args.log.write_text('\n'.join(info+['FAIL '+repr(v) for v in failures])+'\n')
    print('\n'.join(info))
    if failures:raise SystemExit(1)
if __name__=='__main__':main()
