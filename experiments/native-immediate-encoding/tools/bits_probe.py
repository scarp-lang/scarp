#!/usr/bin/env python3
"""Independent baseline x86-64 bit-intrinsic opcode differential audit (no Rust build)."""
from __future__ import annotations
import argparse,csv,hashlib,platform,random,sys,time
from pathlib import Path
from arith_probe import Code,Executable,canon,MASK

METHODS=('ones','leading_zeros','trailing_zeros','reverse','swap_bytes','rotate_left','rotate_right')

def emit_bits(method,bits,signed,optimized=False):
    c=Code();c.move(0,7);c.move(1,6)
    pad=64-bits
    if method.startswith('rotate_'):
        # Reproduce cmp rcx, imm8 + movabs rdx,status + ja rel32 failure.
        c.push(0x48,0x83,0xf9,bits-1)
        c.imm64(2,3)
        c.push(0x0f,0x87); rel_pos=len(c.code); c.code+=b'\0'*4
        opcode=0xc0 if method=='rotate_left' else 0xc8
        if bits==8: c.push(0xd2,opcode)
        elif bits==16: c.push(0x66,0xd3,opcode)
        elif bits==32: c.push(0xd3,opcode)
        else: c.push(0x48,0xd3,opcode)
        c.normalize(bits,signed)
        c.push(0x31,0xd2,0xc3)  # success: xor edx,edx; ret
        fail_offset=len(c.code)
        c.push(0x31,0xc0,0xc3) # fail: xor eax,eax; ret
        displacement=fail_offset-(rel_pos+4)
        c.code[rel_pos:rel_pos+4]=displacement.to_bytes(4,'little',signed=True)
        return bytes(c.code)
    c.normalize(bits,False)
    if method=='ones':
        c.imm64(2,0x5555555555555555);c.move(1,0)
        c.push(0x48,0xd1,0xe9,0x48,0x21,0xd1,0x48,0x29,0xc8)
        c.imm64(2,0x3333333333333333);c.move(1,0)
        c.push(0x48,0xc1,0xe9,2,0x48,0x21,0xd0,0x48,0x21,0xd1,0x48,0x01,0xc8)
        c.move(1,0)
        c.push(0x48,0xc1,0xe9,4,0x48,0x01,0xc8)
        c.imm64(2,0x0f0f0f0f0f0f0f0f);c.push(0x48,0x21,0xd0)
        c.imm64(2,0x0101010101010101)
        c.push(0x48,0x0f,0xaf,0xc2,0x48,0xc1,0xe8,56)
    elif method=='leading_zeros':
        c.push(0x48,0x0f,0xbd,0xc8)
        c.push(0xb8);c.code+=(bits-1).to_bytes(4,'little')
        c.endpoint_imm(2,MASK,optimized)
        c.push(0x48,0x0f,0x44,0xca,0x48,0x29,0xc8)
    elif method=='trailing_zeros':
        c.push(0x48,0x0f,0xbc,0xc8)
        c.push(0xb8);c.code+=bits.to_bytes(4,'little')
        c.push(0x48,0x0f,0x45,0xc1)
    elif method in ('reverse','swap_bytes'):
        if method=='reverse':
            for shift,mask in [(1,0x5555555555555555),(2,0x3333333333333333),(4,0x0f0f0f0f0f0f0f0f)]:
                c.imm64(2,mask);c.move(1,0)
                c.push(0x48,0x21,0xd0,0x48,0xc1,0xe0,shift,0x48,0xc1,0xe9,shift,0x48,0x21,0xd1,0x48,0x09,0xc8)
        c.push(0x48,0x0f,0xc8)
        if pad: c.push(0x48,0xc1,0xe8,pad)
        c.normalize(bits,signed)
    else: raise AssertionError(method)
    c.push(0x31,0xd2,0xc3)
    return bytes(c.code)

def oracle(method,bits,signed,a,shift):
    mask=(1<<bits)-1
    a=canon(a,bits,signed)&mask
    if method=='ones': return a.bit_count(),0
    if method=='leading_zeros':return bits-a.bit_length(),0
    if method=='trailing_zeros':return (a&-a).bit_length()-1 if a else bits,0
    if method=='reverse':return canon(int(f'{a:0{bits}b}'[::-1],2),bits,signed)&MASK,0
    if method=='swap_bytes':return canon(int.from_bytes(a.to_bytes(bits//8,'little'),'big'),bits,signed)&MASK,0
    if shift<0 or shift>=bits:return 0,3
    if shift==0: ans=a
    elif method=='rotate_left':ans=((a<<shift)|(a>>(bits-shift)))&mask
    else:ans=((a>>shift)|(a<<(bits-shift)))&mask
    return canon(ans,bits,signed)&MASK,0

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--log',required=True);ap.add_argument('--seed',type=int,default=82123);ap.add_argument('--random-per-shape',type=int,default=1000);args=ap.parse_args()
    assert platform.machine()=='x86_64' and platform.system()=='Linux'
    rng=random.Random(args.seed); start=time.monotonic(); tests=0;fails=[];variants=[]
    with open(args.out,'w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','bits','signed','a_raw_hex','count','expected_value_hex','expected_status','observed_value_hex','observed_status','pass'])
        for bits in (8,16,32,64):
            mask=(1<<bits)-1
            edges=[0,1,2,3,7,15,16,127,128,255,256,65535,(1<<(bits-1))-1,1<<(bits-1),mask-1,mask,MASK]
            shifts=[-2,-1,0,1,2,bits//2,bits-2,bits-1,bits,bits+1,63,64,127,128,255]
            for signed in (False,True):
                for method in METHODS:
                    code=emit_bits(method,bits,signed);m=Executable(code)
                    variants.append((method,bits,int(signed),len(code),hashlib.sha256(code).hexdigest()))
                    pairs=[(a,c) for a in edges for c in shifts]
                    pairs += [(rng.getrandbits(64),rng.randrange(-4,260)) for _ in range(args.random_per_shape)]
                    for a,shift in pairs:
                        exp=oracle(method,bits,signed,a,shift)
                        obs=m.call(canon(a,bits,signed),shift&MASK)
                        okay=exp==obs
                        w.writerow([method,bits,int(signed),f'{a&MASK:016x}',shift,f'{exp[0]:016x}',exp[1],f'{obs[0]:016x}',obs[1],int(okay)])
                        tests+=1
                        if not okay and len(fails)<50:fails.append((method,bits,signed,a,shift,exp,obs))
    log='\n'.join([f'seed={args.seed}',f'random_per_shape={args.random_per_shape}',f'variants={len(variants)}',f'cases={tests}',f'failures={len(fails)}',f'elapsed_seconds={time.monotonic()-start:.3f}',f'python={sys.version.split()[0]}']+['FAIL '+repr(x) for x in fails])+'\n'
    Path(args.log).write_text(log)
    Path(args.log).with_name('bit_opcode_manifest.csv').write_text('op,width,signed,byte_length,sha256\n'+'\n'.join(','.join(map(str,x)) for x in variants)+'\n')
    print(log)
    if fails:sys.exit(1)
if __name__=='__main__': main()
