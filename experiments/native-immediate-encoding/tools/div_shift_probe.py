#!/usr/bin/env python3
"""Independent byte-for-byte instruction-pattern replay of checked div/rem and shifts.

This checks the x86-64 lowering patterns published in src/scalar_ir/elf64.rs,
without claiming to execute the Scarp compiler or test its semantic IR.
"""
import argparse,csv,hashlib,platform,random,time,sys
from pathlib import Path
from arith_probe import Code,Executable,canon,MASK

def jcc(c,condition):
    c.push(0x0f,condition);where=len(c.code);c.code.extend(b'\x00'*4);return where

def patch(c,where,target):
    d=target-(where+4)
    c.code[where:where+4]=d.to_bytes(4,'little',signed=True)

def guarded_binary(operation,bits,signed):
    c=Code();c.move(0,7);c.move(1,6)
    failure=[]
    if operation in ('divide','remainder'):
        if signed:
            c.push(0x48,0x85,0xc9)    # test rcx,rcx
            c.imm64(2,2)
            failure.append(jcc(c,0x84)) # je failure
            c.push(0x48,0x83,0xf9,0xff) # cmp rcx,-1
            ordinary=jcc(c,0x85)
            minimum=(-(1<<(bits-1)))&MASK
            c.imm64(2,minimum)
            c.push(0x48,0x39,0xd0) # cmp rax,rdx
            c.imm64(2,1)
            failure.append(jcc(c,0x84))
            patch(c,ordinary,len(c.code))
            c.push(0x48,0x99,0x48,0xf7,0xf9) # cqo; idiv rcx
        else:
            c.push(0x48,0x85,0xc9)
            c.imm64(2,2)
            failure.append(jcc(c,0x84))
            c.push(0x31,0xd2,0x48,0xf7,0xf1) # xor edx,edx; div rcx
        if operation=='remainder':c.move(0,2)
    else:
        c.push(0x48,0x83,0xf9,bits-1) # cmp rcx, width-1
        c.imm64(2,3)
        failure.append(jcc(c,0x87)) # ja failure, also negative counts
        if operation=='unsigned_right': c.normalize(bits,False)
        op_byte={'shift_left':0xe0,'shift_right':0xf8 if signed else 0xe8,'unsigned_right':0xe8}[operation]
        c.push(0x48,0xd3,op_byte)
        c.normalize(bits,signed)
    c.push(0x31,0xd2,0xc3)  # success: xor edx,edx; ret
    target=len(c.code);c.push(0x31,0xc0,0xc3) # failure: zero RAX; ret
    for f in failure:patch(c,f,target)
    return bytes(c.code)

def trunc_div(a,b):
    q=abs(a)//abs(b)
    return -q if (a<0)!=(b<0) else q

def oracle(op,bits,signed,a,b):
    a=canon(a,bits,signed);b=canon(b,bits,signed)
    if op in ('divide','remainder'):
        if b==0:return 0,2
        if signed and a==-(1<<(bits-1)) and b==-1:return 0,1
        if signed:
            q=trunc_div(a,b);v=q if op=='divide' else a-q*b
        else:v=a//b if op=='divide' else a%b
        return canon(v,bits,signed)&MASK,0
    if b<0 or b>=bits:return 0,3
    m=(1<<bits)-1
    if op=='shift_left':v=(a<<b)&m
    elif op=='unsigned_right':v=(a&m)>>b
    elif signed:v=a>>b
    else:v=a>>b
    return canon(v,bits,signed)&MASK,0

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--log',required=True);p.add_argument('--random-per-shape',type=int,default=1000);p.add_argument('--seed',type=int,default=20261215);a=p.parse_args()
    assert platform.system()=='Linux' and platform.machine()=='x86_64'
    rng=random.Random(a.seed);t0=time.monotonic();shapes=0;count=0;fails=[];manifest=[]
    with open(a.out,'w',newline='') as fd:
        w=csv.writer(fd);w.writerow(['op','bits','signed','left_hex','right_hex','expected_hex','expected_status','observed_hex','observed_status','pass'])
        for bits in (8,16,32,64):
            m=(1<<bits)-1
            edges=[0,1,2,3,7,15,16,31,32,63,64,127,128,255,256,32767,32768,65535,(1<<(bits-1))-1,1<<(bits-1),m-1,m,MASK]
            for signed in (False,True):
                for op in ('divide','remainder','shift_left','shift_right','unsigned_right'):
                    blob=guarded_binary(op,bits,signed);machine=Executable(blob)
                    shapes+=1;manifest.append((op,bits,int(signed),len(blob),hashlib.sha256(blob).hexdigest()))
                    cases=[(x,y) for x in edges for y in edges]
                    for _ in range(a.random_per_shape):
                        kind=rng.randrange(7)
                        if kind<3:x=rng.choice(edges);y=rng.choice(edges)
                        elif kind==3:x=rng.getrandbits(bits);y=rng.choice(edges)
                        elif kind==4:x=rng.choice(edges);y=rng.getrandbits(bits)
                        elif kind==5:x=rng.getrandbits(bits);y=rng.getrandbits(bits)
                        else:x=rng.getrandbits(bits);y=rng.randrange(-4,260)
                        cases.append((x,y))
                    for x,y in cases:
                        l,r=canon(x,bits,signed),canon(y,bits,signed)
                        expect=oracle(op,bits,signed,x,y)
                        observed=machine.call(l,r)
                        ok=(expect==observed)
                        w.writerow([op,bits,int(signed),f'{x&MASK:016x}',f'{y&MASK:016x}',f'{expect[0]:016x}',expect[1],f'{observed[0]:016x}',observed[1],int(ok)])
                        if not ok and len(fails)<40:fails.append((op,bits,signed,x,y,expect,observed))
                        count+=1
    Path(a.log).write_text('\n'.join([f'seed={a.seed}',f'variants={shapes}',f'cases={count}',f'failures={len(fails)}',f'elapsed_seconds={time.monotonic()-t0:.3f}']+['FAIL '+repr(x) for x in fails])+'\n')
    Path(a.log).with_name('division_shift_opcode_manifest.csv').write_text('op,bits,signed,size,sha256\n'+'\n'.join(','.join(map(str,t)) for t in manifest)+'\n')
    print(Path(a.log).read_text())
    if fails:sys.exit(1)
if __name__=='__main__':main()
