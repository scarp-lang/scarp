#!/usr/bin/env python3
"""Independent x86-64 arithmetic-lowering audit of Scarp's emitter, not a Scarp build.

Emits equivalent baseline instruction sequences, executes them on Linux SysV AMD64,
and compares exact 64-bit bit patterns and overflow flags to a separate Python oracle.
Inputs, seed, and all outcomes are serialized as CSV for reproducibility.
"""
from __future__ import annotations
import argparse, ctypes, csv, hashlib, mmap, os, platform, random, struct, sys, time
from pathlib import Path

MASK=(1<<64)-1
class Result(ctypes.Structure):
    _fields_=[('value',ctypes.c_uint64),('overflow',ctypes.c_uint64)]

class Code:
    def __init__(self): self.code=bytearray()
    def push(self,*b): self.code.extend(b)
    def imm64(self,reg,value): self.push(0x48 | (reg >> 3),0xb8+(reg&7)); self.code.extend(struct.pack('<Q',value&MASK))
    def move(self,dst,src): self.push(0x48 | ((src>>3)<<2) | (dst>>3),0x89,0xc0|((src&7)<<3)|(dst&7))
    def endpoint_imm(self,reg,value,optimized=False):
        # Independent model of candidate flag-preserving compact immediate.
        assert reg in (2,8,9)
        if optimized and value<=0xffffffff:
            if reg>=8:self.push(0x41)
            self.push(0xb8+(reg&7));self.code.extend(struct.pack('<I',value))
        elif optimized and value>=MASK-0x7fffffff:
            self.push(0x48|(reg>>3),0xc7,0xc0+(reg&7))
            self.code.extend(struct.pack('<I',value&0xffffffff))
        else:self.imm64(reg,value)
    def normalize(self,bits,signed):
        shift=64-bits
        if shift: self.push(0x48,0xc1,0xe0,shift); self.push(0x48,0xc1,0xf8 if signed else 0xe8,shift)
    def arithmetic(self,op,mode,bits,signed,optimized=False):
        if mode=='saturate':
            padding=64-bits
            if signed:
                self.move(8,0)
                if op=='multiply': self.push(0x49,0x31,0xc8) # xor r8,rcx
                self.push(0x49,0xc1,0xf8,63) # sar r8,63
                self.endpoint_imm(9,((1<<(bits-1))-1)&MASK,optimized)
                self.push(0x4d,0x31,0xc8) # xor r8,r9
            else:
                endpoint=0 if op=='subtract' else (1<<bits)-1
                self.endpoint_imm(8,endpoint,optimized)
        if op=='add': self.push(0x48,0x01,0xc8)
        elif op=='subtract': self.push(0x48,0x29,0xc8)
        elif not signed and bits==64 and mode!='wrap': self.push(0x48,0xf7,0xe1)
        else: self.push(0x48,0x0f,0xaf,0xc1)
        if mode=='wrap':
            self.normalize(bits,signed)
            # Need canonical overflow return = 0: caller expects nothing in RDX for Wrap.
            self.push(0x31,0xd2)
            return
        if bits==64:
            opcode=0x90 if signed else 0x92 # seto / setb
        else:
            self.move(2,0)
            self.normalize(bits,signed)
            self.push(0x48,0x39,0xd0)  # cmp rax,rdx
            opcode=0x95 # setne
        self.push(0x0f,opcode,0xc2)
        self.push(0x0f,0xb6,0xd2)
        if mode=='saturate': self.push(0x85,0xd2,0x49,0x0f,0x45,0xc0)

def canon(raw,bits,signed):
    v=raw & ((1<<bits)-1)
    return v-(1<<bits) if signed and (v>>(bits-1)) else v

def oracle(a,b,op,mode,bits,signed):
    a,b=canon(a,bits,signed),canon(b,bits,signed)
    exact={'add':lambda:a+b,'subtract':lambda:a-b,'multiply':lambda:a*b}[op]()
    lower= -(1<<(bits-1)) if signed else 0
    upper= (1<<(bits-1))-1 if signed else (1<<bits)-1
    overflow= int(not lower<=exact<=upper)
    if mode=='wrap': value=canon(exact,bits,signed); overflow=0
    elif mode=='overflow': value=canon(exact,bits,signed)
    else: value=max(lower,min(upper,exact))
    return value&MASK,overflow

class Executable:
    def __init__(self,blob):
        self.mm=mmap.mmap(-1,mmap.PAGESIZE,prot=mmap.PROT_READ|mmap.PROT_WRITE)
        self.mm[:len(blob)]=blob
        self.addr=ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        lib=ctypes.CDLL(None)
        protect=lib.mprotect;protect.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int];protect.restype=ctypes.c_int
        if protect(self.addr,mmap.PAGESIZE,mmap.PROT_READ|mmap.PROT_EXEC)!=0: raise OSError('mprotect')
        self.fn=ctypes.CFUNCTYPE(Result,ctypes.c_uint64,ctypes.c_uint64)(self.addr)
    def call(self,a,b):
        r=self.fn(a&MASK,b&MASK)
        return r.value, r.overflow

# After two arguments in RDI / RSI, set RCX and RAX; RDX represents high return eightbyte.
def make_blob(op,mode,bits,signed,optimized=False):
    c=Code()
    c.move(0,7)  # mov rax,rdi
    c.move(1,6)  # mov rcx,rsi
    c.arithmetic(op,mode,bits,signed,optimized)
    c.push(0xc3)
    return bytes(c.code)

def cases_for(rng,bits,signed,count):
    m=(1<<bits)-1
    edges=[0,1,2,3,7,15,127,128,129,255,256,257,32767,32768,65535,
           (1<<(bits-1))-2,(1<<(bits-1))-1,1<<(bits-1),(1<<(bits-1))+1,m-1,m,
           (1<<64)-1,(1<<63), (1<<63)-1,(1<<32)-1,(1<<32)]
    edges=[v&MASK for v in edges]
    for a in edges:
        for b in edges:
            yield a,b
    for _ in range(count):
        # Concentrate on carry, saturation, signed extremes as well as uniform values.
        selector=rng.randrange(6)
        if selector==0: a,b=rng.getrandbits(bits),rng.getrandbits(bits)
        elif selector==1: a,b=rng.choice(edges),rng.choice(edges)
        elif selector==2: a,b=rng.choice(edges),rng.getrandbits(bits)
        elif selector==3: a,b=rng.getrandbits(bits),rng.choice(edges)
        elif selector==4: a=rng.getrandbits(bits);b=(-a)&m
        else: a=rng.getrandbits(bits);b=(a+rng.choice([-2,-1,0,1,2]))&m
        yield a,b

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=20261214);parser.add_argument('--random-per-shape',type=int,default=500);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--log',type=Path,required=True)
    args=parser.parse_args()
    if platform.system()!='Linux' or platform.machine()!='x86_64': raise RuntimeError('Linux x86-64 only')
    args.out.parent.mkdir(parents=True,exist_ok=True);args.log.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic(); rng=random.Random(args.seed); tested=0; shapes=0; errors=[]; size=[]; checksum=hashlib.sha256()
    with args.out.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['op','mode','bits','signed','a_bits','b_bits','oracle_value_hex','oracle_overflow','machine_value_hex','machine_overflow','ok'])
        for bits in (8,16,32,64):
            for signed in (False,True):
                for op in ('add','subtract','multiply'):
                    for mode in ('wrap','overflow','saturate'):
                        blob=make_blob(op,mode,bits,signed)
                        machine=Executable(blob)
                        size.append((op,mode,bits,signed,len(blob),hashlib.sha256(blob).hexdigest()))
                        shapes+=1
                        for a,b in cases_for(rng,bits,signed,args.random_per_shape):
                            exp=oracle(a,b,op,mode,bits,signed)
                            got=machine.call(canon(a,bits,signed),canon(b,bits,signed))
                            ok=exp==got
                            row=[op,mode,bits,int(signed),f'{a:016x}',f'{b:016x}',f'{exp[0]:016x}',exp[1],f'{got[0]:016x}',got[1],int(ok)]
                            w.writerow(row);checksum.update((','.join(map(str,row))+'\n').encode())
                            tested+=1
                            if not ok:
                                errors.append(row)
                                if len(errors)>=25: break
                        if errors: break
                    if errors: break
                if errors:break
            if errors:break
    args.log.write_text('\n'.join([f'seed={args.seed}',f'random_per_shape={args.random_per_shape}',f'shapes={shapes}',f'cases={tested}',f'failed={len(errors)}',f'case_rows_sha256={checksum.hexdigest()}',f'elapsed_seconds={time.monotonic()-start:.3f}',f'platform={platform.platform()}',f'python={sys.version.split()[0]}',f'machine_code_lengths_min={min(x[4] for x in size)}',f'machine_code_lengths_max={max(x[4] for x in size)}']+['FAIL '+repr(x) for x in errors])+'\n')
    for entry in size: print('opcode-variant:',*entry)
    print(args.log.read_text())
    if errors: sys.exit(1)
if __name__=='__main__': main()
