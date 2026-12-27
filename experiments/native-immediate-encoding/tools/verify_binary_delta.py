#!/usr/bin/env python3
"""Prove structural identity of the independently modeled before/after blobs.

Every byte outside the intended literal load must remain unchanged. This is
only for inspected x86 opcode models, never a substitute for real Scarp objects.
"""
import json
from pathlib import Path
from arith_probe import Code,make_blob,MASK
from bits_probe import emit_bits

counts={'saturation_specimens':0,'saturation_changed':0,'saturation_bytes_saved':0,
        'unchanged_arithmetic_controls':0,'leading_zero_specimens':0,'leading_zero_changed':0,
        'leading_zero_bytes_saved':0}

def encoding(register,value,optimized):
    c=Code();c.endpoint_imm(register,value,optimized)
    return bytes(c.code)

def exactly_one_replacement(before,after,old,new):
    if old==new:
        assert before==after
    else:
        assert before.count(old)==1,(old.hex(),before.hex())
        assert after==before.replace(old,new,1),('Unexpected opcode modification',before.hex(),after.hex())

for bits in (8,16,32,64):
    for signed in (False,True):
        for op in ('add','subtract','multiply'):
            for mode in ('wrap','overflow','saturate'):
                before=make_blob(op,mode,bits,signed,False)
                after=make_blob(op,mode,bits,signed,True)
                if mode!='saturate':
                    assert before==after
                    counts['unchanged_arithmetic_controls']+=1
                    continue
                counts['saturation_specimens']+=1
                if signed:reg=9;value=(1<<(bits-1))-1
                else:reg=8;value=0 if op=='subtract' else (1<<bits)-1
                old,new=encoding(reg,value,False),encoding(reg,value,True)
                exactly_one_replacement(before,after,old,new)
                counts['saturation_changed']+=int(len(after)<len(before))
                counts['saturation_bytes_saved']+=len(before)-len(after)

for bits in (8,16,32,64):
    for signed in (False,True):
        before=emit_bits('leading_zeros',bits,signed,False)
        after=emit_bits('leading_zeros',bits,signed,True)
        old,new=encoding(2,MASK,False),encoding(2,MASK,True)
        exactly_one_replacement(before,after,old,new)
        # Confirm the BSR and conditional selector remain in the old and new stream.
        assert before.count(bytes.fromhex('48 0f bd c8'))==after.count(bytes.fromhex('48 0f bd c8'))==1
        assert before.count(bytes.fromhex('48 0f 44 ca'))==after.count(bytes.fromhex('48 0f 44 ca'))==1
        counts['leading_zero_specimens']+=1
        counts['leading_zero_changed']+=int(len(after)<len(before))
        counts['leading_zero_bytes_saved']+=len(before)-len(after)

assert (counts['saturation_changed'],counts['saturation_bytes_saved'])==(21,82)
assert (counts['leading_zero_changed'],counts['leading_zero_bytes_saved'])==(8,24)
assert counts['unchanged_arithmetic_controls']==48
path=Path(__file__).resolve().parent.parent/'logs'/'binary-delta-audit.json'
path.write_text(json.dumps({'result':'PASS','counts':counts,
    'scope':'Independent opcode sequences, NOT actual Rust-generated objects'},indent=2,sort_keys=True)+'\n')
print('PASS exact opcode replacement identity in 72 arithmetic and 8 leading-zero specimens')
