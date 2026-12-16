#!/usr/bin/env python3
"""Check test sensitivity by injecting intentionally wrong *independent* bytes.

These are not Scarp bugs and are not part of the proposed source patch.
"""
from pathlib import Path
import hashlib,json
from arith_probe import Executable,make_blob,oracle as arithmetic_oracle
from flags_preservation_probe import make_code,FLAGS_MASK
from failure_branch_probe import emit as branch_emit,flags
from bits_probe import emit_bits,oracle as bit_oracle

root=Path(__file__).resolve().parent.parent
out=root/'logs'/'negative-controls.json'
records=[]

def replace_once(original,needle,replacement):
    assert len(needle)==len(replacement)
    assert original.count(needle)==1
    return original.replace(needle,replacement,1)

# 1: corrupt saturation endpoint by one unit, preserving instruction validity.
baseline=make_blob('add','saturate',8,False,True)
corrupt=replace_once(baseline,bytes.fromhex('41 b8 ff 00 00 00'),bytes.fromhex('41 b8 fe 00 00 00'))
expected=arithmetic_oracle(250,100,'add','saturate',8,False)
valid=Executable(baseline).call(250,100)
bad=Executable(corrupt).call(250,100)
assert valid==expected and bad!=expected
records.append({'control':'endpoint-off-by-one','baseline':valid,'expected':expected,'corrupt':bad,'caught':True,'corrupt_sha256':hashlib.sha256(corrupt).hexdigest()})

# 2: use XOR + NOP padding to load 0; value matches MOV but FLAGS differ.
good_code=make_code(8,0,True)
bad_code=replace_once(good_code,bytes.fromhex('41 b8 00 00 00 00'),bytes.fromhex('45 31 c0 90 90 90'))
valid=Executable(good_code).call(1,0)
bad=Executable(bad_code).call(1,0)
assert valid[0]==bad[0]==0 and (valid[1]&FLAGS_MASK)!=(bad[1]&FLAGS_MASK)
records.append({'control':'flag-clobbering-xor','before_value':valid[0],'after_value':bad[0],
                'before_flags':valid[1]&FLAGS_MASK,'after_flags':bad[1]&FLAGS_MASK,
                'caught':True,'corrupt_sha256':hashlib.sha256(bad_code).hexdigest()})

# 3: invert JE to JNE in the branch-to-failure stream.
good=branch_emit('test','equal',2,1)
bad_code=replace_once(good,bytes.fromhex('0f 84'),bytes.fromhex('0f 85'))
valid=Executable(good).call(0,0)
bad=Executable(bad_code).call(0,0)
assert valid==(0,(1<<32)|2) and bad!=valid
records.append({'control':'inverted-error-branch','expected':valid,'corrupt':bad,'caught':True,
                'corrupt_sha256':hashlib.sha256(bad_code).hexdigest()})

# 4: perturb only the -1 sentinel used by the BSR zero-input path.
# The zero result must still be exactly the declared bit width.
clz_good=emit_bits('leading_zeros',32,False,True)
clz_corrupt=replace_once(clz_good,bytes.fromhex('48 c7 c2 ff ff ff ff'),bytes.fromhex('48 c7 c2 fe ff ff ff'))
expected=bit_oracle('leading_zeros',32,False,0,0)
valid=Executable(clz_good).call(0,0)
bad=Executable(clz_corrupt).call(0,0)
assert valid==expected and bad!=expected
records.append({'control':'clz-zero-sentinel-off-by-one','expected':expected,'original':valid,'corrupt':bad,
                'caught':True,'corrupt_sha256':hashlib.sha256(clz_corrupt).hexdigest()})

out.write_text(json.dumps({'negative_controls':records,'count':len(records),
                           'note':'Each deliberate test-only mutation was detected by the oracle. No Scarp source was altered.'},indent=2)+'\n')
print('PASS: 4 deliberately corrupted instruction streams were detected by native execution and independent oracles.')
