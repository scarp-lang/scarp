#!/usr/bin/env python3
"""Independent CSV audit: recompute each oracle and validate recorded CPU outputs.

This strengthens confidence in the evidence file content and avoids trusting
its `pass` column blindly. It does NOT compile or execute Scarp source.
"""
import csv,hashlib,json,sys,time
from collections import defaultdict
from pathlib import Path
from arith_probe import oracle as arithmetic_oracle
from bits_probe import oracle as bits_oracle
from div_shift_probe import oracle as division_oracle
from failure_branch_probe import flags as arithmetic_flags
from cast_probe import oracle as cast_oracle
from unary_compare_probe import oracle as unary_oracle

MASK=(1<<64)-1

def cmp_flags(a,b):
 a&=MASK;b&=MASK;r=(a-b)&MASK
 return ((int(a<b)<<0) |
         (int((r&255).bit_count()%2==0)<<2) |
         (((a^b^r)>>4&1)<<4) |
         (int(r==0)<<6) |
         (((r>>63)&1)<<7) |
         ((((a^b)&(a^r))>>63&1)<<11))

def x(h):return int(h,16)
def fail(row,message):raise ValueError(f'{message}: {row}')

def inspect(file,row):
 if file=='full-endpoint.csv':
  exp=arithmetic_oracle(x(row['a_hex']),x(row['b_hex']),row['operation'],row['mode'],int(row['bits']),bool(int(row['signed'])))
  for v,s in (('oracle_hex','oracle_flag'),('original_hex','original_flag'),('optimized_hex','optimized_flag')):
   if (x(row[v]),int(row[s]))!=exp:fail(row, f'{v}/{s} != math')
 elif file=='full-leading-zeros.csv':
  exp=bits_oracle('leading_zeros',int(row['bits']),bool(int(row['signed'])),x(row['value_raw']),0)[0]
  if not (int(row['expected'])==int(row['original'])==int(row['optimized'])==exp):fail(row,'leading zero sentinel CPU mismatch')
 elif file=='full-bits.csv':
  exp=bits_oracle(row['method'],int(row['bits']),bool(int(row['signed'])),x(row['a_raw_hex']),int(row['count']))
  if (x(row['expected_value_hex']),int(row['expected_status']))!=exp:fail(row,'bits expected oracle')
  if (x(row['observed_value_hex']),int(row['observed_status']))!=exp:fail(row,'bits native result')
 elif file=='full-div-shift.csv':
  exp=division_oracle(row['op'],int(row['bits']),bool(int(row['signed'])),x(row['left_hex']),x(row['right_hex']))
  if (x(row['expected_hex']),int(row['expected_status']))!=exp:fail(row,'divshift expected oracle')
  if (x(row['observed_hex']),int(row['observed_status']))!=exp:fail(row,'divshift observed result')
 elif file=='full-cast.csv':
  exp=cast_oracle(x(row['raw_hex']),int(row['from_bits']),bool(int(row['from_signed'])),int(row['to_bits']),bool(int(row['to_signed'])))
  if (x(row['expected_hex']),int(row['expected_status']))!=exp:fail(row,'cast expected oracle')
  if (x(row['observed_hex']),int(row['observed_status']))!=exp:fail(row,'cast observed result')
 elif file=='full-unary-compare.csv':
  exp=unary_oracle(row['op'],int(row['width']),bool(int(row['signed'])),x(row['a_hex']),x(row['b_hex']))
  if (x(row['expected_hex']),int(row['expected_status']))!=exp:fail(row,'unary expected oracle')
  if (x(row['observed_hex']),int(row['observed_status']))!=exp:fail(row,'unary observed result')
 elif file=='full-failure-branches.csv':
  cond,r=arithmetic_flags(row['operation'],x(row['a']),x(row['b']))
  active=cond[row['condition']]
  packed=(int(row['span_id'])<<32)|int(row['status']) if active else 0
  exp=(0 if active else r,packed)
  if (x(row['want_value']),x(row['want_packed']))!=exp:fail(row,'branch expected status')
  if (x(row['seen_value']),x(row['seen_packed']))!=exp:fail(row,'branch native result')
 elif file=='full-flags.csv':
  expected=x(row['endpoint']); flags=cmp_flags(x(row['a']),x(row['b']))
  if x(row['before_value'])!=expected or x(row['after_value'])!=expected:fail(row,'endpoint materialization')
  if x(row['before_flags'])!=flags or x(row['after_flags'])!=flags:fail(row,'cmp flags oracle')
 elif file=='full-constant-sweep.csv':
  val=x(row['value_hex']);reg=int(row['register']);flags=cmp_flags(x(row['a_hex']),x(row['b_hex']))
  if reg not in (2,8,9):fail(row,'non-ABI scratch reg')
  if x(row['orig_value_hex'])!=val or x(row['new_value_hex'])!=val:fail(row,'MOV value not exact')
  if x(row['orig_flags_hex'])!=flags or x(row['new_flags_hex'])!=flags:fail(row,'MOV clobbered CMP flags')
  saving=(5 if reg==2 else 4) if val<=0xffffffff else (3 if val>=0xffffffff80000000 else 0)
  if int(row['orig_bytes'])-int(row['new_bytes'])!=saving:fail(row,'unexpected MOV instruction length')
 else:fail(row,'unknown dataset')
 if row['pass']!='1':fail(row,'stored failure flag')

def main():
 root=Path(__file__).resolve().parent.parent;results={};begin=time.monotonic()
 for f in sorted((root/'vectors').glob('full-*.csv')):
  tally=defaultdict(int);cnt=0
  with f.open(newline='') as input:
   for row in csv.DictReader(input):
    inspect(f.name,row);cnt+=1
    if 'expected_status' in row: tally[f'status_{row["expected_status"]}']+=1
    elif 'oracle_flag' in row:tally[f'overflow_{row["oracle_flag"]}']+=1
    elif 'want_packed' in row:tally[f'branch_{int(x(row["want_packed"])!=0)}']+=1
  results[f.name]={'audited_rows':cnt,'outcomes':dict(tally),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
 out=root/'logs'/'independent-vector-audit.json'
 out.write_text(json.dumps({'total_audited':sum(v['audited_rows'] for v in results.values()),'files':results,'elapsed_seconds':round(time.monotonic()-begin,3)},indent=2,sort_keys=True)+'\n')
 print(f"PASS independent recorded-data oracle audit of {sum(v['audited_rows'] for v in results.values())} native-result rows in {len(results)} files.")
if __name__=='__main__':main()
