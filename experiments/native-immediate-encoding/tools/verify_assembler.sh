#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build samples logs
expected='41b8ff00000049c7c0ffffffff41b9ffffff7f49b9ffffffffffffff7f48c7c2ffffffffc3'
for cc in gcc clang; do
  "$cc" -c tools/check_mov_encoding.S -o "build/asm-${cc}.o"
  objcopy -O binary -j .text "build/asm-${cc}.o" "samples/asm-${cc}.bin"
  actual=$(od -An -tx1 -v "samples/asm-${cc}.bin" | tr -d ' \n')
  if [[ "$actual" != "$expected" ]]; then echo "FAIL ${cc}: ${actual}" >&2; exit 1; fi
  objdump -d -M intel "build/asm-${cc}.o" > "logs/asm-${cc}.txt"
  echo "PASS ${cc}: assembler .text bytes match all short/long MOV encodings"
done
cmp samples/asm-gcc.bin samples/asm-clang.bin
printf 'PASS both assemblers agree, %s bytes\n' "$(wc -c < samples/asm-gcc.bin)"
