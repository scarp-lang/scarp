/* GNU/LLVM x86-64 assembler confirmation of compact and legacy MOV forms. */
.text
.globl scarp_evidence_mov_encodings
.type scarp_evidence_mov_encodings,@function
scarp_evidence_mov_encodings:
    movl $0xff, %r8d
    movq $-1, %r8
    movl $0x7fffffff, %r9d
    movabsq $0x7fffffffffffffff, %r9
    movq $-1, %rdx
    ret
.size scarp_evidence_mov_encodings,.-scarp_evidence_mov_encodings
.section .note.GNU-stack,"",@progbits
