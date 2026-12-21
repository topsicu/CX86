.rodata
    txt: .asciz "benchmark_corpus"
.text
.globl main
main:
    movl $0x811C9DC5, %eax
    movl $txt, %esi
fnv_loop:
    movzbl (%esi), %ecx
    testl %ecx, %ecx
    jz fnv_done
    xorl %ecx, %eax
    imull $16777619, %eax, %eax
    incl %esi
    jmp fnv_loop
fnv_done:
    ret
