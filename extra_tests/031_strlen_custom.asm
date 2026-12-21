.rodata
    s: .asciz "compact_x86_assembly"
.text
.globl main
main:
    movl $s, %esi
    xorl %eax, %eax
sl_loop:
    cmpb $0, (%esi,%eax)
    je sl_done
    incl %eax
    jmp sl_loop
sl_done:
    ret
