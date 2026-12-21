.bss
    arena: .space 128
.text
.globl main
main:
    cld
    movl $arena, %edi
    movl $0xA5A5A5A5, %eax
    movl $32, %ecx
    rep stosl
    xorl %eax, %eax
    ret
