.data
    src: .long 2, 4, 6, 8, 10, 12, 14, 16
.bss
    pref: .space 32
.text
.globl main
main:
    xorl %eax, %eax
    xorl %ecx, %ecx
ps_loop:
    addl src(,%ecx,4), %eax
    movl %eax, pref(,%ecx,4)
    incl %ecx
    cmpl $8, %ecx
    jl ps_loop
    xorl %eax, %eax
    ret
