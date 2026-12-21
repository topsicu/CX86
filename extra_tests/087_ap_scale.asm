.data
    seq: .long 1, 5, 14, 8, 27, 36, 17, 49, 35, 52
    mult: .long 15
.text
.globl main
main:
    xorl %eax, %eax
    xorl %ecx, %ecx
    movl mult, %ebx
s_loop:
    movl seq(,%ecx,4), %edx
    imull %ebx, %edx
    addl %edx, %eax
    incl %ecx
    cmpl $6, %ecx
    jl s_loop
    ret
