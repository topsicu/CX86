.data
    seq: .long 1, 11, 12, 21, 20, 42, 20, 40, 22, 67
    mult: .long 16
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
