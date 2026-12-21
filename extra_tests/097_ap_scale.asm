.data
    seq: .long 10, 12, 21, 21, 10, 38, 31, 37
    mult: .long 12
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
