.data
    seq: .long 1, 6, 9, 23, 33, 26
    mult: .long 17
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
