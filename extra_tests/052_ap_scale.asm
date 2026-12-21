.data
    seq: .long 7, 16, 20, 17, 25, 12, 17, 22, 64, 33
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
