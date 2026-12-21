.data
    u: .long 1, 3, -5, 7, 9, 2
    w: .long 4, -2, -1, 6, 3, 8
.text
.globl main
main:
    xorl %eax, %eax
    xorl %ecx, %ecx
dp_loop:
    movl u(,%ecx,4), %edx
    imull w(,%ecx,4), %edx
    addl %edx, %eax
    incl %ecx
    cmpl $6, %ecx
    jl dp_loop
    ret
