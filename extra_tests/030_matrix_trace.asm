.data
    mat: .long 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
.text
.globl main
main:
    xorl %eax, %eax
    xorl %ecx, %ecx
tr_loop:
    movl %ecx, %edx
    imull $5, %edx, %edx
    addl mat(,%edx,4), %eax
    incl %ecx
    cmpl $4, %ecx
    jl tr_loop
    ret
