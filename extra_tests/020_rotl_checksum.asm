.data
    buf: .long 3, 14, 15, 92, 65, 35, 89, 79
.text
.globl main
main:
    xorl %eax, %eax
    xorl %ecx, %ecx
rc_loop:
    roll $7, %eax
    xorl buf(,%ecx,4), %eax
    incl %ecx
    cmpl $8, %ecx
    jl rc_loop
    ret
