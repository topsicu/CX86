.data
    vec: .float 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
    total: .float 0.0
.text
.globl main
main:
    xorps %xmm0, %xmm0
    xorl %ecx, %ecx
vs_loop:
    addss vec(,%ecx,4), %xmm0
    incl %ecx
    cmpl $8, %ecx
    jl vs_loop
    movss %xmm0, total
    xorl %eax, %eax
    ret
