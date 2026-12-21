.data
    xs: .float 7.5, 8.0, 7.0, 5.0, 7.5, 3.0
    gain: .float 1.00
    bias: .float 2.5
.text
.globl main
main:
    movss gain, %xmm1
    movss bias, %xmm2
    xorl %ecx, %ecx
sb_loop:
    movss xs(,%ecx,4), %xmm0
    mulss %xmm1, %xmm0
    addss %xmm2, %xmm0
    movss %xmm0, xs(,%ecx,4)
    incl %ecx
    cmpl $6, %ecx
    jl sb_loop
    xorl %eax, %eax
    ret
