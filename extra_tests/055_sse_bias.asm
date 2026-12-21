.data
    xs: .float 7.5, 2.5, 5.0, 0.5, 6.0, 6.0
    gain: .float 1.25
    bias: .float 2.0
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
