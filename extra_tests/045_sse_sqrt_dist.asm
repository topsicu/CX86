.data
    px: .float 3.0
    py: .float 4.0
    dist: .float 0.0
.text
.globl main
main:
    movss px, %xmm0
    mulss %xmm0, %xmm0
    movss py, %xmm1
    mulss %xmm1, %xmm1
    addss %xmm1, %xmm0
    sqrtss %xmm0, %xmm0
    movss %xmm0, dist
    xorl %eax, %eax
    ret
