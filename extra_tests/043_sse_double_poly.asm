.data
    dx: .double 2.5
    dc2: .double 3.0
    dc1: .double -1.5
    dc0: .double 4.25
    dres: .double 0.0
.text
.globl main
main:
    movsd dx, %xmm0
    movsd dc2, %xmm1
    mulsd %xmm0, %xmm1
    addsd dc1, %xmm1
    mulsd %xmm0, %xmm1
    addsd dc0, %xmm1
    movsd %xmm1, dres
    xorl %eax, %eax
    ret
