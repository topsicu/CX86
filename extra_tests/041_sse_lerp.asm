.data
    fa: .float 1.5
    fb: .float 7.5
    ft: .float 0.25
    fout: .float 0.0
.text
.globl main
main:
    movss fb, %xmm0
    subss fa, %xmm0
    mulss ft, %xmm0
    addss fa, %xmm0
    movss %xmm0, fout
    xorl %eax, %eax
    ret
