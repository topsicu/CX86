.data
    vx: .float 12.5
    lo: .float 0.0
    hi: .float 10.0
    vr: .float 0.0
.text
.globl main
main:
    movss vx, %xmm0
    maxss lo, %xmm0
    minss hi, %xmm0
    movss %xmm0, vr
    xorl %eax, %eax
    ret
