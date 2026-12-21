.data
    a_lo: .long 0xFFFFFFFF
    a_hi: .long 0x00000001
    b_lo: .long 0x00000005
    b_hi: .long 0x00000002
    res_lo: .long 0
    res_hi: .long 0
.text
.globl main
main:
    movl a_lo, %eax
    addl b_lo, %eax
    movl %eax, res_lo
    movl a_hi, %edx
    adcl b_hi, %edx
    movl %edx, res_hi
    xorl %eax, %eax
    ret
