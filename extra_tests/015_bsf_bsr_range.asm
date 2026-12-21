.text
.globl bit_span
bit_span:
    movl 4(%esp), %eax
    testl %eax, %eax
    jz bs_zero
    bsfl %eax, %ecx
    bsrl %eax, %edx
    subl %ecx, %edx
    leal 1(%edx), %eax
    ret
bs_zero:
    xorl %eax, %eax
    ret
