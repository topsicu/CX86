.data
    x: .long 42
    y: .long 56
.text
.globl main
main:
    movl x, %eax
    movl y, %ebx
    movl %eax, %esi
    imull %ebx, %esi
lcm_gcd:
    testl %ebx, %ebx
    jz lcm_div
    xorl %edx, %edx
    divl %ebx
    movl %ebx, %eax
    movl %edx, %ebx
    jmp lcm_gcd
lcm_div:
    movl %eax, %ecx
    movl %esi, %eax
    xorl %edx, %edx
    divl %ecx
    ret
