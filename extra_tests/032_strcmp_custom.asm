.rodata
    s1: .asciz "alpha"
    s2: .asciz "alphe"
.text
.globl main
main:
    movl $s1, %esi
    movl $s2, %edi
sc_loop:
    movzbl (%esi), %eax
    movzbl (%edi), %edx
    cmpl %edx, %eax
    jne sc_diff
    testl %eax, %eax
    jz sc_eq
    incl %esi
    incl %edi
    jmp sc_loop
sc_diff:
    subl %edx, %eax
    ret
sc_eq:
    xorl %eax, %eax
    ret
