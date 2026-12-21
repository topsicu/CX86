.rodata
    phrase: .asciz "assembly language compression"
.text
.globl main
main:
    movl $phrase, %esi
    xorl %eax, %eax
cv_loop:
    movzbl (%esi), %ecx
    testl %ecx, %ecx
    jz cv_done
    cmpl $97, %ecx
    je cv_hit
    cmpl $101, %ecx
    je cv_hit
    cmpl $105, %ecx
    je cv_hit
    cmpl $111, %ecx
    je cv_hit
    cmpl $117, %ecx
    jne cv_next
cv_hit:
    incl %eax
cv_next:
    incl %esi
    jmp cv_loop
cv_done:
    ret
