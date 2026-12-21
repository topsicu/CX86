.rodata
    digits: .asciz "48291"
.text
.globl main
main:
    movl $digits, %esi
    xorl %eax, %eax
at_loop:
    movzbl (%esi), %ecx
    testl %ecx, %ecx
    jz at_done
    subl $48, %ecx
    imull $10, %eax, %eax
    addl %ecx, %eax
    incl %esi
    jmp at_loop
at_done:
    ret
