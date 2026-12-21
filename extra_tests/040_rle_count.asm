.rodata
    seq: .asciz "aaabbbccccdd"
.text
.globl main
main:
    movl $seq, %esi
    xorl %eax, %eax
    movzbl (%esi), %edx
    testl %edx, %edx
    jz rle_done
    movl $1, %eax
rle_loop:
    incl %esi
    movzbl (%esi), %ecx
    testl %ecx, %ecx
    jz rle_done
    cmpl %edx, %ecx
    je rle_loop
    movl %ecx, %edx
    incl %eax
    jmp rle_loop
rle_done:
    ret
