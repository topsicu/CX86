.data
    sorted: .long 2, 5, 9, 14, 21, 33, 47, 58, 72, 91
    target: .long 47
.text
.globl main
main:
    xorl %esi, %esi
    movl $9, %edi
    movl target, %ebx
bs_loop:
    cmpl %edi, %esi
    jg bs_miss
    movl %esi, %ecx
    addl %edi, %ecx
    shrl $1, %ecx
    movl sorted(,%ecx,4), %eax
    cmpl %ebx, %eax
    je bs_hit
    jl bs_right
    leal -1(%ecx), %edi
    jmp bs_loop
bs_right:
    leal 1(%ecx), %esi
    jmp bs_loop
bs_hit:
    movl %ecx, %eax
    ret
bs_miss:
    movl $-1, %eax
    ret
