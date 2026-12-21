.data
    a: .long 9, 4, 7, 1, 8, 3, 6, 2, 5
    n: .long 9
.text
.globl main
main:
    movl n, %esi
    decl %esi
bs_outer:
    testl %esi, %esi
    jle bs_end
    xorl %ecx, %ecx
bs_inner:
    cmpl %esi, %ecx
    jge bs_next
    movl a(,%ecx,4), %eax
    movl a+4(,%ecx,4), %edx
    cmpl %edx, %eax
    jle bs_noswap
    movl %edx, a(,%ecx,4)
    movl %eax, a+4(,%ecx,4)
bs_noswap:
    incl %ecx
    jmp bs_inner
bs_next:
    decl %esi
    jmp bs_outer
bs_end:
    xorl %eax, %eax
    ret
