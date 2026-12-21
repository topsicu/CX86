.data
    arr: .long 15, 3, 9, 1, 12, 7, 4
.text
.globl main
main:
    movl $1, %esi
is_outer:
    cmpl $7, %esi
    jge is_done
    movl arr(,%esi,4), %eax
    leal -1(%esi), %edi
is_inner:
    testl %edi, %edi
    js is_place
    movl arr(,%edi,4), %edx
    cmpl %eax, %edx
    jle is_place
    movl %edx, arr+4(,%edi,4)
    decl %edi
    jmp is_inner
is_place:
    movl %eax, arr+4(,%edi,4)
    incl %esi
    jmp is_outer
is_done:
    xorl %eax, %eax
    ret
