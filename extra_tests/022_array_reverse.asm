.data
    v: .long 10, 20, 30, 40, 50, 60, 70, 80, 90
.text
.globl main
main:
    xorl %esi, %esi
    movl $8, %edi
rev_loop:
    cmpl %edi, %esi
    jge rev_done
    movl v(,%esi,4), %eax
    movl v(,%edi,4), %edx
    movl %edx, v(,%esi,4)
    movl %eax, v(,%edi,4)
    incl %esi
    decl %edi
    jmp rev_loop
rev_done:
    xorl %eax, %eax
    ret
