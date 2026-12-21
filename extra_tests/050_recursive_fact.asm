.text
.globl fact_rec
fact_rec:
    pushl %ebp
    movl %esp, %ebp
    movl 8(%ebp), %eax
    cmpl $1, %eax
    jle fr_base
    pushl %eax
    decl %eax
    pushl %eax
    call fact_rec
    addl $4, %esp
    popl %edx
    imull %edx, %eax
    popl %ebp
    ret
fr_base:
    movl $1, %eax
    popl %ebp
    ret
