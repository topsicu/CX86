.data
    vals: .long 191, 50, 188, 37, 184, -33, -49, 35
.text
clamp_one:
    pushl %ebp
    movl %esp, %ebp
    movl 8(%ebp), %eax
    movl $-17, %edx
    cmpl %edx, %eax
    cmovll %edx, %eax
    movl $67, %edx
    cmpl %edx, %eax
    cmovgl %edx, %eax
    popl %ebp
    ret
.globl main
main:
    pushl %ebx
    xorl %ebx, %ebx
    xorl %esi, %esi
m_loop:
    pushl vals(,%esi,4)
    call clamp_one
    addl $4, %esp
    addl %eax, %ebx
    incl %esi
    cmpl $8, %esi
    jl m_loop
    movl %ebx, %eax
    popl %ebx
    ret
