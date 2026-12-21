.data
    vals: .long -26, 130, -93, -53, -100, 131, 197, 179
.text
clamp_one:
    pushl %ebp
    movl %esp, %ebp
    movl 8(%ebp), %eax
    movl $-18, %edx
    cmpl %edx, %eax
    cmovll %edx, %eax
    movl $79, %edx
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
