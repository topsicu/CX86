.data
    nums: .long -2, 1, -3, 4, -1, 2, 1, -5, 4
.text
.globl main
main:
    movl nums, %eax
    movl %eax, %ebx
    movl $1, %ecx
kd_loop:
    movl nums(,%ecx,4), %edx
    addl %edx, %ebx
    cmpl %edx, %ebx
    cmovll %edx, %ebx
    cmpl %eax, %ebx
    cmovgl %ebx, %eax
    incl %ecx
    cmpl $9, %ecx
    jl kd_loop
    ret
