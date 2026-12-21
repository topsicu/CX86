.data
    arr: .long 42, -7, 19, 103, 0, -55, 88, 12
    n: .long 8
    fmt: .asciz "min=%d max=%d\n"
.text
.globl main
main:
    movl arr, %eax
    movl %eax, %ebx
    movl $1, %ecx
mm_loop:
    cmpl n, %ecx
    jge mm_done
    movl arr(,%ecx,4), %edx
    cmpl %eax, %edx
    cmovll %edx, %eax
    cmpl %ebx, %edx
    cmovgl %edx, %ebx
    incl %ecx
    jmp mm_loop
mm_done:
    pushl %ebx
    pushl %eax
    pushl $fmt
    call printf
    addl $12, %esp
    xorl %eax, %eax
    ret
