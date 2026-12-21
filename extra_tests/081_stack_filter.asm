.rodata
    fmt: .asciz "cnt=%d sum=%d\n"
.data
    arr: .long 40, 1, 26, 25, -24, -37, 65, 25
.text
.globl main
main:
    pushl %ebp
    movl %esp, %ebp
    pushl %ebx
    pushl %esi
    xorl %eax, %eax
    xorl %ebx, %ebx
    xorl %ecx, %ecx
    movl $36, %esi
f_loop:
    movl arr(,%ecx,4), %edx
    cmpl %esi, %edx
    jl f_skip
    addl %edx, %eax
    incl %ebx
f_skip:
    incl %ecx
    cmpl $6, %ecx
    jl f_loop
    pushl %eax
    pushl %ebx
    pushl $fmt
    call printf
    addl $12, %esp
    popl %esi
    popl %ebx
    xorl %eax, %eax
    popl %ebp
    ret
