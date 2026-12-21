.data
    table: .space 64
.text
.globl main
main:
    xorl %ecx, %ecx
g_loop:
    movl %ecx, %eax
    shrl $1, %eax
    xorl %ecx, %eax
    movl %eax, table(,%ecx,4)
    incl %ecx
    cmpl $16, %ecx
    jl g_loop
    xorl %eax, %eax
    ret
