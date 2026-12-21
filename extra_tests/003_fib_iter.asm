.data
    n: .long 18
    out_fmt: .asciz "fib=%d\n"
.text
.globl main
main:
    movl n, %ecx
    xorl %eax, %eax
    movl $1, %ebx
fib_step:
    testl %ecx, %ecx
    jz fib_end
    movl %eax, %edx
    addl %ebx, %edx
    movl %ebx, %eax
    movl %edx, %ebx
    decl %ecx
    jnz fib_step
fib_end:
    pushl %eax
    pushl $out_fmt
    call printf
    addl $8, %esp
    xorl %eax, %eax
    ret
