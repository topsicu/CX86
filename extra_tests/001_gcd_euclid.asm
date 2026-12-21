.data
    a: .long 252
    b: .long 105
    fmt: .asciz "gcd=%d\n"
.text
.globl main
main:
    movl a, %eax
    movl b, %ebx
loop_gcd:
    testl %ebx, %ebx
    jz done_gcd
    cltd
    idivl %ebx
    movl %ebx, %eax
    movl %edx, %ebx
    jmp loop_gcd
done_gcd:
    pushl %eax
    pushl $fmt
    call printf
    addl $8, %esp
    xorl %eax, %eax
    ret
