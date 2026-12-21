.text
.globl bitrev32
bitrev32:
    pushl %ebp
    movl %esp, %ebp
    movl 8(%ebp), %eax
    xorl %edx, %edx
    movl $32, %ecx
br_loop:
    shrl $1, %eax
    rcll $1, %edx
    decl %ecx
    jnz br_loop
    movl %edx, %eax
    popl %ebp
    ret
