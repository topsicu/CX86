.text
.globl isqrt
isqrt:
    pushl %ebp
    movl %esp, %ebp
    movl 8(%ebp), %ebx
    cmpl $1, %ebx
    jbe isqrt_ret
    movl %ebx, %ecx
    shrl $1, %ecx
isqrt_loop:
    movl %ebx, %eax
    xorl %edx, %edx
    divl %ecx
    addl %ecx, %eax
    shrl $1, %eax
    cmpl %ecx, %eax
    jae isqrt_fin
    movl %eax, %ecx
    jmp isqrt_loop
isqrt_fin:
    movl %ecx, %eax
    popl %ebp
    ret
isqrt_ret:
    movl %ebx, %eax
    popl %ebp
    ret
