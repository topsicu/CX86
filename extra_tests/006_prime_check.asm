.text
.globl is_prime
is_prime:
    pushl %ebp
    movl %esp, %ebp
    movl 8(%ebp), %ebx
    cmpl $2, %ebx
    jl not_p
    je yes_p
    testl $1, %ebx
    jz not_p
    movl $3, %ecx
p_loop:
    movl %ecx, %eax
    imull %ecx, %eax
    cmpl %ebx, %eax
    jg yes_p
    movl %ebx, %eax
    xorl %edx, %edx
    divl %ecx
    testl %edx, %edx
    jz not_p
    addl $2, %ecx
    jmp p_loop
yes_p:
    movl $1, %eax
    popl %ebp
    ret
not_p:
    xorl %eax, %eax
    popl %ebp
    ret
