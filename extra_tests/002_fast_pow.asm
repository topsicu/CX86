.text
.globl fast_pow
fast_pow:
    pushl %ebp
    movl %esp, %ebp
    movl 8(%ebp), %ebx
    movl 12(%ebp), %ecx
    movl $1, %eax
pow_loop:
    testl %ecx, %ecx
    jz pow_done
    testl $1, %ecx
    jz pow_even
    imull %ebx, %eax
pow_even:
    imull %ebx, %ebx
    shrl $1, %ecx
    jmp pow_loop
pow_done:
    popl %ebp
    ret
