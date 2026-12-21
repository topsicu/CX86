.text
.globl collatz
collatz:
    pushl %ebp
    movl %esp, %ebp
    movl 8(%ebp), %eax
    xorl %ecx, %ecx
c_loop:
    cmpl $1, %eax
    jle c_done
    incl %ecx
    testl $1, %eax
    jnz c_odd
    shrl $1, %eax
    jmp c_loop
c_odd:
    leal 1(%eax,%eax,2), %eax
    jmp c_loop
c_done:
    movl %ecx, %eax
    popl %ebp
    ret
