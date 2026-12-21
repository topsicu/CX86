.text
.globl popcnt_sw
popcnt_sw:
    pushl %ebp
    movl %esp, %ebp
    movl 8(%ebp), %eax
    xorl %ecx, %ecx
pc_loop:
    testl %eax, %eax
    jz pc_done
    leal -1(%eax), %edx
    andl %edx, %eax
    incl %ecx
    jmp pc_loop
pc_done:
    movl %ecx, %eax
    popl %ebp
    ret
