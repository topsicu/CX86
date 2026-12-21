.text
.globl parity32
parity32:
    movl 4(%esp), %eax
    movl %eax, %edx
    shrl $16, %edx
    xorl %edx, %eax
    movl %eax, %edx
    shrl $8, %edx
    xorl %edx, %eax
    movl %eax, %edx
    shrl $4, %edx
    xorl %edx, %eax
    andl $0xF, %eax
    movl $0x6996, %edx
    movl %eax, %ecx
    shrl %cl, %edx
    movl %edx, %eax
    andl $1, %eax
    ret
