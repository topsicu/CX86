.data
    hdr: .word 0x4500, 0x003c, 0x1c46, 0x4000, 0x4006, 0xac10, 0x0a63, 0xac10
.text
.globl main
main:
    xorl %eax, %eax
    xorl %ecx, %ecx
w16_loop:
    movzwl hdr(,%ecx,2), %edx
    addl %edx, %eax
    incl %ecx
    cmpl $8, %ecx
    jl w16_loop
    movl %eax, %edx
    shrl $16, %edx
    andl $0xFFFF, %eax
    addl %edx, %eax
    notw %ax
    movzwl %ax, %eax
    ret
