.rodata
    banner: .ascii "CX86 OK\n"
.text
.globl _start
_start:
    movl $4, %eax
    movl $1, %ebx
    movl $banner, %ecx
    movl $8, %edx
    int $0x80
    movl $1, %eax
    xorl %ebx, %ebx
    int $0x80
