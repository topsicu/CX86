.rodata
    data: .byte 1, 2, 1, 3, 2, 1, 4, 2, 3, 1, 0, 4
.bss
    hist: .space 32
.text
.globl main
main:
    xorl %ecx, %ecx
hg_loop:
    movzbl data(%ecx), %eax
    incl hist(,%eax,4)
    incl %ecx
    cmpl $12, %ecx
    jl hg_loop
    xorl %eax, %eax
    ret
