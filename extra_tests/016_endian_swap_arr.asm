.data
    words: .long 0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00
.text
.globl main
main:
    xorl %ecx, %ecx
es_loop:
    movl words(,%ecx,4), %eax
    bswapl %eax
    movl %eax, words(,%ecx,4)
    incl %ecx
    cmpl $4, %ecx
    jl es_loop
    xorl %eax, %eax
    ret
