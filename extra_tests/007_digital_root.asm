.data
    val: .long 987654
    msg: .asciz "root=%d\n"
.text
.globl main
main:
    movl val, %eax
    movl $10, %ecx
dr_outer:
    cmpl $10, %eax
    jl dr_done
    xorl %ebx, %ebx
dr_inner:
    testl %eax, %eax
    jz dr_next
    xorl %edx, %edx
    divl %ecx
    addl %edx, %ebx
    jmp dr_inner
dr_next:
    movl %ebx, %eax
    jmp dr_outer
dr_done:
    pushl %eax
    pushl $msg
    call printf
    addl $8, %esp
    xorl %eax, %eax
    ret
