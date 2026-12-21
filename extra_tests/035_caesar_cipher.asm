.data
    msg: .asciz "attackatdawn"
.text
.globl main
main:
    movl $msg, %esi
cc_loop:
    movzbl (%esi), %eax
    testl %eax, %eax
    jz cc_done
    subl $97, %eax
    addl $3, %eax
    cmpl $26, %eax
    jl cc_store
    subl $26, %eax
cc_store:
    addl $97, %eax
    movb %al, (%esi)
    incl %esi
    jmp cc_loop
cc_done:
    xorl %eax, %eax
    ret
