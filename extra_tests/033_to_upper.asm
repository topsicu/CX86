.data
    buf: .asciz "Hello, World 123!"
.text
.globl main
main:
    movl $buf, %esi
up_loop:
    movzbl (%esi), %eax
    testl %eax, %eax
    jz up_done
    cmpl $97, %eax
    jl up_next
    cmpl $122, %eax
    jg up_next
    subl $32, %eax
    movb %al, (%esi)
up_next:
    incl %esi
    jmp up_loop
up_done:
    xorl %eax, %eax
    ret
