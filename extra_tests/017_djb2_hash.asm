.rodata
    key: .asciz "hello_cx86_world"
.text
.globl main
main:
    movl $5381, %eax
    movl $key, %esi
h_loop:
    movzbl (%esi), %ecx
    testl %ecx, %ecx
    jz h_done
    movl %eax, %edx
    shll $5, %edx
    addl %edx, %eax
    addl %ecx, %eax
    incl %esi
    jmp h_loop
h_done:
    ret
