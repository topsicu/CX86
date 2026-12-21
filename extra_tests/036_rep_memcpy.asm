.data
    src_buf: .asciz "block transfer test 0123456789"
.bss
    dst_buf: .space 32
.text
.globl main
main:
    cld
    movl $src_buf, %esi
    movl $dst_buf, %edi
    movl $31, %ecx
    rep movsb
    xorl %eax, %eax
    ret
