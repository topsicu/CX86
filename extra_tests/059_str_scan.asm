.rodata
    text: .asciz "signal_filter_99_59"
    out: .asciz "len=%d hits=%d\n"
.text
.globl main
main:
    movl $text, %esi
    xorl %ecx, %ecx
    xorl %ebx, %ebx
ss_loop:
    movzbl (%esi,%ecx), %eax
    testl %eax, %eax
    jz ss_end
    cmpl $114, %eax
    jne ss_next
    incl %ebx
ss_next:
    incl %ecx
    jmp ss_loop
ss_end:
    pushl %ebx
    pushl %ecx
    pushl $out
    call printf
    addl $12, %esp
    xorl %eax, %eax
    ret
