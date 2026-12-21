.rodata
    word: .asciz "racecar"
.text
.globl main
main:
    movl $word, %esi
    movl %esi, %edi
pal_len:
    cmpb $0, (%edi)
    je pal_start
    incl %edi
    jmp pal_len
pal_start:
    decl %edi
pal_cmp:
    cmpl %edi, %esi
    jge pal_yes
    movzbl (%esi), %eax
    movzbl (%edi), %edx
    cmpl %edx, %eax
    jne pal_no
    incl %esi
    decl %edi
    jmp pal_cmp
pal_yes:
    movl $1, %eax
    ret
pal_no:
    xorl %eax, %eax
    ret
