.rodata
    jtab: .long case0, case1, case2, case3
.text
.globl dispatch
dispatch:
    movl 4(%esp), %eax
    cmpl $3, %eax
    ja case_def
    jmp *jtab(,%eax,4)
case0:
    movl $100, %eax
    ret
case1:
    movl $200, %eax
    ret
case2:
    movl $300, %eax
    ret
case3:
    movl $400, %eax
    ret
case_def:
    movl $-1, %eax
    ret
