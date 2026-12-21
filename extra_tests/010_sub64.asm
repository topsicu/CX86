.data
    x_lo: .long 10
    x_hi: .long 5
    y_lo: .long 25
    y_hi: .long 2
.text
.globl main
main:
    movl x_lo, %eax
    subl y_lo, %eax
    movl x_hi, %edx
    sbbl y_hi, %edx
    ret
