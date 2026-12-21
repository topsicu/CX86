.data
    xval: .float 2.0
    c_a: .float 3.0
    c_b: .float 4.0
    res: .float 0.0
.text
.globl main
main:
    flds xval
    flds xval
    fmulp
    flds c_a
    fmulp
    flds c_b
    faddp
    fstps res
    xorl %eax, %eax
    ret
