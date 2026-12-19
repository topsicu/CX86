"""Dynamic Generalization Tests on Complex Unseen x86-32 AT&T Assembly Programs.

Tests instructions, directives, addressing modes, sections, comments, numeric labels,
and arbitrary symbols that DO NOT APPEAR anywhere in `assembly_to_machine_code/`.
"""

from __future__ import annotations
import unittest

from asmcodec.cx86_coder import encode_att_to_cx86
from asmcodec.cx86_decoder import decode_cx86_to_att
from asmcodec.x86_encoder import assemble_att_to_x86
from cli import verify_equivalent_x86


class TestDynamicUnseenPrograms(unittest.TestCase):
    def _assert_full_roundtrip(self, source: str) -> bytes:
        orig_x86 = assemble_att_to_x86(source)
        default_blob = b""
        for raw_bits in (False, True):
            blob = encode_att_to_cx86(source, raw_bits=raw_bits)
            if not raw_bits:
                default_blob = blob
            decoded_asm = decode_cx86_to_att(blob)
            recon_x86 = assemble_att_to_x86(decoded_asm)
            ok, msg = verify_equivalent_x86(orig_x86, recon_x86)
            mode = "raw-bits" if raw_bits else "adaptive"
            self.assertTrue(
                ok,
                f"Round-trip mismatch ({mode}): {msg}\nDecoded ASM:\n{decoded_asm}",
            )
        return default_blob

    def test_unseen_16bit_cmov_bitops_and_numeric_labels(self) -> None:
        src = """
        /* Unseen program testing C comments, `;` statement separators,
           numeric local labels 1f/1b, 16-bit ops, CMOVcc, BSWAP, SHLD/SHRD, BT/BTC/BSF */
        .equ MASK_HI, (0xFF00 << 8) | 0x00FF
        .data
        counter16: .short -17, 0x1234, 42
        .text
        .globl custom_bit_kernel
        .weak optional_hook
        custom_bit_kernel:
            pushl %ebp; movl %esp, %ebp
            pushl %ebx
            movl 8(%ebp), %eax      # load input word
            bswapl %eax
            movw counter16, %cx
            addw $5, %cx
            movswl %cx, %edx
            btl $3, %eax
            jc 1f
            btcl $7, %eax
        1:
            bsfl %eax, %ebx
            cmovzl %edx, %ebx
            shldl $4, %ebx, %eax
            shrdl %cl, %edx, %eax
            decl %edx
            jnz 1b
            cmpxchgl %ebx, (%esp)
            xaddl %edx, %eax
            popl %ebx
            leave
            ret
        """
        self._assert_full_roundtrip(src)

    def test_unseen_indirect_jump_table_and_segment_tls(self) -> None:
        src = """
        // Switch-case jump table with pointer relocations in .rodata + %gs:0x14 stack canary
        .section .rodata
        .p2align 2
        jtable:
            .long .Lcase0, .Lcase1, .Lcase2
        msg_err:
            .string "Stack check failed\\t[code=\\x3f]\\n"

        .text
        .globl dispatch_op
        dispatch_op:
            pushl %ebp
            movl %esp, %ebp
            subl $16, %esp
            movl %gs:0x14, %eax
            movl %eax, -4(%ebp)
            xorl %eax, %eax

            movl 8(%ebp), %ecx
            cmpl $2, %ecx
            ja .Ldefault
            jmp *jtable(,%ecx,4)

        .Lcase0:
            movl $100, %eax
            jmp .Ldone
        .Lcase1:
            movl 12(%ebp), %edx
            call *%edx
            jmp .Ldone
        .Lcase2:
            movl 12(%ebp), %edx
            call *4(%edx,%ecx,2)
            jmp .Ldone
        .Ldefault:
            movl $-1, %eax
        .Ldone:
            movl -4(%ebp), %edx
            xorl %gs:0x14, %edx
            je .Lok
            pushl $msg_err
            call my_unseen_panic_handler_xyz
            addl $4, %esp
        .Lok:
            leave
            ret
        """
        self._assert_full_roundtrip(src)

    def test_unseen_custom_sections_fpu_stack_and_sse2_packed(self) -> None:
        src = """
        .section .my_weights, "a"
        .balign 16
        vec_a: .float 1.5, -2.25, 3.1415926, 0.0
        vec_b: .double -0.125, 1e-6
        raw_bytes: .byte 0x10, -5, 'Z', '\\n'

        .section .my_scratch, "aw", @nobits
        scratch_buf: .zero 64

        .text
        .globl simd_fpu_mix
        simd_fpu_mix:
            pushl %ebp
            movl %esp, %ebp
            movups vec_a, %xmm0
            movaps %xmm0, %xmm2
            addps %xmm2, %xmm0
            mulps %xmm0, %xmm2
            movdqu %xmm2, scratch_buf
            pxor %xmm3, %xmm3
            paddd %xmm0, %xmm3

            fld1
            fldl vec_b
            faddp %st, %st(1)
            fsqrt
            fchs
            fstpl scratch_buf+16
            fnstsw %ax

            xorl %eax, %eax
            leave
            ret $4
        """
        self._assert_full_roundtrip(src)

    def test_unseen_dual_relocation_instruction(self) -> None:
        src = """
        .section .rodata
        banner: .asciz "Dynamic!"
        .bss
        global_ptr: .space 4
        .text
        .globl init_ptr
        init_ptr:
            movl $banner, global_ptr
            ret
        """
        orig = assemble_att_to_x86(src)
        # Verify BOTH R_386_32 relocations (one for global_ptr address, one for $banner immediate) are emitted!
        self.assertEqual(len(orig.relocations), 2)
        self._assert_full_roundtrip(src)


    def test_unseen_far_mmx_sse_nan_metadata_and_local_commons(self) -> None:
        src = """
        .section .my_data, "aw", @progbits, 8
        values:
            .float nan, -nan, 1.5
            .double nan, -nan, -0.0
            .byte tail+1
            .word tail+2
            .long tail+3
        .local local_buf
        .comm local_buf, 16, 8
        .text
        .globl unseen_lowlevel
        unseen_lowlevel:
            ljmp $0x12, $0x34
            lcall $0x12, $0x34
            lret
            movq %mm0, %mm1
            pand %mm0, %mm1
            pxor %mm2, %mm3
            paddd %mm0, %mm1
            cmpps $1, %xmm0, %xmm1
            cmppd $2, %xmm2, %xmm3
            cmpss $3, %xmm4, %xmm5
            cmpsd $4, %xmm6, %xmm7
            fstsw %ax
            fstcw (%eax)
            faddp %st(2)
            ret
        tail:
            .byte 0
        """
        orig = assemble_att_to_x86(src)
        self.assertEqual(orig.sections[".my_data"].flags, "aw")
        self.assertEqual(orig.sections[".my_data"].entsize, 8)
        self.assertEqual(orig.sections[".bss"].bss_size, 16)
        self.assertEqual(orig.sections[".bss"].align, 8)
        self.assertEqual(
            [(r.offset, r.symbol, r.rel_type, r.addend) for r in orig.relocations],
            [
                (36, "tail", "R_386_8", 1),
                (37, "tail", "R_386_16", 2),
                (39, "tail", "R_386_32", 3),
            ],
        )
        self._assert_full_roundtrip(src)
