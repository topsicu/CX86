"""Exact IA-32 Machine Code Byte-Oracle Unit Tests (Intel SDM & GNU `as --32` Reference Vectors)."""

from __future__ import annotations
import struct
import unittest

from asmcodec.elf32 import EI_MAG, EM_386, ET_REL, build_elf32_relocatable
from asmcodec.x86_encoder import assemble_att_to_x86


def _asm_bytes(code_lines: str) -> bytes:
    enc = assemble_att_to_x86(".text\n" + code_lines + "\n")
    return bytes(enc.sections[".text"].data)


class TestX86StandardISA(unittest.TestCase):
    """Verify exact byte-level IA-32 encodings against Intel SDM / GNU `as --32` ground truth."""

    def test_alu_and_immediate_optimizations(self) -> None:
        # Short 8-bit accumulator vs r8
        self.assertEqual(_asm_bytes("addb $1, %al"), bytes.fromhex("04 01"))
        self.assertEqual(_asm_bytes("addb $48, %dl"), bytes.fromhex("80 c2 30"))
        self.assertEqual(_asm_bytes("cmpb $32, %cl"), bytes.fromhex("80 f9 20"))

        # Sign-extended imm8 (0x83) preferred over 5-byte %eax form when imm fits in [-128, 127]
        self.assertEqual(_asm_bytes("addl $8, %eax"), bytes.fromhex("83 c0 08"))
        self.assertEqual(_asm_bytes("subl $28, %esp"), bytes.fromhex("83 ec 1c"))
        self.assertEqual(_asm_bytes("cmpl $-1, %eax"), bytes.fromhex("83 f8 ff"))

        # 5-byte %eax accumulator short form when imm does not fit in s8
        self.assertEqual(_asm_bytes("addl $256, %eax"), bytes.fromhex("05 00 01 00 00"))
        self.assertEqual(_asm_bytes("andl $0xffff0000, %ecx"), bytes.fromhex("81 e1 00 00 ff ff"))

        # Register-register direction (GAS AT&T convention: reg=src, rm=dst -> opcode base+1)
        self.assertEqual(_asm_bytes("xorl %eax, %eax"), bytes.fromhex("31 c0"))
        self.assertEqual(_asm_bytes("subl %ecx, %eax"), bytes.fromhex("29 c8"))
        self.assertEqual(_asm_bytes("cmpl %ecx, %edx"), bytes.fromhex("39 ca"))
        self.assertEqual(_asm_bytes("adcl %edx, %ebx"), bytes.fromhex("11 d3"))

    def test_16bit_operand_size_prefix(self) -> None:
        self.assertEqual(_asm_bytes("movw $0x1234, %ax"), bytes.fromhex("66 b8 34 12"))
        self.assertEqual(_asm_bytes("addw %bx, %cx"), bytes.fromhex("66 01 d9"))
        self.assertEqual(_asm_bytes("incw %dx"), bytes.fromhex("66 42"))
        self.assertEqual(_asm_bytes("pushw %si"), bytes.fromhex("66 56"))
        self.assertEqual(_asm_bytes("cbtw"), bytes.fromhex("66 98"))
        self.assertEqual(_asm_bytes("cwtd"), bytes.fromhex("66 99"))

    def test_modrm_and_sib_corner_cases(self) -> None:
        # (%esp) requires SIB 0x24; (%ebp) requires mod=01 disp8=0x00
        self.assertEqual(_asm_bytes("movl (%esp), %eax"), bytes.fromhex("8b 04 24"))
        self.assertEqual(_asm_bytes("movl (%ebp), %eax"), bytes.fromhex("8b 45 00"))
        self.assertEqual(_asm_bytes("movl -4(%ebp), %eax"), bytes.fromhex("8b 45 fc"))
        self.assertEqual(_asm_bytes("movl 256(%ebp), %eax"), bytes.fromhex("8b 85 00 01 00 00"))
        # Scaled index + base + disp8 / disp32
        self.assertEqual(_asm_bytes("movl -8(%ebx,%eax,4), %ecx"), bytes.fromhex("8b 4c 83 f8"))
        self.assertEqual(_asm_bytes("leal (,%ecx,8), %edx"), bytes.fromhex("8d 14 cd 00 00 00 00"))
        # Segment override %gs:0x14
        self.assertEqual(_asm_bytes("movl %gs:0x14, %eax"), bytes.fromhex("65 a1 14 00 00 00"))
        self.assertEqual(_asm_bytes("movl %fs:4(%ebx), %ecx"), bytes.fromhex("64 8b 4b 04"))

    def test_mul_imul_shifts_and_bitops(self) -> None:
        self.assertEqual(_asm_bytes("mull %ebx"), bytes.fromhex("f7 e3"))
        self.assertEqual(_asm_bytes("idivl %ecx"), bytes.fromhex("f7 f9"))
        self.assertEqual(_asm_bytes("imull %ecx, %ecx"), bytes.fromhex("0f af c9"))
        self.assertEqual(_asm_bytes("imull $10, %esi"), bytes.fromhex("6b f6 0a"))
        self.assertEqual(_asm_bytes("imull $35, %ecx, %edi"), bytes.fromhex("6b f9 23"))
        self.assertEqual(_asm_bytes("imull $1000, %ecx, %edi"), bytes.fromhex("69 f9 e8 03 00 00"))
        self.assertEqual(_asm_bytes("shrl $1, %eax"), bytes.fromhex("d1 e8"))
        self.assertEqual(_asm_bytes("shll %cl, %eax"), bytes.fromhex("d3 e0"))
        self.assertEqual(_asm_bytes("sarl $5, %ebx"), bytes.fromhex("c1 fb 05"))
        self.assertEqual(_asm_bytes("shldl $4, %eax, %edx"), bytes.fromhex("0f a4 c2 04"))
        self.assertEqual(_asm_bytes("shrdl %cl, %eax, %edx"), bytes.fromhex("0f ad c2"))
        self.assertEqual(_asm_bytes("bsrl %eax, %ecx"), bytes.fromhex("0f bd c8"))
        self.assertEqual(_asm_bytes("bsfl %edx, %eax"), bytes.fromhex("0f bc c2"))
        self.assertEqual(_asm_bytes("popcntl %eax, %edx"), bytes.fromhex("f3 0f b8 d0"))
        self.assertEqual(_asm_bytes("bswapl %eax"), bytes.fromhex("0f c8"))
        self.assertEqual(_asm_bytes("btl $7, %ecx"), bytes.fromhex("0f ba e1 07"))
        self.assertEqual(_asm_bytes("cmovnel %ebx, %eax"), bytes.fromhex("0f 45 c3"))

    def test_x87_fpu_and_sse_sse2(self) -> None:
        self.assertEqual(_asm_bytes("flds (%esp)"), bytes.fromhex("d9 04 24"))
        self.assertEqual(_asm_bytes("fstpl 12(%esp)"), bytes.fromhex("dd 5c 24 0c"))
        self.assertEqual(_asm_bytes("fxch %st(1)"), bytes.fromhex("d9 c9"))
        self.assertEqual(_asm_bytes("fsqrt"), bytes.fromhex("d9 fa"))
        self.assertEqual(_asm_bytes("fnstsw %ax"), bytes.fromhex("df e0"))

        self.assertEqual(_asm_bytes("xorps %xmm0, %xmm0"), bytes.fromhex("0f 57 c0"))
        self.assertEqual(_asm_bytes("xorpd %xmm0, %xmm0"), bytes.fromhex("66 0f 57 c0"))
        self.assertEqual(_asm_bytes("movss (%edi), %xmm0"), bytes.fromhex("f3 0f 10 07"))
        self.assertEqual(_asm_bytes("movss %xmm0, (%esp)"), bytes.fromhex("f3 0f 11 04 24"))
        self.assertEqual(_asm_bytes("movsd -16(%ebp), %xmm1"), bytes.fromhex("f2 0f 10 4d f0"))
        self.assertEqual(_asm_bytes("movsd %xmm0, 4(%esp)"), bytes.fromhex("f2 0f 11 44 24 04"))
        self.assertEqual(_asm_bytes("cvtss2sd %xmm0, %xmm1"), bytes.fromhex("f3 0f 5a c8"))
        self.assertEqual(_asm_bytes("cvtsd2ss -16(%ebp), %xmm0"), bytes.fromhex("f2 0f 5a 45 f0"))
        self.assertEqual(_asm_bytes("cvtsi2ss %esi, %xmm0"), bytes.fromhex("f3 0f 2a c6"))
        self.assertEqual(_asm_bytes("cvttss2si 12(%ebp), %esi"), bytes.fromhex("f3 0f 2c 75 0c"))
        self.assertEqual(_asm_bytes("ucomiss %xmm1, %xmm0"), bytes.fromhex("0f 2e c1"))
        self.assertEqual(_asm_bytes("ucomisd %xmm4, %xmm0"), bytes.fromhex("66 0f 2e c4"))
        self.assertEqual(_asm_bytes("movd %xmm0, %eax"), bytes.fromhex("66 0f 7e c0"))
        # Disambiguate zero-operand `movsd` (string op 0xA5) vs 2-operand SSE2 `movsd`!
        self.assertEqual(_asm_bytes("rep movsd"), bytes.fromhex("f3 a5"))
        self.assertEqual(_asm_bytes("repe scasl"), bytes.fromhex("f3 af"))

    def test_branch_relaxation_short_vs_near(self) -> None:
        # Short jump fits in rel8 (2 bytes: EB 01)
        short_b = _asm_bytes("jmp target\nnop\ntarget:\nret")
        self.assertEqual(short_b, bytes.fromhex("eb 01 90 c3"))

        # Near jump across 200 NOPs widens automatically to 5-byte E9 rel32 (and Jcc to 6-byte 0F 84 rel32)
        nops = "\n".join(["nop"] * 200)
        long_b = _asm_bytes(f"je far_lbl\n{nops}\nfar_lbl:\nret")
        self.assertEqual(long_b[:2], bytes.fromhex("0f 84"))
        rel32 = struct.unpack("<i", long_b[2:6])[0]
        self.assertEqual(rel32, 200)
        self.assertEqual(len(long_b), 6 + 200 + 1)

    def test_elf32_relocatable_header_validity(self) -> None:
        src = """
        .section .rodata
        fmt: .asciz "%d\\n"
        .text
        .globl main
        main:
            pushl $42
            pushl $fmt
            call printf
            addl $8, %esp
            xorl %eax, %eax
            ret
        """
        enc = assemble_att_to_x86(src)
        elf = build_elf32_relocatable(enc)
        self.assertEqual(elf[:4], EI_MAG)
        e_type, e_machine = struct.unpack("<HH", elf[16:20])
        self.assertEqual(e_type, ET_REL)
        self.assertEqual(e_machine, EM_386)
        self.assertGreater(len(elf), 200)


if __name__ == "__main__":
    unittest.main()
