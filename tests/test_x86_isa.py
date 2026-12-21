"""Exact IA-32 Machine Code Byte-Oracle Unit Tests (Intel SDM & GNU `as --32` Reference Vectors)."""

from __future__ import annotations
import struct
import unittest

from asmcodec.cx86_coder import encode_att_to_cx86
from asmcodec.cx86_decoder import decode_cx86_to_att, decode_cx86_to_x86
from asmcodec.elf32 import EI_MAG, EM_386, ET_REL, build_elf32_relocatable
from asmcodec.x86_encoder import assemble_att_to_x86
from cli import verify_equivalent_x86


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


    def test_retw_imulb_and_width_aware_relocations(self) -> None:
        # Recent GAS ISA forms: `retw`, `imulb`
        self.assertEqual(_asm_bytes("retw"), bytes.fromhex("66 c3"))
        self.assertEqual(_asm_bytes("imulb %bl"), bytes.fromhex("f6 eb"))
        self.assertEqual(_asm_bytes("imulb (%eax)"), bytes.fromhex("f6 28"))

        src = """
        .data
        bar: .long 0
        tab: .byte foo
        tabw: .word foo + 2
        .text
        .globl foo
        .globl ext
        foo:
            retw
            imulb %bl
            movb $foo, %al
            movw $foo, %ax
            pushw $foo
            addb $foo, %al
            testl $foo, bar
            imull $foo, bar, %eax
            ret $foo
            enter $foo, $4
            int $foo
            shll $foo, %eax
            shldl $foo, %eax, %ebx
            btl $foo, %eax
            jecxz ext
        """
        enc = assemble_att_to_x86(src)
        rels = [(r.offset, r.rel_type, r.symbol, r.addend) for r in enc.relocations]
        by_type = {}
        for _, rt, sym, add in rels:
            by_type.setdefault((rt, sym), []).append(add)
        # Data directives use width-appropriate relocation types
        self.assertIn(("R_386_8", "foo"), by_type)
        self.assertIn(("R_386_16", "foo"), by_type)
        self.assertIn(("R_386_PC8", "ext"), by_type)
        self.assertEqual(by_type[("R_386_PC8", "ext")], [-1])
        # Dual relocations: memory addressing + immediate on `testl`/`imull`
        data_rels = [r for r in enc.relocations if r.section == ".data"]
        self.assertEqual([(r.rel_type, r.symbol, r.addend) for r in data_rels], [
            ("R_386_8", "foo", 0),
            ("R_386_16", "foo", 2),
        ])
        text_rels = [r for r in enc.relocations if r.section == ".text"]
        test_rel = [r for r in text_rels if r.symbol == "bar"]
        self.assertEqual(len(test_rel), 2)
        self.assertEqual([r.rel_type for r in test_rel], ["R_386_32", "R_386_32"])
        # ELF32 writer accepts all emitted relocation types
        elf = build_elf32_relocatable(enc)
        self.assertEqual(elf[:4], EI_MAG)

    def test_space_and_alignment_fill_expressions(self) -> None:
        enc = assemble_att_to_x86(".data\n.byte 1\n.space 3, (1 << 4) | 3\n.balign 8, 0xAA\n.byte 2\n")
        self.assertEqual(bytes(enc.sections[".data"].data), bytes.fromhex("01 13 13 13 aa aa aa aa 02"))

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


    def test_mmx_movq_and_packed_ops_without_spurious_66(self) -> None:
        self.assertEqual(_asm_bytes("movq %mm0, %mm1"), bytes.fromhex("0f 6f c8"))
        self.assertEqual(_asm_bytes("movq (%eax), %mm0"), bytes.fromhex("0f 6f 00"))
        self.assertEqual(_asm_bytes("movq %mm0, (%eax)"), bytes.fromhex("0f 7f 00"))
        self.assertEqual(_asm_bytes("pand %mm0, %mm1"), bytes.fromhex("0f db c8"))
        self.assertEqual(_asm_bytes("pxor %mm0, %mm1"), bytes.fromhex("0f ef c8"))
        self.assertEqual(_asm_bytes("paddd %mm0, %mm1"), bytes.fromhex("0f fe c8"))
        # XMM variants keep the mandatory 66 prefix.
        self.assertEqual(_asm_bytes("pand %xmm0, %xmm1"), bytes.fromhex("66 0f db c8"))
        self.assertEqual(_asm_bytes("movq %xmm0, %xmm1"), bytes.fromhex("f3 0f 7e c8"))
        self.assertEqual(_asm_bytes("movq %xmm0, (%eax)"), bytes.fromhex("66 0f d6 00"))

    def test_far_transfers_and_lret(self) -> None:
        self.assertEqual(_asm_bytes("ljmp $0x1234, $0x5678"), bytes.fromhex("ea 78 56 00 00 34 12"))
        self.assertEqual(_asm_bytes("ljmpw $0x1234, $0x5678"), bytes.fromhex("66 ea 78 56 34 12"))
        self.assertEqual(_asm_bytes("lcall $0x1234, $0x5678"), bytes.fromhex("9a 78 56 00 00 34 12"))
        self.assertEqual(_asm_bytes("lcallw $0x1234, $0x5678"), bytes.fromhex("66 9a 78 56 34 12"))
        self.assertEqual(_asm_bytes("ljmp *(%eax)"), bytes.fromhex("ff 28"))
        self.assertEqual(_asm_bytes("ljmpw *(%eax)"), bytes.fromhex("66 ff 28"))
        self.assertEqual(_asm_bytes("lcall *(%eax)"), bytes.fromhex("ff 18"))
        self.assertEqual(_asm_bytes("lcallw *(%eax)"), bytes.fromhex("66 ff 18"))
        self.assertEqual(_asm_bytes("lret"), bytes.fromhex("cb"))
        self.assertEqual(_asm_bytes("lretl"), bytes.fromhex("cb"))
        self.assertEqual(_asm_bytes("lretw"), bytes.fromhex("66 cb"))
        self.assertEqual(_asm_bytes("lret $4"), bytes.fromhex("ca 04 00"))
        self.assertEqual(_asm_bytes("lretw $4"), bytes.fromhex("66 ca 04 00"))
        with self.assertRaises(Exception):
            _asm_bytes("ljmp *%eax")
        with self.assertRaises(Exception):
            _asm_bytes("lcall *%eax")

    def test_x87_status_control_word_wait_and_pop_forms(self) -> None:
        self.assertEqual(_asm_bytes("fstsw (%eax)"), bytes.fromhex("9b dd 38"))
        self.assertEqual(_asm_bytes("fstcw (%eax)"), bytes.fromhex("9b d9 38"))
        self.assertEqual(_asm_bytes("fstsw"), bytes.fromhex("9b df e0"))
        self.assertEqual(_asm_bytes("fnstsw"), bytes.fromhex("df e0"))
        self.assertEqual(_asm_bytes("fstsw %fs:(%eax)"), bytes.fromhex("9b 64 dd 38"))
        self.assertEqual(_asm_bytes("fstcw %fs:(%eax)"), bytes.fromhex("9b 64 d9 38"))
        self.assertEqual(_asm_bytes("fnstsw %fs:(%eax)"), bytes.fromhex("64 dd 38"))
        self.assertEqual(_asm_bytes("faddp %st(2)"), bytes.fromhex("de c2"))
        self.assertEqual(_asm_bytes("fmulp %st(2)"), bytes.fromhex("de ca"))
        self.assertEqual(_asm_bytes("fsubp %st(2)"), bytes.fromhex("de e2"))
        self.assertEqual(_asm_bytes("fsubrp %st(2)"), bytes.fromhex("de ea"))
        self.assertEqual(_asm_bytes("fdivp %st(2)"), bytes.fromhex("de f2"))
        self.assertEqual(_asm_bytes("fdivrp %st(2)"), bytes.fromhex("de fa"))
        self.assertEqual(_asm_bytes("faddp %st(0)"), bytes.fromhex("de c0"))
        with self.assertRaises(Exception):
            _asm_bytes("fsubp %st(1), %st")

    def test_sse_compare_immediate_predicates(self) -> None:
        self.assertEqual(_asm_bytes("cmpps $1, %xmm0, %xmm1"), bytes.fromhex("0f c2 c8 01"))
        self.assertEqual(_asm_bytes("cmppd $1, %xmm0, %xmm1"), bytes.fromhex("66 0f c2 c8 01"))
        self.assertEqual(_asm_bytes("cmpss $1, %xmm0, %xmm1"), bytes.fromhex("f3 0f c2 c8 01"))
        self.assertEqual(_asm_bytes("cmpsd $1, %xmm0, %xmm1"), bytes.fromhex("f2 0f c2 c8 01"))

    def test_canonical_prefix_ordering_and_validation(self) -> None:
        self.assertEqual(_asm_bytes("rep movsw"), bytes.fromhex("66 f3 a5"))
        self.assertEqual(_asm_bytes("repne scasw"), bytes.fromhex("66 f2 af"))
        self.assertEqual(_asm_bytes("rep retw"), bytes.fromhex("66 f3 c3"))
        self.assertEqual(_asm_bytes("lock addw %ax, (%eax)"), bytes.fromhex("66 f0 01 00"))
        self.assertEqual(_asm_bytes("lock addw %ax, %fs:(%eax)"), bytes.fromhex("64 66 f0 01 00"))
        self.assertEqual(_asm_bytes("movw %fs:(%eax), %ax"), bytes.fromhex("64 66 8b 00"))
        self.assertEqual(_asm_bytes("movss %fs:(%eax), %xmm0"), bytes.fromhex("64 f3 0f 10 00"))
        self.assertEqual(_asm_bytes("nopw %fs:(%eax)"), bytes.fromhex("64 66 0f 1f 00"))
        for bad in (
            "movb %eax, %ebx", "movw %eax, %bx", "imulb %bl, %al",
            "addb %eax, %ebx", "testb %bx, %al", "cmpxchgb %eax, %ebx",
            "setne %ax", "incb %eax", "mulb %eax", "leal (%eax), %ax",
            "jmpl f", "rep pause",
        ):
            with self.assertRaises(Exception, msg=bad):
                _asm_bytes(bad)

    def test_local_comm_allocated_in_bss_and_alignment_validation(self) -> None:
        enc = assemble_att_to_x86(
            ".local a\n.comm a,1\n.local b\n.comm b,2\n.local c\n.comm c,3\n"
        )
        self.assertEqual(enc.symbols["a"], (".bss", 0))
        self.assertEqual(enc.symbols["b"], (".bss", 1))
        self.assertEqual(enc.symbols["c"], (".bss", 3))
        self.assertEqual(enc.sections[".bss"].bss_size, 6)
        self.assertEqual(enc.sym_common, {})

        enc2 = assemble_att_to_x86(".local a\n.comm a,4,16\n.local b\n.comm b,4,8\n")
        self.assertEqual(enc2.symbols["a"], (".bss", 0))
        self.assertEqual(enc2.symbols["b"], (".bss", 8))
        self.assertEqual(enc2.sections[".bss"].align, 16)

        with self.assertRaises(Exception):
            assemble_att_to_x86(".data\n.byte 1\n.balign 3\n")
        with self.assertRaises(Exception):
            assemble_att_to_x86(".data\n.byte 1\n.align 3\n")
        with self.assertRaises(Exception):
            assemble_att_to_x86(".data\n.byte 1\n.p2align -1\n")

class TestCX86RoundTripRegressions(unittest.TestCase):
    """Regression coverage for CX86 metadata, relocation, naming, and float edge cases."""

    def _roundtrip(self, source: str):
        orig = assemble_att_to_x86(source)
        blob = encode_att_to_cx86(source)
        att = decode_cx86_to_att(blob)
        recon = assemble_att_to_x86(att)
        ok, msg = verify_equivalent_x86(orig, recon)
        self.assertTrue(ok, msg)
        direct = decode_cx86_to_x86(blob)
        ok_d, msg_d = verify_equivalent_x86(orig, direct)
        self.assertTrue(ok_d, msg_d)
        return orig, att, recon, direct

    def test_nonstandard_section_metadata_roundtrip(self) -> None:
        sources = (
            '.section .data,"ax"\nx: .long 1\n.text\nf: ret\n',
            '.section .rodata,"aw"\nx: .long 1\n.text\nf: ret\n',
            '.section .text,"awx"\n.globl f\nf: ret\n',
            '.section .rodata,"a",@progbits,8\nx: .long 1\n.text\nf: ret\n',
            '.section .mysec,"a",@progbits,4\nx: .long 1\n.text\nf: ret\n',
            '.section .bss,"a"\n.space 4\n.text\nf: ret\n',
        )
        for src in sources:
            with self.subTest(src=src):
                orig, att, recon, direct = self._roundtrip(src)
                orig_meta = {
                    n: (s.flags, s.nobits, s.entsize) for n, s in orig.sections.items()
                }
                for other in (recon, direct):
                    other_meta = {
                        n: (s.flags, s.nobits, s.entsize) for n, s in other.sections.items()
                    }
                    self.assertEqual(orig_meta, other_meta)
                if '.section .data, "ax"' in src:
                    self.assertIn('.section .data, "ax"', att)
                if '@progbits, 8' in src:
                    self.assertIn('.section .rodata, "a", @progbits, 8', att)

    def test_data_small_symbol_relocations_preserved(self) -> None:
        src = (
            '.data\n'
            'x: .byte y+1\n'
            '.word y+2\n'
            '.long y+3\n'
            '.text\n'
            '.globl y\n'
            'y:\n'
            '.byte 0\n'
        )
        orig, att, recon, direct = self._roundtrip(src)
        expected = [
            ('.data', 0, 'y', 'R_386_8', 1),
            ('.data', 1, 'y', 'R_386_16', 2),
            ('.data', 3, 'y', 'R_386_32', 3),
        ]
        for enc in (orig, recon, direct):
            self.assertEqual(
                [(r.section, r.offset, r.symbol, r.rel_type, r.addend) for r in enc.relocations],
                expected,
            )
        self.assertIn('.byte y+1', att)
        self.assertIn('.word y+2', att)
        self.assertIn('.long y+3', att)

    def test_synthetic_symbols_avoid_explicit_label_collisions(self) -> None:
        code_src = '.text\nfoo: jmp bar\nbar: ret\n.globl .L0\n.L0: nop\n'
        orig, att, recon, _ = self._roundtrip(code_src)
        self.assertEqual(bytes(orig.sections['.text'].data), bytes.fromhex('eb00c390'))
        self.assertEqual(bytes(recon.sections['.text'].data), bytes.fromhex('eb00c390'))
        self.assertIn('jmp .L1', att)
        self.assertIn('.L1:', att)
        self.assertIn('.L0:', att)
        self.assertEqual(att.count('.L0:'), 1)

        data_src = (
            '.data\na: .long b\nb: .long 1\n'
            '.globl .D0\n.D0: .long 2\n.text\nret\n'
        )
        orig_data, att_data, recon_data, _ = self._roundtrip(data_src)
        self.assertEqual(bytes(recon_data.sections['.data'].data), bytes(orig_data.sections['.data'].data))
        self.assertEqual(att_data.count('.D0:'), 1)
        self.assertIn('.D1:', att_data)

    def test_float_nan_gas_bits_and_cx86_roundtrip(self) -> None:
        src = (
            '.data\n'
            '.float nan, -nan, 1.5\n'
            '.double nan, -nan, -0.0\n'
        )
        orig = assemble_att_to_x86(src)
        self.assertEqual(
            bytes(orig.sections['.data'].data).hex(),
            'ffffff7fffffffff0000c03f'
            'ffffffffffffff7fffffffffffffffff0000000000000080',
        )
        _, att, recon, direct = self._roundtrip(src)
        self.assertEqual(bytes(recon.sections['.data'].data), bytes(orig.sections['.data'].data))
        self.assertEqual(bytes(direct.sections['.data'].data), bytes(orig.sections['.data'].data))
        self.assertIn('.float nan, -nan, 1.5', att)
        self.assertIn('.double nan, -nan, -0.0', att)

    def test_float_progression_and_local_common_roundtrip(self) -> None:
        self._roundtrip('.data\nf: .float 1.0, 2.0, 3.0\n.text\nret\n')
        self._roundtrip('.data\nf: .double 1.0, 2.0, 3.0\n.text\nret\n')

        src = (
            '.local buf\n'
            '.comm buf,16\n'
            '.text\n'
            'f:\n'
            '    movl $buf, %eax\n'
            '    ret\n'
        )
        orig, _, recon, _ = self._roundtrip(src)
        self.assertEqual(recon.sections['.bss'].bss_size, 16)
        self.assertEqual(recon.sections['.bss'].bss_size, orig.sections['.bss'].bss_size)

        blob_named = encode_att_to_cx86(src, preserve_local_names=True)
        recon_named = assemble_att_to_x86(decode_cx86_to_att(blob_named))
        self.assertEqual(recon_named.symbols, orig.symbols)
        self.assertEqual(recon_named.sections['.bss'].bss_size, 16)

    def test_shift_immediate_range_validation(self) -> None:
        self.assertEqual(_asm_bytes('shll $0, %eax'), bytes.fromhex('c1 e0 00'))
        self.assertEqual(_asm_bytes('shll $255, %eax'), bytes.fromhex('c1 e0 ff'))
        self.assertEqual(_asm_bytes('shldl $255, %eax, %ebx'), bytes.fromhex('0f a4 c3 ff'))
        for bad in ('shll $256, %eax', 'shll $-1, %eax', 'shldl $256, %eax, %ebx'):
            with self.assertRaises(Exception, msg=bad):
                _asm_bytes(bad)

    def test_decoder_corrupt_and_truncated_inputs(self) -> None:
        import random
        from asmcodec.cx86_decoder import CX86Decoder, CX86DecodeError

        src = ".text\n.globl main\nmain:\n    movl $1, %eax\n    ret\n"
        rng = random.Random(42)
        samples = [b"", b"\xfe", b"\xff", b"\x00", b"\xff\x00"]
        for raw in (False, True):
            blob = encode_att_to_cx86(src, raw_bits=raw)
            samples.extend(blob[:cut] for cut in range(1, len(blob)))
            for _ in range(100):
                b = bytearray(blob)
                b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
                samples.append(bytes(b))
        samples.extend(
            bytes(rng.getrandbits(8) for _ in range(rng.randint(1, 32))) for _ in range(150)
        )
        for s in samples:
            try:
                CX86Decoder(s).decode()
            except (ValueError, CX86DecodeError):
                pass


if __name__ == "__main__":
    unittest.main()
