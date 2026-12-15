"""Standard IA-32 (x86 32-bit) Multi-Pass Machine Code Encoder with Branch Relaxation."""

from __future__ import annotations
from dataclasses import dataclass, field
import struct
from typing import Dict, List, Optional, Set, Tuple

from .ast_nodes import (
    DataDirective,
    EquDef,
    Expr,
    ImmOp,
    Instruction,
    IntLit,
    LabelDef,
    MemOp,
    ModuleIR,
    Operand,
    RegOp,
    RelocValue,
    SectionIR,
)
from .parser import ParseError, eval_expr
from .x86_isa import (
    ALU_OPS,
    BIT_TEST_OPS,
    COND_CODES,
    FPU_MEM_OPS,
    MOV_EXT_OPS,
    PREFIX_BYTES,
    REL8_ONLY_BRANCHES,
    SEG_PREFIX_BYTES,
    SHIFT_OPS,
    SSE_BINARY_OPS,
    SSE_MOV_PAIRS,
    UNARY_F6_F7,
    ZERO_OP_INSNS,
    split_base_and_size,
)


class EncodeError(ValueError):
    """Raised when an instruction or operand violates IA-32 encoding rules."""


@dataclass
class Relocation:
    section: str        # section where patch applies, e.g. '.text'
    offset: int         # byte offset inside `section`
    symbol: str         # target symbol or section name
    rel_type: str       # 'R_386_32' or 'R_386_PC32'
    addend: int = 0     # signed addend (already written into the 32-bit slot for ELF32 REL)


@dataclass
class EncodedInsnLog:
    section: str
    offset: int
    raw_bytes: bytes
    text: str
    relocs: List[Relocation] = field(default_factory=list)


@dataclass
class EncodedSection:
    name: str
    flags: str
    nobits: bool
    data: bytearray = field(default_factory=bytearray)
    bss_size: int = 0
    align: int = 1


@dataclass
class EncodedModule:
    sections: Dict[str, EncodedSection]
    section_order: List[str]
    symbols: Dict[str, Tuple[Optional[str], int]]  # sym_name -> (section_or_None_if_undef, offset)
    sym_bindings: Dict[str, str]                   # sym_name -> 'local' | 'global' | 'weak'
    sym_visibilities: Dict[str, str]               # sym_name -> 'default' | 'hidden'
    sym_types: Dict[str, str]                      # sym_name -> 'notype' | 'function' | 'object'
    relocations: List[Relocation]
    insn_logs: List[EncodedInsnLog]


def _fits_s8(val: int) -> bool:
    return -128 <= val <= 127


def _pack_imm(val: int, size: int) -> bytes:
    if size == 1:
        return struct.pack("<B", val & 0xFF)
    if size == 2:
        return struct.pack("<H", val & 0xFFFF)
    if size == 4:
        return struct.pack("<I", val & 0xFFFFFFFF)
    if size == 8:
        return struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF)
    raise EncodeError(f"Invalid immediate byte size {size}")


def format_instruction_att(insn: Instruction) -> str:
    """Pretty-print an Instruction back to canonical AT&T text (for listings)."""
    pfx = (" ".join(insn.prefixes) + " ") if insn.prefixes else ""
    if not insn.operands:
        return f"{pfx}{insn.mnemonic}"

    def _fmt_expr(e: Expr) -> str:
        from .ast_nodes import BinOp, DotRef, SymRef, UnaryOp
        if isinstance(e, IntLit):
            return str(e.value)
        if isinstance(e, SymRef):
            return e.name
        if isinstance(e, DotRef):
            return "."
        if isinstance(e, UnaryOp):
            return f"{e.op}{_fmt_expr(e.operand)}"
        if isinstance(e, BinOp):
            return f"({_fmt_expr(e.left)}{e.op}{_fmt_expr(e.right)})"
        return "?"

    ops_s: List[str] = []
    for idx, op in enumerate(insn.operands):
        star = "*" if (insn.indirect and idx == 0) else ""
        if isinstance(op, RegOp):
            ops_s.append(f"{star}%{op.name}")
        elif isinstance(op, ImmOp):
            ops_s.append(f"${_fmt_expr(op.expr)}")
        elif isinstance(op, MemOp):
            seg_s = f"%{op.seg.name}:" if op.seg else ""
            disp_s = _fmt_expr(op.disp) if op.disp is not None else ""
            if op.base is None and op.index is None:
                ops_s.append(f"{star}{seg_s}{disp_s}")
            else:
                b_s = f"%{op.base.name}" if op.base else ""
                if op.index is not None:
                    sc_s = f",{op.scale}" if op.scale != 1 else ""
                    ops_s.append(f"{star}{seg_s}{disp_s}({b_s},%{op.index.name}{sc_s})")
                else:
                    ops_s.append(f"{star}{seg_s}{disp_s}({b_s})")
    return f"{pfx}{insn.mnemonic} {', '.join(ops_s)}"


class X86Encoder:
    """Multi-pass IA-32 standard machine code encoder."""

    def __init__(self, module: ModuleIR) -> None:
        self.module = module
        self.equ_map: Dict[str, EquDef] = {eq.name: eq for eq in module.equs}
        self.sym_positions: Dict[str, Tuple[str, int]] = {}
        self.item_offsets: Dict[Tuple[str, int], int] = {}
        # Track which local jump items have been widened from rel8 -> rel32
        self.wide_jumps: Set[Tuple[str, int]] = set()

    def _eval(self, expr: Optional[Expr], strict: bool) -> RelocValue:
        if expr is None:
            return RelocValue(0)
        try:
            rv = eval_expr(expr, self.sym_positions, self.item_offsets, self.equ_map)
        except ParseError:
            if not strict:
                return RelocValue(0, pos_sym="__pending__")
            raise
        if rv.neg_sym is not None and strict:
            raise EncodeError(f"Unresolved negative symbol `{rv.neg_sym}` in relocation expression")
        return rv

    def _encode_modrm_rm(
        self,
        reg_field: int,
        rm_op: Operand,
        sec_name: str,
        cur_end_preview_offset: int,
        strict: bool,
    ) -> Tuple[bytes, bytes, Optional[Tuple[int, str, str, int]]]:
        """Encode ModR/M (+ SIB + disp) for `reg_field` (0..7) and `rm_op` (`RegOp` or `MemOp`).
        Returns `(seg_prefix_bytes, modrm_sib_disp_bytes, optional_reloc_spec)`
        where `optional_reloc_spec = (rel_offset_inside_returned_bytes, symbol, rel_type, addend)`.
        """
        if isinstance(rm_op, RegOp):
            modrm = (0b11 << 6) | ((reg_field & 7) << 3) | (rm_op.num & 7)
            return b"", bytes([modrm]), None

        if not isinstance(rm_op, MemOp):
            raise EncodeError(f"Expected register or memory operand for ModR/M, got `{rm_op}`")

        seg_pfx = bytes([SEG_PREFIX_BYTES[rm_op.seg.name]]) if rm_op.seg else b""
        rv = self._eval(rm_op.disp, strict)
        has_sym = rv.pos_sym is not None
        disp_val = rv.const

        base = rm_op.base
        index = rm_op.index
        scale = rm_op.scale
        scale_bits = {1: 0, 2: 1, 4: 2, 8: 3}[scale]

        if base is not None and base.cls != "R32":
            raise EncodeError(f"32-bit addressing requires 32-bit base register, got `%{base.name}`")
        if index is not None:
            if index.cls != "R32":
                raise EncodeError(f"32-bit addressing requires 32-bit index register, got `%{index.name}`")
            if index.name == "esp":
                raise EncodeError("`%esp` cannot be used as SIB index register in IA-32")

        out = bytearray()
        reloc_spec: Optional[Tuple[int, str, str, int]] = None

        # Case 1: Absolute displacement only `disp32` (no base, no index)
        if base is None and index is None:
            modrm = (0b00 << 6) | ((reg_field & 7) << 3) | 0b101
            out.append(modrm)
            disp_pos = len(out)
            out.extend(_pack_imm(disp_val, 4))
            if has_sym and rv.pos_sym:
                reloc_spec = (disp_pos, rv.pos_sym, "R_386_32", disp_val)
            return seg_pfx, bytes(out), reloc_spec

        # Case 2: Index without base `disp(,index,scale)` -> ModRM(mod=00, rm=4) + SIB(scale, index, base=5) + disp32
        if base is None and index is not None:
            modrm = (0b00 << 6) | ((reg_field & 7) << 3) | 0b100
            sib = (scale_bits << 6) | ((index.num & 7) << 3) | 0b101
            out.append(modrm)
            out.append(sib)
            disp_pos = len(out)
            out.extend(_pack_imm(disp_val, 4))
            if has_sym and rv.pos_sym:
                reloc_spec = (disp_pos, rv.pos_sym, "R_386_32", disp_val)
            return seg_pfx, bytes(out), reloc_spec

        # Case 3: Base present (with or without index)
        assert base is not None
        need_sib = (index is not None) or (base.num == 4)  # %esp is reg 4

        # Decide displacement size: 0, 1 (disp8), or 4 (disp32)
        if not has_sym and disp_val == 0 and base.num != 5:  # %ebp (5) requires at least disp8=0
            mod = 0b00
            disp_size = 0
        elif not has_sym and _fits_s8(disp_val):
            mod = 0b01
            disp_size = 1
        else:
            mod = 0b10
            disp_size = 4

        rm_bits = 0b100 if need_sib else (base.num & 7)
        modrm = (mod << 6) | ((reg_field & 7) << 3) | rm_bits
        out.append(modrm)
        if need_sib:
            idx_bits = (index.num & 7) if index is not None else 0b100  # 100 = no index
            sib = (scale_bits << 6) | (idx_bits << 3) | (base.num & 7)
            out.append(sib)

        if disp_size == 1:
            out.extend(_pack_imm(disp_val, 1))
        elif disp_size == 4:
            disp_pos = len(out)
            out.extend(_pack_imm(disp_val, 4))
            if has_sym and rv.pos_sym:
                reloc_spec = (disp_pos, rv.pos_sym, "R_386_32", disp_val)

        return seg_pfx, bytes(out), reloc_spec

    def _is_same_section_local_target(self, sym: Optional[str], sec_name: str) -> Optional[int]:
        """If `sym` is defined in `sec_name`, return its byte offset; else None."""
        if not sym or sym == "__pending__":
            return None
        pos = self.sym_positions.get(sym)
        if pos is not None and pos[0] == sec_name:
            return pos[1]
        return None

    def encode_instruction(
        self,
        insn: Instruction,
        sec_name: str,
        item_idx: int,
        cur_offset: int,
        strict: bool,
    ) -> Tuple[bytes, Optional[Relocation]]:
        """Encode a single `Instruction` at `(sec_name, cur_offset)`."""
        pfx_bytes = bytearray()
        for p in insn.prefixes:
            pfx_bytes.append(PREFIX_BYTES[p])

        m = insn.mnemonic.lower()
        ops = insn.operands

        # Disambiguate `movsd` / `cmpsd` with 0 operands (string op!) vs 2 operands (SSE2!)
        if m == "movsd" and len(ops) == 0:
            return bytes(pfx_bytes) + ZERO_OP_INSNS["movsd_str"], None
        if m == "cmpsd" and len(ops) == 0:
            return bytes(pfx_bytes) + ZERO_OP_INSNS["cmpsd_str"], None

        # 1. Zero-operand fixed instructions
        if len(ops) == 0 and m in ZERO_OP_INSNS:
            return bytes(pfx_bytes) + ZERO_OP_INSNS[m], None

        # 2. `ret $imm16` / `enter $imm16, $imm8` / `int $imm8`
        if m in ("ret", "retl", "retw") and len(ops) == 1 and isinstance(ops[0], ImmOp):
            rv = self._eval(ops[0].expr, strict)
            op_pfx = b"\x66" if m == "retw" else b""
            return bytes(pfx_bytes) + op_pfx + b"\xC2" + _pack_imm(rv.const, 2), None

        if m == "enter" and len(ops) == 2 and isinstance(ops[0], ImmOp) and isinstance(ops[1], ImmOp):
            v0 = self._eval(ops[0].expr, strict).const
            v1 = self._eval(ops[1].expr, strict).const
            return bytes(pfx_bytes) + b"\xC8" + _pack_imm(v0, 2) + _pack_imm(v1, 1), None

        if m == "int" and len(ops) == 1 and isinstance(ops[0], ImmOp):
            v = self._eval(ops[0].expr, strict).const
            return bytes(pfx_bytes) + b"\xCD" + _pack_imm(v, 1), None

        # 3. Fixed rel8 branches: `loop`, `loope`, `loopne`, `jecxz`, `jcxz`
        if m in REL8_ONLY_BRANCHES or m == "jcxz":
            if len(ops) != 1 or not isinstance(ops[0], MemOp):
                raise EncodeError(f"Line {insn.line_no}: `{m}` expects branch label")
            addr_pfx = b"\x67" if m == "jcxz" else b""
            opcode = 0xE3 if m == "jcxz" else REL8_ONLY_BRANCHES[m]
            rv = self._eval(ops[0].disp, strict)
            insn_len = len(pfx_bytes) + len(addr_pfx) + 2
            target_off = self._is_same_section_local_target(rv.pos_sym, sec_name)
            if strict:
                if target_off is None:
                    raise EncodeError(f"Line {insn.line_no}: `{m}` target `{rv.pos_sym}` must be in `{sec_name}`")
                rel = (target_off + rv.const) - (cur_offset + insn_len)
                if not _fits_s8(rel):
                    raise EncodeError(f"Line {insn.line_no}: `{m}` target out of 8-bit range ({rel})")
            else:
                rel = 0
            return bytes(pfx_bytes) + addr_pfx + bytes([opcode]) + _pack_imm(rel, 1), None

        # 4. `call` and `jmp` (direct & indirect `*`)
        if m in ("call", "calll", "jmp", "jmpl"):
            is_call = m.startswith("call")
            if len(ops) != 1:
                raise EncodeError(f"Line {insn.line_no}: `{m}` expects 1 operand")
            if insn.indirect:
                digit = 2 if is_call else 4
                seg_p, modrm_b, rspec = self._encode_modrm_rm(digit, ops[0], sec_name, cur_offset, strict)
                res = bytes(pfx_bytes) + seg_p + b"\xFF" + modrm_b
                reloc = None
                if rspec is not None:
                    roff, sym, rtype, add = rspec
                    reloc = Relocation(sec_name, cur_offset + len(pfx_bytes) + len(seg_p) + 1 + roff, sym, rtype, add)
                return res, reloc

            if not isinstance(ops[0], MemOp) or not ops[0].is_bare_expr:
                raise EncodeError(f"Line {insn.line_no}: Direct `{m}` requires bare target expression")
            rv = self._eval(ops[0].disp, strict)
            target_off = self._is_same_section_local_target(rv.pos_sym, sec_name)
            meta = self.module.sym_meta.get(rv.pos_sym or "")
            is_weak = meta is not None and meta.binding == "weak"

            if is_call:
                # Direct near call: E8 rel32
                insn_len = len(pfx_bytes) + 5
                if target_off is not None and not is_weak:
                    rel = (target_off + rv.const) - (cur_offset + insn_len)
                    return bytes(pfx_bytes) + b"\xE8" + _pack_imm(rel, 4), None
                # External or cross-section call -> R_386_PC32 with -4 addend
                addend = rv.const - 4
                res = bytes(pfx_bytes) + b"\xE8" + _pack_imm(addend, 4)
                reloc = Relocation(sec_name, cur_offset + len(pfx_bytes) + 1, rv.pos_sym or "", "R_386_PC32", addend) if rv.pos_sym else None
                return res, reloc
            else:
                # Direct jump: short EB rel8 if local & not widened, else near E9 rel32
                is_local = (target_off is not None and not is_weak) or (not strict and rv.pos_sym in self.sym_positions and self.sym_positions[rv.pos_sym][0] == sec_name)
                use_wide = (not is_local) or ((sec_name, item_idx) in self.wide_jumps)
                if not use_wide:
                    insn_len = len(pfx_bytes) + 2
                    rel = ((target_off or 0) + rv.const) - (cur_offset + insn_len)
                    return bytes(pfx_bytes) + b"\xEB" + _pack_imm(rel, 1), None
                insn_len = len(pfx_bytes) + 5
                if target_off is not None and not is_weak:
                    rel = (target_off + rv.const) - (cur_offset + insn_len)
                    return bytes(pfx_bytes) + b"\xE9" + _pack_imm(rel, 4), None
                addend = rv.const - 4
                res = bytes(pfx_bytes) + b"\xE9" + _pack_imm(addend, 4)
                reloc = Relocation(sec_name, cur_offset + len(pfx_bytes) + 1, rv.pos_sym or "", "R_386_PC32", addend) if rv.pos_sym else None
                return res, reloc

        # 5. Conditional Jumps `j<cc>`
        if m.startswith("j") and m[1:] in COND_CODES:
            cc = COND_CODES[m[1:]]
            if len(ops) != 1 or not isinstance(ops[0], MemOp) or not ops[0].is_bare_expr:
                raise EncodeError(f"Line {insn.line_no}: `{m}` expects target label")
            rv = self._eval(ops[0].disp, strict)
            target_off = self._is_same_section_local_target(rv.pos_sym, sec_name)
            meta = self.module.sym_meta.get(rv.pos_sym or "")
            is_weak = meta is not None and meta.binding == "weak"
            is_local = (target_off is not None and not is_weak) or (not strict and rv.pos_sym in self.sym_positions and self.sym_positions[rv.pos_sym][0] == sec_name)
            use_wide = (not is_local) or ((sec_name, item_idx) in self.wide_jumps)
            if not use_wide:
                insn_len = len(pfx_bytes) + 2
                rel = ((target_off or 0) + rv.const) - (cur_offset + insn_len)
                return bytes(pfx_bytes) + bytes([0x70 + cc]) + _pack_imm(rel, 1), None
            insn_len = len(pfx_bytes) + 6
            if target_off is not None and not is_weak:
                rel = (target_off + rv.const) - (cur_offset + insn_len)
                return bytes(pfx_bytes) + bytes([0x0F, 0x80 + cc]) + _pack_imm(rel, 4), None
            addend = rv.const - 4
            res = bytes(pfx_bytes) + bytes([0x0F, 0x80 + cc]) + _pack_imm(addend, 4)
            reloc = Relocation(sec_name, cur_offset + len(pfx_bytes) + 2, rv.pos_sym or "", "R_386_PC32", addend) if rv.pos_sym else None
            return res, reloc

        # 6. `set<cc>` (`0F 90+cc /0`)
        if m.startswith("set") and (m[3:] in COND_CODES or (m.endswith("b") and m[3:-1] in COND_CODES)):
            cc_key = m[3:] if m[3:] in COND_CODES else m[3:-1]
            cc = COND_CODES[cc_key]
            if len(ops) != 1:
                raise EncodeError(f"Line {insn.line_no}: `{m}` expects 1 r/m8 operand")
            seg_p, modrm_b, rspec = self._encode_modrm_rm(0, ops[0], sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + bytes([0x0F, 0x90 + cc])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 7. `cmov<cc>[w|l]` (`0F 40+cc /r`)
        if m.startswith("cmov"):
            tail = m[4:]
            sz_pfx = b""
            if tail in COND_CODES:
                cc = COND_CODES[tail]
                if len(ops) == 2 and isinstance(ops[1], RegOp) and ops[1].size == 2:
                    sz_pfx = b"\x66"
            elif tail.endswith("l") and tail[:-1] in COND_CODES:
                cc = COND_CODES[tail[:-1]]
            elif tail.endswith("w") and tail[:-1] in COND_CODES:
                cc = COND_CODES[tail[:-1]]
                sz_pfx = b"\x66"
            else:
                cc = -1
            if cc >= 0:
                if len(ops) != 2 or not isinstance(ops[1], RegOp):
                    raise EncodeError(f"Line {insn.line_no}: `{m}` expects `r/m, reg`")
                seg_p, modrm_b, rspec = self._encode_modrm_rm(ops[1].num, ops[0], sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([0x0F, 0x40 + cc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc

        # 8. SSE / SSE2 Load-Store Pairs (`movss`, `movsd`, `movups`, `movaps`, `movdqa`, `movdqu`, etc.)
        if m in SSE_MOV_PAIRS:
            mpfx, load_op2, store_op2 = SSE_MOV_PAIRS[m]
            if len(ops) != 2:
                raise EncodeError(f"Line {insn.line_no}: `{m}` expects 2 operands")
            src, dst = ops[0], ops[1]
            if isinstance(dst, RegOp) and dst.cls == "XMM":
                seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + mpfx + bytes([0x0F, load_op2])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(src, RegOp) and src.cls == "XMM":
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + mpfx + bytes([0x0F, store_op2])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            raise EncodeError(f"Line {insn.line_no}: Invalid operands for `{m}`")

        # 9. `movd` / `movq`
        if m == "movd" and len(ops) == 2:
            src, dst = ops[0], ops[1]
            if isinstance(dst, RegOp) and dst.cls in ("XMM", "MMX"):
                mpfx = b"\x66" if dst.cls == "XMM" else b""
                seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + mpfx + b"\x0F\x6E"
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(src, RegOp) and src.cls in ("XMM", "MMX"):
                mpfx = b"\x66" if src.cls == "XMM" else b""
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + mpfx + b"\x0F\x7E"
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            raise EncodeError(f"Line {insn.line_no}: Invalid operands for `movd`")

        if m == "movq" and len(ops) == 2:
            src, dst = ops[0], ops[1]
            if isinstance(dst, RegOp) and dst.cls == "XMM":
                seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + b"\xF3\x0F\x7E"
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(src, RegOp) and src.cls == "XMM":
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + b"\x66\x0F\xD6"
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc

        # 10. SSE / SSE2 Binary & Conversion Ops (`addss`, `cvtss2sd`, `ucomisd`, etc.)
        if m in SSE_BINARY_OPS and len(ops) == 2:
            mpfx, op2 = SSE_BINARY_OPS[m]
            src, dst = ops[0], ops[1]
            if not isinstance(dst, RegOp):
                raise EncodeError(f"Line {insn.line_no}: `{m}` destination must be a register")
            seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + mpfx + bytes([0x0F, op2])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 11. x87 FPU Memory & Register Operations
        if m == "fnstsw" and len(ops) == 1 and isinstance(ops[0], RegOp) and ops[0].name == "ax":
            return bytes(pfx_bytes) + b"\xDF\xE0", None
        if m == "fstsw" and len(ops) == 1 and isinstance(ops[0], RegOp) and ops[0].name == "ax":
            return bytes(pfx_bytes) + b"\x9B\xDF\xE0", None

        if m in FPU_MEM_OPS and len(ops) == 1 and isinstance(ops[0], MemOp):
            esc, digit = FPU_MEM_OPS[m]
            seg_p, modrm_b, rspec = self._encode_modrm_rm(digit, ops[0], sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + bytes([esc])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        if m.startswith("f"):
            fpu_reg_bytes = self._try_encode_fpu_reg(m, ops, insn.line_no)
            if fpu_reg_bytes is not None:
                return bytes(pfx_bytes) + fpu_reg_bytes, None

        # 12. Zero/Sign-Extending Moves (`movzbl`, `movzwl`, `movsbl`, etc.)
        if m in MOV_EXT_OPS:
            op2, dst_sz, _ = MOV_EXT_OPS[m]
            if len(ops) != 2 or not isinstance(ops[1], RegOp):
                raise EncodeError(f"Line {insn.line_no}: `{m}` expects `r/m, reg`")
            sz_pfx = b"\x66" if dst_sz == 2 else b""
            seg_p, modrm_b, rspec = self._encode_modrm_rm(ops[1].num, ops[0], sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([0x0F, op2])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # Split general mnemonic into `(base, size_bytes)`
        op_sizes = [o.size for o in ops if isinstance(o, RegOp) and o.cls in ("R8", "R16", "R32")]
        base_m, sz = split_base_and_size(m, op_sizes)
        sz_pfx = b"\x66" if sz == 2 else b""

        # 13. `push` / `pop`
        if base_m == "push" and len(ops) == 1:
            op = ops[0]
            if isinstance(op, RegOp):
                if op.cls == "SEG":
                    seg_push = {"es": b"\x06", "cs": b"\x0E", "ss": b"\x16", "ds": b"\x1E", "fs": b"\x0F\xA0", "gs": b"\x0F\xA8"}
                    return bytes(pfx_bytes) + seg_push[op.name], None
                return bytes(pfx_bytes) + sz_pfx + bytes([0x50 + op.num]), None
            if isinstance(op, ImmOp):
                rv = self._eval(op.expr, strict)
                if rv.is_const and _fits_s8(rv.const):
                    return bytes(pfx_bytes) + sz_pfx + b"\x6A" + _pack_imm(rv.const, 1), None
                imm_sz = 2 if sz == 2 else 4
                hdr = bytes(pfx_bytes) + sz_pfx + b"\x68"
                reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_32", rv.const) if rv.pos_sym else None
                return hdr + _pack_imm(rv.const, imm_sz), reloc
            seg_p, modrm_b, rspec = self._encode_modrm_rm(6, op, sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + sz_pfx + b"\xFF"
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        if base_m == "pop" and len(ops) == 1:
            op = ops[0]
            if isinstance(op, RegOp):
                if op.cls == "SEG" and op.name != "cs":
                    seg_pop = {"es": b"\x07", "ss": b"\x17", "ds": b"\x1F", "fs": b"\x0F\xA1", "gs": b"\x0F\xA9"}
                    return bytes(pfx_bytes) + seg_pop[op.name], None
                return bytes(pfx_bytes) + sz_pfx + bytes([0x58 + op.num]), None
            seg_p, modrm_b, rspec = self._encode_modrm_rm(0, op, sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + sz_pfx + b"\x8F"
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 14. `lea`
        if base_m == "lea" and len(ops) == 2 and isinstance(ops[0], MemOp) and isinstance(ops[1], RegOp):
            seg_p, modrm_b, rspec = self._encode_modrm_rm(ops[1].num, ops[0], sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + sz_pfx + b"\x8D"
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 15. `inc` / `dec`
        if base_m in ("inc", "dec") and len(ops) == 1:
            is_dec = base_m == "dec"
            op = ops[0]
            if isinstance(op, RegOp) and sz in (2, 4):
                return bytes(pfx_bytes) + sz_pfx + bytes([(0x48 if is_dec else 0x40) + op.num]), None
            opc = 0xFE if sz == 1 else 0xFF
            seg_p, modrm_b, rspec = self._encode_modrm_rm(1 if is_dec else 0, op, sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 16. `bswap`
        if base_m == "bswap" and len(ops) == 1 and isinstance(ops[0], RegOp):
            return bytes(pfx_bytes) + sz_pfx + bytes([0x0F, 0xC8 + ops[0].num]), None

        # 17. Unary Group 3 (`not`, `neg`, `mul`, `div`, `idiv`)
        if base_m in UNARY_F6_F7 and len(ops) == 1:
            digit = UNARY_F6_F7[base_m]
            opc = 0xF6 if sz == 1 else 0xF7
            seg_p, modrm_b, rspec = self._encode_modrm_rm(digit, ops[0], sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 18. `imul` (1, 2, or 3 operands)
        if base_m == "imul":
            if len(ops) == 1:
                opc = 0xF6 if sz == 1 else 0xF7
                seg_p, modrm_b, rspec = self._encode_modrm_rm(5, ops[0], sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if len(ops) == 2 and not isinstance(ops[0], ImmOp) and isinstance(ops[1], RegOp):
                seg_p, modrm_b, rspec = self._encode_modrm_rm(ops[1].num, ops[0], sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + b"\x0F\xAF"
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if len(ops) in (2, 3) and isinstance(ops[0], ImmOp):
                rm_src = ops[1]
                reg_dst = ops[1] if len(ops) == 2 else ops[2]
                if not isinstance(reg_dst, RegOp):
                    raise EncodeError(f"Line {insn.line_no}: `imul` destination must be register")
                rv = self._eval(ops[0].expr, strict)
                seg_p, modrm_b, rspec = self._encode_modrm_rm(reg_dst.num, rm_src, sec_name, cur_offset, strict)
                if rv.is_const and _fits_s8(rv.const):
                    hdr = bytes(pfx_bytes) + seg_p + sz_pfx + b"\x6B"
                    reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                    return hdr + modrm_b + _pack_imm(rv.const, 1), reloc
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + b"\x69"
                body = hdr + modrm_b
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                if rv.pos_sym:
                    reloc = Relocation(sec_name, cur_offset + len(body), rv.pos_sym, "R_386_32", rv.const)
                return body + _pack_imm(rv.const, sz), reloc

        # 19. `mov` (`b`, `w`, `l`)
        if base_m == "mov" and len(ops) == 2:
            src, dst = ops[0], ops[1]
            # Immediate to Reg (`B0+rb` / `B8+rd`)
            if isinstance(src, ImmOp) and isinstance(dst, RegOp):
                rv = self._eval(src.expr, strict)
                opc = (0xB0 if sz == 1 else 0xB8) + dst.num
                hdr = bytes(pfx_bytes) + sz_pfx + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_32", rv.const) if rv.pos_sym else None
                return hdr + _pack_imm(rv.const, sz), reloc
                # Immediate to Mem (`C6 /0` / `C7 /0`)
            if isinstance(src, ImmOp):
                rv = self._eval(src.expr, strict)
                opc = 0xC6 if sz == 1 else 0xC7
                seg_p, modrm_b, rspec = self._encode_modrm_rm(0, dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                body = hdr + modrm_b
                extra_relocs: List[Relocation] = []
                if rspec is not None:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]))
                if rv.pos_sym:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(body), rv.pos_sym, "R_386_32", rv.const))
                self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
                return body + _pack_imm(rv.const, sz), (extra_relocs[0] if extra_relocs else None)
            # Short moffs <-> %al/%ax/%eax (`A0..A3`)
            if isinstance(src, MemOp) and src.base is None and src.index is None and isinstance(dst, RegOp) and dst.num == 0 and dst.cls in ("R8", "R16", "R32"):
                rv = self._eval(src.disp, strict)
                seg_p = bytes([SEG_PREFIX_BYTES[src.seg.name]]) if src.seg else b""
                opc = 0xA0 if sz == 1 else 0xA1
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_32", rv.const) if rv.pos_sym else None
                return hdr + _pack_imm(rv.const, 4), reloc
            if isinstance(dst, MemOp) and dst.base is None and dst.index is None and isinstance(src, RegOp) and src.num == 0 and src.cls in ("R8", "R16", "R32"):
                rv = self._eval(dst.disp, strict)
                seg_p = bytes([SEG_PREFIX_BYTES[dst.seg.name]]) if dst.seg else b""
                opc = 0xA2 if sz == 1 else 0xA3
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_32", rv.const) if rv.pos_sym else None
                return hdr + _pack_imm(rv.const, 4), reloc
            # Reg -> R/M (`88` / `89`)
            if isinstance(src, RegOp) and src.cls in ("R8", "R16", "R32"):
                opc = 0x88 if sz == 1 else 0x89
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            # Mem -> Reg (`8A` / `8B`)
            if isinstance(dst, RegOp) and dst.cls in ("R8", "R16", "R32"):
                opc = 0x8A if sz == 1 else 0x8B
                seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc

        # 20. Standard 8 ALU Ops (`add`, `or`, `adc`, `sbb`, `and`, `sub`, `xor`, `cmp`)
        if base_m in ALU_OPS and len(ops) == 2:
            idx = ALU_OPS[base_m]
            op_base = idx * 8
            src, dst = ops[0], ops[1]
            if isinstance(src, ImmOp):
                rv = self._eval(src.expr, strict)
                # 8-bit `%al` short form (`op_base + 4`, 2 bytes)
                if sz == 1 and isinstance(dst, RegOp) and dst.num == 0:
                    return bytes(pfx_bytes) + bytes([op_base + 4]) + _pack_imm(rv.const, 1), None
                # Sign-extended imm8 `0x83 /idx ib` for 16/32-bit when constant fits in [-128, 127]
                if sz in (2, 4) and rv.is_const and _fits_s8(rv.const):
                    seg_p, modrm_b, rspec = self._encode_modrm_rm(idx, dst, sec_name, cur_offset, strict)
                    hdr = bytes(pfx_bytes) + seg_p + sz_pfx + b"\x83"
                    reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                    return hdr + modrm_b + _pack_imm(rv.const, 1), reloc
                # 16/32-bit `%ax/%eax` short form (`op_base + 5`, 3/5 bytes vs 4/6 bytes)
                if sz in (2, 4) and isinstance(dst, RegOp) and dst.num == 0:
                    hdr = bytes(pfx_bytes) + sz_pfx + bytes([op_base + 5])
                    reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_32", rv.const) if rv.pos_sym else None
                    return hdr + _pack_imm(rv.const, sz), reloc
                # General `0x80` (8-bit) or `0x81` (16/32-bit)
                opc = 0x80 if sz == 1 else 0x81
                seg_p, modrm_b, rspec = self._encode_modrm_rm(idx, dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                body = hdr + modrm_b
                extra_relocs = []
                if rspec is not None:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]))
                if rv.pos_sym:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(body), rv.pos_sym, "R_386_32", rv.const))
                self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
                return body + _pack_imm(rv.const, sz), (extra_relocs[0] if extra_relocs else None)

            if isinstance(src, RegOp):
                opc = op_base + (0 if sz == 1 else 1)
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc

            if isinstance(dst, RegOp):
                opc = op_base + (2 if sz == 1 else 3)
                seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc

        # 21. `test`
        if base_m == "test" and len(ops) == 2:
            src, dst = ops[0], ops[1]
            if isinstance(src, ImmOp):
                rv = self._eval(src.expr, strict)
                if isinstance(dst, RegOp) and dst.num == 0:
                    opc = 0xA8 if sz == 1 else 0xA9
                    hdr = bytes(pfx_bytes) + sz_pfx + bytes([opc])
                    reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_32", rv.const) if rv.pos_sym else None
                    return hdr + _pack_imm(rv.const, sz), reloc
                opc = 0xF6 if sz == 1 else 0xF7
                seg_p, modrm_b, rspec = self._encode_modrm_rm(0, dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                body = hdr + modrm_b
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                if rv.pos_sym and reloc is None:
                    reloc = Relocation(sec_name, cur_offset + len(body), rv.pos_sym, "R_386_32", rv.const)
                return body + _pack_imm(rv.const, sz), reloc
            reg_op, rm_op = (src, dst) if isinstance(src, RegOp) else (dst, src)
            if not isinstance(reg_op, RegOp):
                raise EncodeError(f"Line {insn.line_no}: `test` requires a register or immediate")
            opc = 0x84 if sz == 1 else 0x85
            seg_p, modrm_b, rspec = self._encode_modrm_rm(reg_op.num, rm_op, sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 22. `xchg`
        if base_m == "xchg" and len(ops) == 2:
            src, dst = ops[0], ops[1]
            if sz in (2, 4) and isinstance(src, RegOp) and isinstance(dst, RegOp):
                if src.num == 0:
                    return bytes(pfx_bytes) + sz_pfx + bytes([0x90 + dst.num]), None
                if dst.num == 0:
                    return bytes(pfx_bytes) + sz_pfx + bytes([0x90 + src.num]), None
            reg_op, rm_op = (src, dst) if isinstance(src, RegOp) else (dst, src)
            if not isinstance(reg_op, RegOp):
                raise EncodeError(f"Line {insn.line_no}: `xchg` requires at least one register")
            opc = 0x86 if sz == 1 else 0x87
            seg_p, modrm_b, rspec = self._encode_modrm_rm(reg_op.num, rm_op, sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 23. `xadd` & `cmpxchg`
        if base_m in ("xadd", "cmpxchg") and len(ops) == 2 and isinstance(ops[0], RegOp):
            op2 = (0xC0 if sz == 1 else 0xC1) if base_m == "xadd" else (0xB0 if sz == 1 else 0xB1)
            seg_p, modrm_b, rspec = self._encode_modrm_rm(ops[0].num, ops[1], sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([0x0F, op2])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 24. Shifts & Rotates (`shl`, `sal`, `shr`, `sar`, `rol`, `ror`, `rcl`, `rcr`)
        if base_m in SHIFT_OPS and len(ops) in (1, 2):
            digit = SHIFT_OPS[base_m]
            # 1-operand form `shll %eax` implies shift by 1
            cnt_op = ImmOp(IntLit(1)) if len(ops) == 1 else ops[0]
            dst = ops[-1]
            if isinstance(cnt_op, RegOp) and cnt_op.name == "cl":
                opc = 0xD2 if sz == 1 else 0xD3
                seg_p, modrm_b, rspec = self._encode_modrm_rm(digit, dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(cnt_op, ImmOp):
                rv = self._eval(cnt_op.expr, strict)
                seg_p, modrm_b, rspec = self._encode_modrm_rm(digit, dst, sec_name, cur_offset, strict)
                if rv.is_const and rv.const == 1:
                    opc = 0xD0 if sz == 1 else 0xD1
                    hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                    reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                    return hdr + modrm_b, reloc
                opc = 0xC0 if sz == 1 else 0xC1
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b + _pack_imm(rv.const, 1), reloc

        # 25. Double-precision shifts `shld` / `shrd`
        if base_m in ("shld", "shrd") and len(ops) == 3 and isinstance(ops[1], RegOp):
            cnt_op, reg_src, rm_dst = ops[0], ops[1], ops[2]
            base_op2 = 0xA4 if base_m == "shld" else 0xAC
            if isinstance(cnt_op, RegOp) and cnt_op.name == "cl":
                seg_p, modrm_b, rspec = self._encode_modrm_rm(reg_src.num, rm_dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([0x0F, base_op2 + 1])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(cnt_op, ImmOp):
                rv = self._eval(cnt_op.expr, strict)
                seg_p, modrm_b, rspec = self._encode_modrm_rm(reg_src.num, rm_dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([0x0F, base_op2])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b + _pack_imm(rv.const, 1), reloc

        # 26. Bit scan & population count (`bsf`, `bsr`, `popcnt`, `lzcnt`, `tzcnt`)
        if base_m in ("bsf", "bsr", "popcnt", "lzcnt", "tzcnt") and len(ops) == 2 and isinstance(ops[1], RegOp):
            spec = {
                "bsf": (b"", 0xBC),
                "bsr": (b"", 0xBD),
                "popcnt": (b"\xF3", 0xB8),
                "tzcnt": (b"\xF3", 0xBC),
                "lzcnt": (b"\xF3", 0xBD),
            }[base_m]
            mpfx, op2 = spec
            seg_p, modrm_b, rspec = self._encode_modrm_rm(ops[1].num, ops[0], sec_name, cur_offset, strict)
            hdr = bytes(pfx_bytes) + seg_p + sz_pfx + mpfx + bytes([0x0F, op2])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 27. Bit Test (`bt`, `bts`, `btr`, `btc`)
        if base_m in BIT_TEST_OPS and len(ops) == 2:
            reg_op2, imm_digit = BIT_TEST_OPS[base_m]
            src, dst = ops[0], ops[1]
            if isinstance(src, ImmOp):
                rv = self._eval(src.expr, strict)
                seg_p, modrm_b, rspec = self._encode_modrm_rm(imm_digit, dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + b"\x0F\xBA"
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b + _pack_imm(rv.const, 1), reloc
            if isinstance(src, RegOp):
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = bytes(pfx_bytes) + seg_p + sz_pfx + bytes([0x0F, reg_op2])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc

        raise EncodeError(f"Line {insn.line_no}: Unsupported IA-32 instruction or operand combination `{format_instruction_att(insn)}`")

    def _try_encode_fpu_reg(self, m: str, ops: List[Operand], line_no: int) -> Optional[bytes]:
        """Encode x87 FPU register-stack instructions (`%st(i)`)."""
        if len(ops) == 1 and isinstance(ops[0], RegOp) and ops[0].cls == "ST":
            i = ops[0].num
            tbl1 = {
                "fld": bytes([0xD9, 0xC0 + i]),
                "fxch": bytes([0xD9, 0xC8 + i]),
                "fst": bytes([0xDD, 0xD0 + i]),
                "fstp": bytes([0xDD, 0xD8 + i]),
                "ffree": bytes([0xDD, 0xC0 + i]),
                "fcom": bytes([0xD8, 0xD0 + i]),
                "fcomp": bytes([0xD8, 0xD8 + i]),
                "fucom": bytes([0xDD, 0xE0 + i]),
                "fucomp": bytes([0xDD, 0xE8 + i]),
            }
            if m in tbl1:
                return tbl1[m]

        if len(ops) == 0:
            # Default no-arg pop forms (`faddp` == `faddp %st, %st(1)`)
            # Note GNU `as` historic AT&T quirk for non-commutative `fsubp`/`fdivp`,
            # handled consistently with GNU `as` 32-bit defaults:
            tbl0 = {
                "faddp": b"\xDE\xC1",
                "fmulp": b"\xDE\xC9",
                "fsubp": b"\xDE\xE1",
                "fsubrp": b"\xDE\xE9",
                "fdivp": b"\xDE\xF1",
                "fdivrp": b"\xDE\xF9",
                "fcom": b"\xD8\xD1",
                "fcomp": b"\xD8\xD9",
                "fucom": b"\xDD\xE1",
                "fucomp": b"\xDD\xE9",
            }
            if m in tbl0:
                return tbl0[m]

        if len(ops) == 2 and isinstance(ops[0], RegOp) and isinstance(ops[1], RegOp) and ops[0].cls == "ST" and ops[1].cls == "ST":
            src_i, dst_i = ops[0].num, ops[1].num
            # fcomi / fcomip / fucomi / fucomip %st(i), %st
            if dst_i == 0 and m in ("fcomi", "fcomip", "fucomi", "fucomip"):
                fci = {
                    "fcomi": bytes([0xDB, 0xF0 + src_i]),
                    "fcomip": bytes([0xDF, 0xF0 + src_i]),
                    "fucomi": bytes([0xDB, 0xE8 + src_i]),
                    "fucomip": bytes([0xDF, 0xE8 + src_i]),
                }
                return fci[m]
            # Pop forms: `op %st, %st(i)` (src=0, dst=i)
            if src_i == 0 and m in ("faddp", "fmulp", "fsubp", "fsubrp", "fdivp", "fdivrp"):
                pop_map = {
                    "faddp": 0xC0,
                    "fmulp": 0xC8,
                    "fsubp": 0xE0,   # GAS AT&T encoding
                    "fsubrp": 0xE8,
                    "fdivp": 0xF0,   # GAS AT&T encoding
                    "fdivrp": 0xF8,
                }
                return bytes([0xDE, pop_map[m] + dst_i])
            # Non-pop forms: `op %st(i), %st` (dst=0 -> D8) or `op %st, %st(i)` (src=0 -> DC)
            if dst_i == 0 and m in ("fadd", "fmul", "fsub", "fsubr", "fdiv", "fdivr"):
                d8_map = {"fadd": 0xC0, "fmul": 0xC8, "fsub": 0xE0, "fsubr": 0xE8, "fdiv": 0xF0, "fdivr": 0xF8}
                return bytes([0xD8, d8_map[m] + src_i])
            if src_i == 0 and m in ("fadd", "fmul", "fsub", "fsubr", "fdiv", "fdivr"):
                dc_map = {"fadd": 0xC0, "fmul": 0xC8, "fsub": 0xE0, "fsubr": 0xE8, "fdiv": 0xF0, "fdivr": 0xF8}
                return bytes([0xDC, dc_map[m] + dst_i])
        return None

    def _layout_pass(self, strict: bool) -> Tuple[Dict[str, EncodedSection], List[Relocation], List[EncodedInsnLog]]:
        """Run one full layout/encoding pass over all sections."""
        enc_sections: Dict[str, EncodedSection] = {}
        relocs: List[Relocation] = []
        logs: List[EncodedInsnLog] = []
        new_sym_pos: Dict[str, Tuple[str, int]] = {}
        new_item_off: Dict[Tuple[str, int], int] = {}

        for sec in self.module.sections:
            esec = EncodedSection(name=sec.name, flags=sec.flags, nobits=sec.nobits)
            if sec.name == ".text":
                esec.align = 4
            elif sec.name in (".data", ".bss", ".rodata"):
                esec.align = 4
            cur_off = 0

            for idx, item in enumerate(sec.items):
                new_item_off[(sec.name, idx)] = cur_off
                # Make latest offset immediately visible for forward `.equ` with `.`
                self.item_offsets[(sec.name, idx)] = cur_off

                if isinstance(item, LabelDef):
                    new_sym_pos[item.name] = (sec.name, cur_off)
                    self.sym_positions[item.name] = (sec.name, cur_off)
                    continue

                if isinstance(item, DataDirective):
                    k = item.kind
                    if k in ("byte", "word", "long", "quad"):
                        elem_sz = {"byte": 1, "word": 2, "long": 4, "quad": 8}[k]
                        for val_expr in item.values:
                            assert isinstance(val_expr, Expr)
                            rv = self._eval(val_expr, strict)
                            if rv.pos_sym and strict:
                                if elem_sz != 4:
                                    raise EncodeError(f"Line {item.line_no}: Symbol relocation requires `.long` (32-bit)")
                                relocs.append(Relocation(sec.name, cur_off, rv.pos_sym, "R_386_32", rv.const))
                            if not sec.nobits:
                                esec.data.extend(_pack_imm(rv.const, elem_sz))
                            cur_off += elem_sz
                    elif k in ("float", "double"):
                        fmt = "<f" if k == "float" else "<d"
                        elem_sz = 4 if k == "float" else 8
                        for fstr in item.values:
                            fval = float(str(fstr))
                            if not sec.nobits:
                                esec.data.extend(struct.pack(fmt, fval))
                            cur_off += elem_sz
                    elif k in ("ascii", "asciz"):
                        for b_val in item.values:
                            assert isinstance(b_val, bytes)
                            payload = b_val + (b"\x00" if k == "asciz" else b"")
                            if not sec.nobits:
                                esec.data.extend(payload)
                            cur_off += len(payload)
                    elif k == "space":
                        sz_expr = item.values[0]
                        fill_b = int(item.values[1]) if item.values[1] is not None else 0  # type: ignore[arg-type]
                        assert isinstance(sz_expr, Expr)
                        sz_val = self._eval(sz_expr, strict).const
                        if sz_val < 0:
                            raise EncodeError(f"Line {item.line_no}: Negative `.space` size {sz_val}")
                        if not sec.nobits:
                            esec.data.extend(bytes([fill_b & 0xFF]) * sz_val)
                        cur_off += sz_val
                    elif k in ("balign", "p2align"):
                        al_expr = item.values[0]
                        fill_opt = item.values[1]
                        assert isinstance(al_expr, Expr)
                        raw_al = self._eval(al_expr, strict).const
                        align_bytes = (1 << raw_al) if k == "p2align" else raw_al
                        if align_bytes > 1:
                            esec.align = max(esec.align, align_bytes)
                            rem = cur_off % align_bytes
                            pad = (align_bytes - rem) if rem else 0
                            if pad and not sec.nobits:
                                pad_byte = int(fill_opt) if fill_opt is not None else (0x90 if "x" in sec.flags else 0x00)
                                esec.data.extend(bytes([pad_byte & 0xFF]) * pad)
                            cur_off += pad
                    continue

                if isinstance(item, Instruction):
                    self._extra_insn_relocs: List[Relocation] = []
                    raw_b, reloc = self.encode_instruction(item, sec.name, idx, cur_off, strict)
                    if not sec.nobits:
                        esec.data.extend(raw_b)
                    insn_relocs: List[Relocation] = []
                    if reloc is not None:
                        insn_relocs.append(reloc)
                    if self._extra_insn_relocs:
                        insn_relocs.extend(self._extra_insn_relocs)
                    relocs.extend(insn_relocs)
                    if strict:
                        logs.append(
                            EncodedInsnLog(
                                section=sec.name,
                                offset=cur_off,
                                raw_bytes=raw_b,
                                text=format_instruction_att(item),
                                relocs=insn_relocs,
                            )
                        )
                    cur_off += len(raw_b)

            new_item_off[(sec.name, len(sec.items))] = cur_off
            self.item_offsets[(sec.name, len(sec.items))] = cur_off
            if sec.nobits:
                esec.bss_size = cur_off
            enc_sections[sec.name] = esec

        self.sym_positions = new_sym_pos
        self.item_offsets = new_item_off
        return enc_sections, relocs, logs

    def encode(self) -> EncodedModule:
        """Execute multi-pass layout + iterative branch relaxation and return `EncodedModule`."""
        # Pass 1: discover all symbol positions (optimistic short branches)
        self._layout_pass(strict=False)

        # Iterative relaxation loop: widen any local rel8 branch whose displacement exceeds [-128, 127]
        for _ in range(32):
            self._layout_pass(strict=False)
            widened_any = False
            for sec in self.module.sections:
                for idx, item in enumerate(sec.items):
                    if not isinstance(item, Instruction) or (sec.name, idx) in self.wide_jumps:
                        continue
                    m = item.mnemonic.lower()
                    is_jmp = m in ("jmp", "jmpl") and not item.indirect
                    is_jcc = m.startswith("j") and m[1:] in COND_CODES
                    if not (is_jmp or is_jcc):
                        continue
                    if not item.operands or not isinstance(item.operands[0], MemOp):
                        continue
                    rv = self._eval(item.operands[0].disp, strict=False)
                    target_off = self._is_same_section_local_target(rv.pos_sym, sec.name)
                    meta = self.module.sym_meta.get(rv.pos_sym or "")
                    is_weak = meta is not None and meta.binding == "weak"
                    if target_off is None or is_weak:
                        self.wide_jumps.add((sec.name, idx))
                        widened_any = True
                        continue
                    cur_off = self.item_offsets[(sec.name, idx)]
                    insn_len = len(item.prefixes) + 2
                    rel = (target_off + rv.const) - (cur_off + insn_len)
                    if not _fits_s8(rel):
                        self.wide_jumps.add((sec.name, idx))
                        widened_any = True
            if not widened_any:
                break

        # Final strict pass: emit exact bytes, relocations, and disassembly logs
        enc_sections, relocs, logs = self._layout_pass(strict=True)

        # Collect full symbol table (defined symbols + undefined external symbols referenced by relocs)
        symbols: Dict[str, Tuple[Optional[str], int]] = {}
        sym_bindings: Dict[str, str] = {}
        sym_vis: Dict[str, str] = {}
        sym_types: Dict[str, str] = {}

        for sname, (ssec, soff) in self.sym_positions.items():
            symbols[sname] = (ssec, soff)
            meta = self.module.sym_meta.get(sname)
            sym_bindings[sname] = meta.binding if meta else "local"
            sym_vis[sname] = meta.visibility if meta else "default"
            sym_types[sname] = meta.sym_type if meta else "notype"

        for rel in relocs:
            if rel.symbol and rel.symbol not in symbols:
                symbols[rel.symbol] = (None, 0)
                meta = self.module.sym_meta.get(rel.symbol)
                sym_bindings[rel.symbol] = meta.binding if (meta and meta.binding != "local") else "global"
                sym_vis[rel.symbol] = meta.visibility if meta else "default"
                sym_types[rel.symbol] = meta.sym_type if meta else "notype"

        # Also include any `.globl` symbol declared even if external
        for sname, meta in self.module.sym_meta.items():
            if sname in self.equ_map:
                continue
            if sname not in symbols and meta.binding in ("global", "weak"):
                symbols[sname] = (None, 0)
                sym_bindings[sname] = meta.binding
                sym_vis[sname] = meta.visibility
                sym_types[sname] = meta.sym_type

        return EncodedModule(
            sections=enc_sections,
            section_order=[s.name for s in self.module.sections],
            symbols=symbols,
            sym_bindings=sym_bindings,
            sym_visibilities=sym_vis,
            sym_types=sym_types,
            relocations=relocs,
            insn_logs=logs,
        )


def assemble_att_to_x86(source: str) -> EncodedModule:
    """Convenience entry point: parse AT&T assembly string and encode to IA-32 machine code."""
    from .parser import parse_att_assembly
    mod = parse_att_assembly(source)
    return X86Encoder(mod).encode()
