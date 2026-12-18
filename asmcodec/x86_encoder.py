"""Standard IA-32 (x86 32-bit) Multi-Pass Machine Code Encoder with Branch Relaxation."""

from __future__ import annotations
from dataclasses import dataclass, field
import math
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
    MMX_PACKED_OPS,
    MOV_EXT_OPS,
    PREFIX_BYTES,
    REL8_ONLY_BRANCHES,
    SEG_PREFIX_BYTES,
    SHIFT_OPS,
    SSE_BINARY_OPS,
    SSE_CMP_IMM_OPS,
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
    entsize: int = 0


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
    sym_sizes: Dict[str, int] = field(default_factory=dict)
    sym_absolute: Set[str] = field(default_factory=set)
    sym_common: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    equ_symbols: Dict[str, int] = field(default_factory=dict)


def _fits_s8(val: int) -> bool:
    return -128 <= val <= 127


def _reloc_type_for_size(size: int) -> str:
    """ELF i386 relocation type matching an immediate/data field width."""
    if size == 1:
        return "R_386_8"
    if size == 2:
        return "R_386_16"
    if size == 4:
        return "R_386_32"
    raise EncodeError(f"Unsupported relocatable immediate width {size}")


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


def _parse_float_literal(text: str) -> float:
    """Parse GAS float operands (GAS ignores a `0x` prefix and reads decimal)."""
    s = text.strip()
    sign = ""
    body = s
    if body[:1] in ("+", "-"):
        sign, body = body[0], body[1:]
    if body.lower().startswith("0x"):
        body = body[2:]
        if body.isdigit():
            return float(int(sign + body, 10))
    if body.isdigit():
        return float(int(sign + body, 10))
    return float(s)


def _pack_float_literal(fmt: str, text: str) -> bytes:
    """Parse a GAS float literal and pack it using GAS's IEEE-754 conventions.

    GNU as encodes `nan` with all mantissa bits set (0x7fff_ffff / 0x7fff_ffff_ffff_ffff)
    rather than Python's canonical quiet-NaN payload, and saturates overflowing finite
    literals to signed infinity.
    """
    fval = _parse_float_literal(text)
    if math.isnan(fval):
        neg = math.copysign(1.0, fval) < 0
        if fmt == "<f":
            return struct.pack("<I", 0xFFFFFFFF if neg else 0x7FFFFFFF)
        return struct.pack("<Q", 0xFFFFFFFFFFFFFFFF if neg else 0x7FFFFFFFFFFFFFFF)
    try:
        return struct.pack(fmt, fval)
    except OverflowError:
        return struct.pack(fmt, math.copysign(math.inf, fval))


def _default_common_align(size: int, cap: int) -> int:
    """GAS default alignment: next power of two, capped per `.comm`/`.lcomm`."""
    if size <= 1:
        return 1
    align = 1
    while align < size and align < cap:
        align <<= 1
    return align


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
        # `.set`/`.equ` symbols are source-order versioned: a reference uses the
        # latest definition before it, or the first definition after it.
        self.equ_map: Dict[str, List[EquDef]] = {}
        for eq in sorted(module.equs, key=lambda e: e.order):
            self.equ_map.setdefault(eq.name, []).append(eq)
        # A real label with the same name wins over an earlier `.set` definition.
        label_names = {
            item.name
            for sec in module.sections
            for item in sec.items
            if isinstance(item, LabelDef)
        }
        for name in label_names:
            self.equ_map.pop(name, None)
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
        # Materialize the location counter `.` as `<section> + offset` so standalone
        # uses produce a normal ELF section-symbol relocation (e.g. `.long .`).
        if rv.pos_sym and rv.pos_sym.startswith("@dot:"):
            _, dot_sec, idx_s = rv.pos_sym.split(":", 2)
            off = self.item_offsets.get((dot_sec, int(idx_s)))
            if off is not None:
                rv = RelocValue(rv.const + off, dot_sec, rv.neg_sym)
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
        if sym == sec_name:
            return 0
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
            if m == "pause" and insn.prefixes:
                raise EncodeError(f"Line {insn.line_no}: `pause` cannot have instruction prefixes")
            fixed = ZERO_OP_INSNS[m]
            if fixed.startswith(b"\x66"):
                return b"\x66" + bytes(pfx_bytes) + fixed[1:], None
            return bytes(pfx_bytes) + fixed, None

        # 1b. Explicit-width multi-byte NOPs (`0F 1F /0`)
        if m in ("nopw", "nopl") and len(ops) == 1:
            op_pfx = b"\x66" if m == "nopw" else b""
            seg_p, modrm_b, rspec = self._encode_modrm_rm(0, ops[0], sec_name, cur_offset, strict)
            hdr = seg_p + op_pfx + bytes(pfx_bytes) + b"\x0F\x1F"
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 1c. Double-word compare-and-exchange (`0F C7 /1` on m64)
        if m == "cmpxchg8b" and len(ops) == 1 and isinstance(ops[0], MemOp):
            seg_p, modrm_b, rspec = self._encode_modrm_rm(1, ops[0], sec_name, cur_offset, strict)
            hdr = seg_p + bytes(pfx_bytes) + b"\x0F\xC7"
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 2. `ret $imm16` / `enter $imm16, $imm8` / `int $imm8`
        if m in ("ret", "retl", "retw", "lret", "lretl", "lretw") and len(ops) == 1 and isinstance(ops[0], ImmOp):
            rv = self._eval(ops[0].expr, strict)
            op_pfx = b"\x66" if m in ("retw", "lretw") else b""
            opcode = b"\xCA" if m.startswith("lret") else b"\xC2"
            hdr = op_pfx + bytes(pfx_bytes) + opcode
            reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_16", rv.const) if rv.pos_sym else None
            return hdr + _pack_imm(rv.const, 2), reloc

        if m == "enter" and len(ops) == 2 and isinstance(ops[0], ImmOp) and isinstance(ops[1], ImmOp):
            rv0 = self._eval(ops[0].expr, strict)
            rv1 = self._eval(ops[1].expr, strict)
            hdr = bytes(pfx_bytes) + b"\xC8"
            extra_relocs: List[Relocation] = []
            if rv0.pos_sym:
                extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr), rv0.pos_sym, "R_386_16", rv0.const))
            if rv1.pos_sym:
                extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + 2, rv1.pos_sym, "R_386_8", rv1.const))
            self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
            return hdr + _pack_imm(rv0.const, 2) + _pack_imm(rv1.const, 1), (extra_relocs[0] if extra_relocs else None)

        if m == "int" and len(ops) == 1 and isinstance(ops[0], ImmOp):
            rv = self._eval(ops[0].expr, strict)
            hdr = bytes(pfx_bytes) + b"\xCD"
            reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_8", rv.const) if rv.pos_sym else None
            return hdr + _pack_imm(rv.const, 1), reloc

        # 3. Fixed rel8 branches: `loop`, `loope`, `loopne`, `jecxz`, `jcxz`
        if m in REL8_ONLY_BRANCHES or m == "jcxz":
            if len(ops) != 1 or not isinstance(ops[0], MemOp):
                raise EncodeError(f"Line {insn.line_no}: `{m}` expects branch label")
            addr_pfx = b"\x67" if m == "jcxz" else b""
            opcode = 0xE3 if m == "jcxz" else REL8_ONLY_BRANCHES[m]
            rv = self._eval(ops[0].disp, strict)
            insn_len = len(pfx_bytes) + len(addr_pfx) + 2
            target_off = self._is_same_section_local_target(rv.pos_sym, sec_name)
            hdr = addr_pfx + bytes(pfx_bytes) + bytes([opcode])
            if strict:
                if target_off is None and rv.pos_sym:
                    addend = rv.const - 1
                    reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_PC8", addend)
                    return hdr + _pack_imm(addend, 1), reloc
                if target_off is None:
                    raise EncodeError(f"Line {insn.line_no}: `{m}` target `{rv.pos_sym}` must be in `{sec_name}`")
                rel = (target_off + rv.const) - (cur_offset + insn_len)
                if not _fits_s8(rel):
                    raise EncodeError(f"Line {insn.line_no}: `{m}` target out of 8-bit range ({rel})")
            else:
                rel = 0
            return hdr + _pack_imm(rel, 1), None

        # 3b. Far transfers: `ljmp/lcall $selector, $offset` and far indirect memory.
        if m in ("ljmp", "ljmpl", "ljmpw", "lcall", "lcalll", "lcallw"):
            is_call = m.startswith("lcall")
            is_word = m.endswith("w")
            op_sz_pfx = b"\x66" if is_word else b""
            if len(ops) == 2 and isinstance(ops[0], ImmOp) and isinstance(ops[1], ImmOp):
                seg_rv = self._eval(ops[0].expr, strict)
                off_rv = self._eval(ops[1].expr, strict)
                off_size = 2 if is_word else 4
                hdr = op_sz_pfx + bytes(pfx_bytes) + (b"\x9A" if is_call else b"\xEA")
                body = hdr + _pack_imm(off_rv.const, off_size) + _pack_imm(seg_rv.const, 2)
                extra_relocs: List[Relocation] = []
                if off_rv.pos_sym:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr), off_rv.pos_sym, _reloc_type_for_size(off_size), off_rv.const))
                if seg_rv.pos_sym:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + off_size, seg_rv.pos_sym, "R_386_16", seg_rv.const))
                self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
                return body, (extra_relocs[0] if extra_relocs else None)
            if len(ops) == 1 and isinstance(ops[0], MemOp):
                digit = 3 if is_call else 5
                seg_p, modrm_b, rspec = self._encode_modrm_rm(digit, ops[0], sec_name, cur_offset, strict)
                hdr = seg_p + op_sz_pfx + bytes(pfx_bytes) + b"\xFF"
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            raise EncodeError(f"Line {insn.line_no}: Invalid operands for `{m}`")

        # 4. `call` and `jmp` (direct & indirect `*`)
        if m in ("call", "calll", "jmp", "jmpl"):
            is_call = m.startswith("call")
            if len(ops) != 1:
                raise EncodeError(f"Line {insn.line_no}: `{m}` expects 1 operand")
            if insn.indirect:
                digit = 2 if is_call else 4
                seg_p, modrm_b, rspec = self._encode_modrm_rm(digit, ops[0], sec_name, cur_offset, strict)
                res = seg_p + bytes(pfx_bytes) + b"\xFF" + modrm_b
                reloc = None
                if rspec is not None:
                    roff, sym, rtype, add = rspec
                    reloc = Relocation(sec_name, cur_offset + len(pfx_bytes) + len(seg_p) + 1 + roff, sym, rtype, add)
                return res, reloc

            if m == "jmpl":
                raise EncodeError(f"Line {insn.line_no}: invalid instruction suffix for direct `jmpl`")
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
            if isinstance(ops[0], RegOp) and (ops[0].cls != "R8" or ops[0].size != 1):
                raise EncodeError(f"Line {insn.line_no}: `{m}` requires an 8-bit register or memory operand")
            seg_p, modrm_b, rspec = self._encode_modrm_rm(0, ops[0], sec_name, cur_offset, strict)
            hdr = seg_p + bytes(pfx_bytes) + bytes([0x0F, 0x90 + cc])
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
                cmov_sz = 2 if sz_pfx else 4
                if ops[1].cls not in ("R16", "R32") or ops[1].size != cmov_sz:
                    raise EncodeError(f"Line {insn.line_no}: `{m}` destination size mismatch")
                if isinstance(ops[0], RegOp) and (ops[0].cls not in ("R16", "R32") or ops[0].size != cmov_sz):
                    raise EncodeError(f"Line {insn.line_no}: `{m}` source size mismatch")
                seg_p, modrm_b, rspec = self._encode_modrm_rm(ops[1].num, ops[0], sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([0x0F, 0x40 + cc])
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
                hdr = seg_p + mpfx + bytes(pfx_bytes) + bytes([0x0F, load_op2])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(src, RegOp) and src.cls == "XMM":
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = seg_p + mpfx + bytes(pfx_bytes) + bytes([0x0F, store_op2])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            raise EncodeError(f"Line {insn.line_no}: Invalid operands for `{m}`")

        # 9. `movd` / `movq`
        if m == "movd" and len(ops) == 2:
            src, dst = ops[0], ops[1]
            if isinstance(dst, RegOp) and dst.cls in ("XMM", "MMX"):
                mpfx = b"\x66" if dst.cls == "XMM" else b""
                seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
                hdr = seg_p + mpfx + bytes(pfx_bytes) + b"\x0F\x6E"
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(src, RegOp) and src.cls in ("XMM", "MMX"):
                mpfx = b"\x66" if src.cls == "XMM" else b""
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = seg_p + mpfx + bytes(pfx_bytes) + b"\x0F\x7E"
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            raise EncodeError(f"Line {insn.line_no}: Invalid operands for `movd`")

        if m == "movq" and len(ops) == 2:
            src, dst = ops[0], ops[1]
            if isinstance(dst, RegOp) and dst.cls == "XMM":
                if isinstance(src, RegOp) and src.cls != "XMM":
                    raise EncodeError(f"Line {insn.line_no}: `movq` cannot mix XMM and {src.cls} operands")
                if not isinstance(src, (RegOp, MemOp)):
                    raise EncodeError(f"Line {insn.line_no}: Invalid source for `movq`")
                seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
                hdr = seg_p + b"\xF3\x0F\x7E" + bytes(pfx_bytes)
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(src, RegOp) and src.cls == "XMM":
                if isinstance(dst, RegOp) and dst.cls != "XMM":
                    raise EncodeError(f"Line {insn.line_no}: `movq` cannot mix XMM and {dst.cls} operands")
                if not isinstance(dst, (RegOp, MemOp)):
                    raise EncodeError(f"Line {insn.line_no}: Invalid destination for `movq`")
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = seg_p + b"\x66\x0F\xD6" + bytes(pfx_bytes)
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(dst, RegOp) and dst.cls == "MMX":
                if isinstance(src, RegOp) and src.cls != "MMX":
                    raise EncodeError(f"Line {insn.line_no}: `movq` cannot mix MMX and {src.cls} operands")
                if not isinstance(src, (RegOp, MemOp)):
                    raise EncodeError(f"Line {insn.line_no}: Invalid source for `movq`")
                seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
                hdr = seg_p + bytes(pfx_bytes) + b"\x0F\x6F"
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(src, RegOp) and src.cls == "MMX":
                if not isinstance(dst, MemOp):
                    raise EncodeError(f"Line {insn.line_no}: Invalid destination for `movq`")
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = seg_p + bytes(pfx_bytes) + b"\x0F\x7F"
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            raise EncodeError(f"Line {insn.line_no}: Invalid operands for `movq`")

        # 9b. SSE/SSE2 Compare with immediate predicate (`cmp{ps,pd,ss,sd} $imm8, src, dst`)
        if m in SSE_CMP_IMM_OPS and len(ops) == 3:
            if not isinstance(ops[0], ImmOp) or not isinstance(ops[2], RegOp):
                raise EncodeError(f"Line {insn.line_no}: `{m}` expects `$imm8, xmm_or_mem, xmm`")
            src, dst = ops[1], ops[2]
            if dst.cls != "XMM":
                raise EncodeError(f"Line {insn.line_no}: `{m}` destination must be an XMM register")
            if isinstance(src, RegOp) and src.cls != "XMM":
                raise EncodeError(f"Line {insn.line_no}: `{m}` source register must be XMM")
            if not isinstance(src, (RegOp, MemOp)):
                raise EncodeError(f"Line {insn.line_no}: invalid source for `{m}`")
            rv = self._eval(ops[0].expr, strict)
            seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
            hdr = seg_p + SSE_CMP_IMM_OPS[m] + bytes(pfx_bytes) + b"\x0F\xC2"
            body = hdr + modrm_b
            extra_relocs: List[Relocation] = []
            if rspec is not None:
                extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]))
            if rv.pos_sym:
                extra_relocs.append(Relocation(sec_name, cur_offset + len(body), rv.pos_sym, "R_386_8", rv.const))
            self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
            return body + _pack_imm(rv.const, 1), (extra_relocs[0] if extra_relocs else None)

        # 10. SSE / SSE2 Binary & Conversion Ops (`addss`, `cvtss2sd`, `ucomisd`, etc.)
        if m in SSE_BINARY_OPS and len(ops) == 2:
            mpfx, op2 = SSE_BINARY_OPS[m]
            src, dst = ops[0], ops[1]
            if not isinstance(dst, RegOp):
                raise EncodeError(f"Line {insn.line_no}: `{m}` destination must be a register")
            cvt_to_xmm = m in {"cvtsi2ss", "cvtsi2ssl", "cvtsi2sd", "cvtsi2sdl"}
            cvt_to_gp = m in {
                "cvtss2si", "cvtss2sil", "cvttss2si", "cvttss2sil",
                "cvtsd2si", "cvtsd2sil", "cvttsd2si", "cvttsd2sil",
            }
            if m in MMX_PACKED_OPS and dst.cls == "MMX":
                if isinstance(src, RegOp) and src.cls != "MMX":
                    raise EncodeError(f"Line {insn.line_no}: `{m}` cannot mix MMX and {src.cls} operands")
                if not isinstance(src, (RegOp, MemOp)):
                    raise EncodeError(f"Line {insn.line_no}: invalid source for `{m}`")
                mpfx = b""
            elif cvt_to_xmm:
                if dst.cls != "XMM":
                    raise EncodeError(f"Line {insn.line_no}: `{m}` destination must be XMM")
                if isinstance(src, RegOp) and src.cls not in ("R32",):
                    raise EncodeError(f"Line {insn.line_no}: `{m}` source must be r/m32")
                if not isinstance(src, (RegOp, MemOp)):
                    raise EncodeError(f"Line {insn.line_no}: invalid source for `{m}`")
            elif cvt_to_gp:
                if dst.cls != "R32":
                    raise EncodeError(f"Line {insn.line_no}: `{m}` destination must be r32")
                if isinstance(src, RegOp) and src.cls != "XMM":
                    raise EncodeError(f"Line {insn.line_no}: `{m}` source must be XMM or memory")
                if not isinstance(src, (RegOp, MemOp)):
                    raise EncodeError(f"Line {insn.line_no}: invalid source for `{m}`")
            else:
                if dst.cls not in ("XMM", "MMX"):
                    raise EncodeError(f"Line {insn.line_no}: `{m}` destination must be XMM or MMX")
                expected_src = dst.cls
                if isinstance(src, RegOp) and src.cls != expected_src:
                    raise EncodeError(f"Line {insn.line_no}: `{m}` cannot mix {dst.cls} and {src.cls} operands")
                if not isinstance(src, (RegOp, MemOp)):
                    raise EncodeError(f"Line {insn.line_no}: invalid source for `{m}`")
            seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
            hdr = seg_p + mpfx + bytes(pfx_bytes) + bytes([0x0F, op2])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 11. x87 FPU Memory & Register Operations
        if m in ("fnstsw", "fstsw"):
            wait_pfx = b"\x9B" if m == "fstsw" else b""
            if len(ops) == 0:
                return wait_pfx + bytes(pfx_bytes) + b"\xDF\xE0", None
            if len(ops) == 1 and isinstance(ops[0], RegOp) and ops[0].name == "ax":
                return wait_pfx + bytes(pfx_bytes) + b"\xDF\xE0", None

        if m in FPU_MEM_OPS and len(ops) == 1 and isinstance(ops[0], MemOp):
            esc, digit = FPU_MEM_OPS[m]
            wait_pfx = b"\x9B" if m in ("fstsw", "fstcw") else b""
            seg_p, modrm_b, rspec = self._encode_modrm_rm(digit, ops[0], sec_name, cur_offset, strict)
            hdr = wait_pfx + seg_p + bytes(pfx_bytes) + bytes([esc])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        if m.startswith("f"):
            fpu_reg_bytes = self._try_encode_fpu_reg(m, ops, insn.line_no)
            if fpu_reg_bytes is not None:
                return bytes(pfx_bytes) + fpu_reg_bytes, None

        # 12. Zero/Sign-Extending Moves (`movzbl`, `movzwl`, `movsbl`, etc.)
        if m in MOV_EXT_OPS:
            op2, dst_sz, src_sz = MOV_EXT_OPS[m]
            if len(ops) != 2 or not isinstance(ops[1], RegOp):
                raise EncodeError(f"Line {insn.line_no}: `{m}` expects `r/m, reg`")
            if ops[1].cls not in ("R16", "R32") or ops[1].size != dst_sz:
                raise EncodeError(f"Line {insn.line_no}: `{m}` destination register width mismatch")
            if isinstance(ops[0], RegOp) and (ops[0].cls not in ("R8", "R16", "R32") or ops[0].size != src_sz):
                raise EncodeError(f"Line {insn.line_no}: `{m}` source register width mismatch")
            sz_pfx = b"\x66" if dst_sz == 2 else b""
            seg_p, modrm_b, rspec = self._encode_modrm_rm(ops[1].num, ops[0], sec_name, cur_offset, strict)
            hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([0x0F, op2])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # Split general mnemonic into `(base, size_bytes)`
        op_sizes = [o.size for o in ops if isinstance(o, RegOp) and o.cls in ("R8", "R16", "R32")]
        if base_hint_for_shift := (m in SHIFT_OPS or m in ("shld", "shrd")):
            # `%cl` is the fixed 8-bit shift count operand, not the data width selector.
            op_sizes = [
                o.size for o in ops
                if isinstance(o, RegOp) and o.cls in ("R8", "R16", "R32")
                and not (o.cls == "R8" and o.name == "cl")
            ]
        del base_hint_for_shift
        base_m, sz = split_base_and_size(m, op_sizes)
        sz_pfx = b"\x66" if sz == 2 else b""

        def _check_gp_size(op: Operand, required: int) -> None:
            if isinstance(op, RegOp) and op.cls in ("R8", "R16", "R32") and op.size != required:
                raise EncodeError(
                    f"Line {insn.line_no}: `{m}` operand %{op.name} has size {op.size}, expected {required}"
                )

        # Validate explicit/inferred data-width operands for general instructions.
        if base_m in (
            "mov", "lea", "inc", "dec", "not", "neg", "mul", "div", "idiv", "imul",
            "test", "xchg", "xadd", "cmpxchg", "bsf", "bsr", "popcnt", "lzcnt", "tzcnt",
            "push", "pop", "bswap",
        ) or base_m in ALU_OPS:
            for _op in ops:
                _check_gp_size(_op, sz)
        elif base_m in SHIFT_OPS:
            _check_gp_size(ops[-1], sz)
        elif base_m in ("shld", "shrd"):
            for _op in ops[1:]:
                _check_gp_size(_op, sz)
        elif base_m in BIT_TEST_OPS:
            for _op in ops:
                _check_gp_size(_op, sz)

        # 13. `push` / `pop`
        if base_m == "push" and len(ops) == 1:
            op = ops[0]
            if isinstance(op, RegOp):
                if op.cls == "SEG":
                    seg_push = {"es": b"\x06", "cs": b"\x0E", "ss": b"\x16", "ds": b"\x1E", "fs": b"\x0F\xA0", "gs": b"\x0F\xA8"}
                    return sz_pfx + bytes(pfx_bytes) + seg_push[op.name], None
                if op.cls not in ("R16", "R32"):
                    raise EncodeError(f"Line {insn.line_no}: `{m}` expects a general-purpose register")
                return sz_pfx + bytes(pfx_bytes) + bytes([0x50 + op.num]), None
            if isinstance(op, ImmOp):
                rv = self._eval(op.expr, strict)
                if rv.is_const and _fits_s8(rv.const):
                    return sz_pfx + bytes(pfx_bytes) + b"\x6A" + _pack_imm(rv.const, 1), None
                imm_sz = 2 if sz == 2 else 4
                hdr = sz_pfx + bytes(pfx_bytes) + b"\x68"
                reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, _reloc_type_for_size(imm_sz), rv.const) if rv.pos_sym else None
                return hdr + _pack_imm(rv.const, imm_sz), reloc
            seg_p, modrm_b, rspec = self._encode_modrm_rm(6, op, sec_name, cur_offset, strict)
            hdr = seg_p + sz_pfx + bytes(pfx_bytes) + b"\xFF"
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        if base_m == "pop" and len(ops) == 1:
            op = ops[0]
            if isinstance(op, RegOp):
                if op.cls == "SEG":
                    seg_pop = {"es": b"\x07", "ss": b"\x17", "ds": b"\x1F", "fs": b"\x0F\xA1", "gs": b"\x0F\xA9"}
                    if op.name not in seg_pop:
                        raise EncodeError(f"Line {insn.line_no}: `{m}` cannot pop segment register `%{op.name}`")
                    return sz_pfx + bytes(pfx_bytes) + seg_pop[op.name], None
                if op.cls not in ("R16", "R32"):
                    raise EncodeError(f"Line {insn.line_no}: `{m}` expects a general-purpose register")
                return sz_pfx + bytes(pfx_bytes) + bytes([0x58 + op.num]), None
            seg_p, modrm_b, rspec = self._encode_modrm_rm(0, op, sec_name, cur_offset, strict)
            hdr = seg_p + sz_pfx + bytes(pfx_bytes) + b"\x8F"
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 14. `lea`
        if base_m == "lea" and len(ops) == 2 and isinstance(ops[0], MemOp) and isinstance(ops[1], RegOp):
            seg_p, modrm_b, rspec = self._encode_modrm_rm(ops[1].num, ops[0], sec_name, cur_offset, strict)
            hdr = seg_p + sz_pfx + bytes(pfx_bytes) + b"\x8D"
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 15. `inc` / `dec`
        if base_m in ("inc", "dec") and len(ops) == 1:
            is_dec = base_m == "dec"
            op = ops[0]
            if isinstance(op, RegOp) and sz in (2, 4):
                return sz_pfx + bytes(pfx_bytes) + bytes([(0x48 if is_dec else 0x40) + op.num]), None
            opc = 0xFE if sz == 1 else 0xFF
            seg_p, modrm_b, rspec = self._encode_modrm_rm(1 if is_dec else 0, op, sec_name, cur_offset, strict)
            hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 16. `bswap`
        if base_m == "bswap" and len(ops) == 1 and isinstance(ops[0], RegOp):
            if ops[0].cls != "R32" or ops[0].size != 4:
                raise EncodeError(f"Line {insn.line_no}: `{m}` requires a 32-bit register")
            return bytes(bytes(pfx_bytes)) + bytes([0x0F, 0xC8 + ops[0].num]), None

        # 17. Unary Group 3 (`not`, `neg`, `mul`, `div`, `idiv`)
        if base_m in UNARY_F6_F7 and len(ops) == 1:
            digit = UNARY_F6_F7[base_m]
            opc = 0xF6 if sz == 1 else 0xF7
            seg_p, modrm_b, rspec = self._encode_modrm_rm(digit, ops[0], sec_name, cur_offset, strict)
            hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 18. `imul` (1, 2, or 3 operands)
        if base_m == "imul":
            if len(ops) >= 2 and sz == 1:
                raise EncodeError(f"Line {insn.line_no}: `{m}` has no 8-bit multi-operand form")
            if len(ops) == 1:
                opc = 0xF6 if sz == 1 else 0xF7
                seg_p, modrm_b, rspec = self._encode_modrm_rm(5, ops[0], sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if len(ops) == 2 and not isinstance(ops[0], ImmOp) and isinstance(ops[1], RegOp):
                seg_p, modrm_b, rspec = self._encode_modrm_rm(ops[1].num, ops[0], sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + b"\x0F\xAF"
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
                    hdr = seg_p + sz_pfx + bytes(pfx_bytes) + b"\x6B"
                    reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                    return hdr + modrm_b + _pack_imm(rv.const, 1), reloc
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + b"\x69"
                body = hdr + modrm_b
                extra_relocs: List[Relocation] = []
                if rspec is not None:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]))
                if rv.pos_sym:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(body), rv.pos_sym, _reloc_type_for_size(sz), rv.const))
                self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
                return body + _pack_imm(rv.const, sz), (extra_relocs[0] if extra_relocs else None)

        # 19. `mov` (`b`, `w`, `l`)
        if base_m == "mov" and len(ops) == 2:
            src, dst = ops[0], ops[1]
            # Immediate to Reg (`B0+rb` / `B8+rd`)
            if isinstance(src, ImmOp) and isinstance(dst, RegOp):
                rv = self._eval(src.expr, strict)
                opc = (0xB0 if sz == 1 else 0xB8) + dst.num
                hdr = sz_pfx + bytes(pfx_bytes) + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, _reloc_type_for_size(sz), rv.const) if rv.pos_sym else None
                return hdr + _pack_imm(rv.const, sz), reloc
                # Immediate to Mem (`C6 /0` / `C7 /0`)
            if isinstance(src, ImmOp):
                rv = self._eval(src.expr, strict)
                opc = 0xC6 if sz == 1 else 0xC7
                seg_p, modrm_b, rspec = self._encode_modrm_rm(0, dst, sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                body = hdr + modrm_b
                extra_relocs: List[Relocation] = []
                if rspec is not None:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]))
                if rv.pos_sym:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(body), rv.pos_sym, _reloc_type_for_size(sz), rv.const))
                self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
                return body + _pack_imm(rv.const, sz), (extra_relocs[0] if extra_relocs else None)
            # Short moffs <-> %al/%ax/%eax (`A0..A3`)
            if isinstance(src, MemOp) and src.base is None and src.index is None and isinstance(dst, RegOp) and dst.num == 0 and dst.cls in ("R8", "R16", "R32"):
                rv = self._eval(src.disp, strict)
                seg_p = bytes([SEG_PREFIX_BYTES[src.seg.name]]) if src.seg else b""
                opc = 0xA0 if sz == 1 else 0xA1
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_32", rv.const) if rv.pos_sym else None
                return hdr + _pack_imm(rv.const, 4), reloc
            if isinstance(dst, MemOp) and dst.base is None and dst.index is None and isinstance(src, RegOp) and src.num == 0 and src.cls in ("R8", "R16", "R32"):
                rv = self._eval(dst.disp, strict)
                seg_p = bytes([SEG_PREFIX_BYTES[dst.seg.name]]) if dst.seg else b""
                opc = 0xA2 if sz == 1 else 0xA3
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_32", rv.const) if rv.pos_sym else None
                return hdr + _pack_imm(rv.const, 4), reloc
            # Reg -> R/M (`88` / `89`)
            if isinstance(src, RegOp) and src.cls in ("R8", "R16", "R32"):
                opc = 0x88 if sz == 1 else 0x89
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            # Mem -> Reg (`8A` / `8B`)
            if isinstance(dst, RegOp) and dst.cls in ("R8", "R16", "R32"):
                opc = 0x8A if sz == 1 else 0x8B
                seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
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
                    hdr = bytes(pfx_bytes) + bytes([op_base + 4])
                    reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, "R_386_8", rv.const) if rv.pos_sym else None
                    return hdr + _pack_imm(rv.const, 1), reloc
                # Sign-extended imm8 `0x83 /idx ib` for 16/32-bit when constant fits in [-128, 127]
                if sz in (2, 4) and rv.is_const and _fits_s8(rv.const):
                    seg_p, modrm_b, rspec = self._encode_modrm_rm(idx, dst, sec_name, cur_offset, strict)
                    hdr = seg_p + sz_pfx + bytes(pfx_bytes) + b"\x83"
                    reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                    return hdr + modrm_b + _pack_imm(rv.const, 1), reloc
                # 16/32-bit `%ax/%eax` short form (`op_base + 5`, 3/5 bytes vs 4/6 bytes)
                if sz in (2, 4) and isinstance(dst, RegOp) and dst.num == 0:
                    hdr = sz_pfx + bytes(pfx_bytes) + bytes([op_base + 5])
                    reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, _reloc_type_for_size(sz), rv.const) if rv.pos_sym else None
                    return hdr + _pack_imm(rv.const, sz), reloc
                # General `0x80` (8-bit) or `0x81` (16/32-bit)
                opc = 0x80 if sz == 1 else 0x81
                seg_p, modrm_b, rspec = self._encode_modrm_rm(idx, dst, sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                body = hdr + modrm_b
                extra_relocs = []
                if rspec is not None:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]))
                if rv.pos_sym:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(body), rv.pos_sym, _reloc_type_for_size(sz), rv.const))
                self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
                return body + _pack_imm(rv.const, sz), (extra_relocs[0] if extra_relocs else None)

            if isinstance(src, RegOp):
                opc = op_base + (0 if sz == 1 else 1)
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc

            if isinstance(dst, RegOp):
                opc = op_base + (2 if sz == 1 else 3)
                seg_p, modrm_b, rspec = self._encode_modrm_rm(dst.num, src, sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc

        # 21. `test`
        if base_m == "test" and len(ops) == 2:
            src, dst = ops[0], ops[1]
            if isinstance(src, ImmOp):
                rv = self._eval(src.expr, strict)
                if isinstance(dst, RegOp) and dst.num == 0:
                    opc = 0xA8 if sz == 1 else 0xA9
                    hdr = sz_pfx + bytes(pfx_bytes) + bytes([opc])
                    reloc = Relocation(sec_name, cur_offset + len(hdr), rv.pos_sym, _reloc_type_for_size(sz), rv.const) if rv.pos_sym else None
                    return hdr + _pack_imm(rv.const, sz), reloc
                opc = 0xF6 if sz == 1 else 0xF7
                seg_p, modrm_b, rspec = self._encode_modrm_rm(0, dst, sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                body = hdr + modrm_b
                extra_relocs = []
                if rspec is not None:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]))
                if rv.pos_sym:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(body), rv.pos_sym, _reloc_type_for_size(sz), rv.const))
                self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
                return body + _pack_imm(rv.const, sz), (extra_relocs[0] if extra_relocs else None)
            reg_op, rm_op = (src, dst) if isinstance(src, RegOp) else (dst, src)
            if not isinstance(reg_op, RegOp):
                raise EncodeError(f"Line {insn.line_no}: `test` requires a register or immediate")
            opc = 0x84 if sz == 1 else 0x85
            seg_p, modrm_b, rspec = self._encode_modrm_rm(reg_op.num, rm_op, sec_name, cur_offset, strict)
            hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 22. `xchg`
        if base_m == "xchg" and len(ops) == 2:
            src, dst = ops[0], ops[1]
            if sz in (2, 4) and isinstance(src, RegOp) and isinstance(dst, RegOp):
                if src.num == 0:
                    return sz_pfx + bytes(pfx_bytes) + bytes([0x90 + dst.num]), None
                if dst.num == 0:
                    return sz_pfx + bytes(pfx_bytes) + bytes([0x90 + src.num]), None
            reg_op, rm_op = (src, dst) if isinstance(src, RegOp) else (dst, src)
            if not isinstance(reg_op, RegOp):
                raise EncodeError(f"Line {insn.line_no}: `xchg` requires at least one register")
            opc = 0x86 if sz == 1 else 0x87
            seg_p, modrm_b, rspec = self._encode_modrm_rm(reg_op.num, rm_op, sec_name, cur_offset, strict)
            hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 23. `xadd` & `cmpxchg`
        if base_m in ("xadd", "cmpxchg") and len(ops) == 2 and isinstance(ops[0], RegOp):
            op2 = (0xC0 if sz == 1 else 0xC1) if base_m == "xadd" else (0xB0 if sz == 1 else 0xB1)
            seg_p, modrm_b, rspec = self._encode_modrm_rm(ops[0].num, ops[1], sec_name, cur_offset, strict)
            hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([0x0F, op2])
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
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(cnt_op, ImmOp):
                rv = self._eval(cnt_op.expr, strict)
                if rv.is_const and not (0 <= rv.const <= 255):
                    raise EncodeError(f"Line {insn.line_no}: `{m}` immediate shift count must be in range 0..255")
                seg_p, modrm_b, rspec = self._encode_modrm_rm(digit, dst, sec_name, cur_offset, strict)
                if rv.is_const and rv.const == 1:
                    opc = 0xD0 if sz == 1 else 0xD1
                    hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                    reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                    return hdr + modrm_b, reloc
                opc = 0xC0 if sz == 1 else 0xC1
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([opc])
                body = hdr + modrm_b
                extra_relocs: List[Relocation] = []
                if rspec is not None:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]))
                if rv.pos_sym:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(body), rv.pos_sym, "R_386_8", rv.const))
                self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
                return body + _pack_imm(rv.const, 1), (extra_relocs[0] if extra_relocs else None)

        # 25. Double-precision shifts `shld` / `shrd`
        if base_m in ("shld", "shrd") and len(ops) == 3 and isinstance(ops[1], RegOp):
            cnt_op, reg_src, rm_dst = ops[0], ops[1], ops[2]
            base_op2 = 0xA4 if base_m == "shld" else 0xAC
            if isinstance(cnt_op, RegOp) and cnt_op.name == "cl":
                seg_p, modrm_b, rspec = self._encode_modrm_rm(reg_src.num, rm_dst, sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([0x0F, base_op2 + 1])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc
            if isinstance(cnt_op, ImmOp):
                rv = self._eval(cnt_op.expr, strict)
                if rv.is_const and not (0 <= rv.const <= 255):
                    raise EncodeError(f"Line {insn.line_no}: `{m}` immediate shift count must be in range 0..255")
                seg_p, modrm_b, rspec = self._encode_modrm_rm(reg_src.num, rm_dst, sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([0x0F, base_op2])
                body = hdr + modrm_b
                extra_relocs: List[Relocation] = []
                if rspec is not None:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]))
                if rv.pos_sym:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(body), rv.pos_sym, "R_386_8", rv.const))
                self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
                return body + _pack_imm(rv.const, 1), (extra_relocs[0] if extra_relocs else None)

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
            hdr = seg_p + sz_pfx + bytes(pfx_bytes) + mpfx + bytes([0x0F, op2])
            reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
            return hdr + modrm_b, reloc

        # 27. Bit Test (`bt`, `bts`, `btr`, `btc`)
        if base_m in BIT_TEST_OPS and len(ops) == 2:
            reg_op2, imm_digit = BIT_TEST_OPS[base_m]
            src, dst = ops[0], ops[1]
            if isinstance(src, ImmOp):
                rv = self._eval(src.expr, strict)
                seg_p, modrm_b, rspec = self._encode_modrm_rm(imm_digit, dst, sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + b"\x0F\xBA"
                body = hdr + modrm_b
                extra_relocs: List[Relocation] = []
                if rspec is not None:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]))
                if rv.pos_sym:
                    extra_relocs.append(Relocation(sec_name, cur_offset + len(body), rv.pos_sym, "R_386_8", rv.const))
                self._extra_insn_relocs = extra_relocs[1:] if len(extra_relocs) > 1 else []
                return body + _pack_imm(rv.const, 1), (extra_relocs[0] if extra_relocs else None)
            if isinstance(src, RegOp):
                seg_p, modrm_b, rspec = self._encode_modrm_rm(src.num, dst, sec_name, cur_offset, strict)
                hdr = seg_p + sz_pfx + bytes(pfx_bytes) + bytes([0x0F, reg_op2])
                reloc = Relocation(sec_name, cur_offset + len(hdr) + rspec[0], rspec[1], rspec[2], rspec[3]) if rspec else None
                return hdr + modrm_b, reloc

        raise EncodeError(f"Line {insn.line_no}: Unsupported IA-32 instruction or operand combination `{format_instruction_att(insn)}`")

    def _try_encode_fpu_reg(self, m: str, ops: List[Operand], line_no: int) -> Optional[bytes]:
        """Encode x87 FPU register-stack instructions (`%st(i)`)."""
        if len(ops) == 1 and isinstance(ops[0], RegOp) and ops[0].cls == "ST":
            i = ops[0].num
            pop_map = {
                "faddp": 0xC0,
                "fmulp": 0xC8,
                "fsubp": 0xE0,   # GAS AT&T encoding
                "fsubrp": 0xE8,
                "fdivp": 0xF0,   # GAS AT&T encoding
                "fdivrp": 0xF8,
            }
            if m in pop_map:
                return bytes([0xDE, pop_map[m] + i])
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

        end_offsets: Dict[str, int] = {}
        for sec in self.module.sections:
            esec = EncodedSection(
                name=sec.name, flags=sec.flags, nobits=sec.nobits, entsize=sec.entsize
            )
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
                                if elem_sz == 8:
                                    raise EncodeError(f"Line {item.line_no}: Symbol relocation is not supported for 8-byte `.quad`")
                                relocs.append(Relocation(sec.name, cur_off, rv.pos_sym, _reloc_type_for_size(elem_sz), rv.const))
                            if not sec.nobits:
                                esec.data.extend(_pack_imm(rv.const, elem_sz))
                            cur_off += elem_sz
                    elif k in ("float", "double"):
                        fmt = "<f" if k == "float" else "<d"
                        elem_sz = 4 if k == "float" else 8
                        for fstr in item.values:
                            if not sec.nobits:
                                esec.data.extend(_pack_float_literal(fmt, str(fstr)))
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
                        fill_expr = item.values[1]
                        assert isinstance(sz_expr, Expr)
                        sz_val = self._eval(sz_expr, strict).const
                        if sz_val < 0:
                            raise EncodeError(f"Line {item.line_no}: Negative `.space` size {sz_val}")
                        fill_rv = RelocValue(0)
                        if isinstance(fill_expr, Expr):
                            fill_rv = self._eval(fill_expr, strict)
                        fill_b = fill_rv.const & 0xFF
                        if not sec.nobits:
                            esec.data.extend(bytes([fill_b]) * sz_val)
                        if strict and fill_rv.pos_sym:
                            for pad_i in range(sz_val):
                                relocs.append(
                                    Relocation(
                                        sec.name, cur_off + pad_i, fill_rv.pos_sym,
                                        "R_386_8", fill_rv.const,
                                    )
                                )
                        cur_off += sz_val
                    elif k in ("balign", "p2align"):
                        al_expr = item.values[0]
                        fill_expr = item.values[1]
                        maxskip_expr = item.values[2] if len(item.values) >= 3 else None
                        assert isinstance(al_expr, Expr)
                        raw_al = self._eval(al_expr, strict).const
                        if k == "p2align":
                            if raw_al < 0:
                                raise EncodeError(f"Line {item.line_no}: Negative `.p2align` alignment {raw_al}")
                            if raw_al > 30:
                                raise EncodeError(f"Line {item.line_no}: `.p2align` alignment too large ({raw_al})")
                            align_bytes = 1 << raw_al
                        else:
                            if raw_al < 0 or (raw_al != 0 and (raw_al & (raw_al - 1)) != 0):
                                raise EncodeError(f"Line {item.line_no}: alignment not a power of 2 ({raw_al})")
                            align_bytes = raw_al if raw_al > 0 else 1
                        if align_bytes > 1:
                            esec.align = max(esec.align, align_bytes)
                            rem = cur_off % align_bytes
                            pad = (align_bytes - rem) if rem else 0
                            maxskip = None
                            if isinstance(maxskip_expr, Expr):
                                maxskip = self._eval(maxskip_expr, strict).const
                            if pad and maxskip is not None and pad > maxskip:
                                pad = 0
                            if pad and not sec.nobits:
                                if isinstance(fill_expr, Expr):
                                    pad_byte = self._eval(fill_expr, strict).const & 0xFF
                                else:
                                    pad_byte = 0x90 if "x" in sec.flags else 0x00
                                esec.data.extend(bytes([pad_byte]) * pad)
                            cur_off += pad
                    elif k == "fill":
                        repeat_expr, size_expr, value_expr = item.values[:3]
                        assert isinstance(repeat_expr, Expr) and isinstance(size_expr, Expr) and isinstance(value_expr, Expr)
                        repeat = self._eval(repeat_expr, strict).const
                        size = self._eval(size_expr, strict).const
                        value = self._eval(value_expr, strict).const
                        if size < 0 or repeat < 0:
                            raise EncodeError(f"Line {item.line_no}: Negative `.fill` size/count")
                        if size > 8:
                            size = 8
                        if not sec.nobits:
                            if size:
                                payload = _pack_imm(value, size)
                                esec.data.extend(payload * repeat)
                        cur_off += repeat * size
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
            end_offsets[sec.name] = cur_off

        # `.lcomm` allocations live at the end of `.bss`, after explicit `.bss` items,
        # matching GNU as ordering.  They do not affect the current source section.
        local_commons = [c for c in self.module.commons if c.is_local]
        if local_commons:
            bss = enc_sections.get(".bss")
            if bss is None:
                raise EncodeError("`.lcomm` requires a `.bss` section")
            bss_off = end_offsets.get(".bss", 0)
            for common in local_commons:
                size = self._eval(common.size_expr, strict).const
                if size < 0:
                    raise EncodeError(f"Line {common.line_no}: Negative local common size {size}")
                if common.align_expr is not None:
                    align = self._eval(common.align_expr, strict).const
                elif common.is_lcomm:
                    align = _default_common_align(size, 8)
                else:
                    # GAS leaves `.local` + `.comm` unaligned by default.
                    align = 1
                if align < 0:
                    raise EncodeError(f"Line {common.line_no}: Negative alignment {align}")
                if align:
                    align = 1 << (align - 1).bit_length() if align & (align - 1) else align
                if align > 1:
                    bss_off = ((bss_off + align - 1) // align) * align
                    bss.align = max(bss.align, align)
                new_sym_pos[common.name] = (".bss", bss_off)
                self.sym_positions[common.name] = (".bss", bss_off)
                bss_off += size
            end_offsets[".bss"] = bss_off
            bss.bss_size = bss_off

        self.sym_positions = new_sym_pos
        self.item_offsets = new_item_off
        return enc_sections, relocs, logs

    def _absolute_value(self, rv: RelocValue) -> Optional[int]:
        """Collapse `const + pos - neg` to an absolute integer when possible."""
        value = rv.const
        for sym, sign in ((rv.pos_sym, 1), (rv.neg_sym, -1)):
            if not sym:
                continue
            if sym.startswith("@dot:"):
                _, sec, idx_s = sym.split(":", 2)
                off = self.item_offsets.get((sec, int(idx_s)))
                if off is None:
                    return None
                value += sign * off
            elif sym in self.sym_positions:
                value += sign * self.sym_positions[sym][1]
            elif any(sec.name == sym for sec in self.module.sections):
                pass
            else:
                return None
        return value

    def _final_equ_value(self, name: str) -> Optional[int]:
        defs = self.equ_map.get(name)
        if not defs:
            return None
        try:
            rv = eval_expr(defs[-1].expr, self.sym_positions, self.item_offsets, self.equ_map)
        except ParseError:
            return None
        return self._absolute_value(rv)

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
        sym_sizes: Dict[str, int] = {}
        sym_absolute: Set[str] = set()
        sym_common: Dict[str, Tuple[int, int]] = {}
        equ_symbols: Dict[str, int] = {}

        for sname, (ssec, soff) in self.sym_positions.items():
            symbols[sname] = (ssec, soff)
            meta = self.module.sym_meta.get(sname)
            sym_bindings[sname] = meta.binding if meta else "local"
            sym_vis[sname] = meta.visibility if meta else "default"
            sym_types[sname] = meta.sym_type if meta else "notype"
            if meta is not None and meta.size_expr is not None:
                try:
                    sz_rv = eval_expr(meta.size_expr, self.sym_positions, self.item_offsets, self.equ_map)
                    sz_val = self._absolute_value(sz_rv)
                    if sz_val is not None:
                        sym_sizes[sname] = sz_val & 0xFFFFFFFF
                except ParseError:
                    pass

        # `.comm` symbols are linker-allocated commons; `.lcomm` is already in `.bss`.
        for common in self.module.commons:
            if common.is_local:
                continue
            try:
                size = self._eval(common.size_expr, True).const
                if common.align_expr is not None:
                    align = self._eval(common.align_expr, True).const
                else:
                    align = _default_common_align(size, 16)
            except (ParseError, EncodeError):
                continue
            if size < 0:
                continue
            meta = self.module.sym_meta.get(common.name)
            symbols[common.name] = (None, align)
            sym_common[common.name] = (size, align)
            sym_bindings[common.name] = meta.binding if meta else "global"
            sym_vis[common.name] = meta.visibility if meta else "default"
            sym_types[common.name] = "object"

        # Absolute `.set`/`.equ` symbols, except unexported `.L*` locals.
        # They are kept in a separate map so CX86 symbol-equivalence checks can
        # ignore assembler-only constants while the ELF writer still emits them.
        for sname, defs in self.equ_map.items():
            meta = self.module.sym_meta.get(sname)
            binding = meta.binding if meta else "local"
            if sname.startswith(".L") and binding == "local":
                continue
            value = self._final_equ_value(sname)
            if value is None:
                continue
            equ_symbols[sname] = value & 0xFFFFFFFF
            sym_bindings[sname] = binding
            sym_vis[sname] = meta.visibility if meta else "default"
            sym_types[sname] = meta.sym_type if meta else "notype"

        section_names = {s.name for s in self.module.sections}
        for rel in relocs:
            if rel.symbol and rel.symbol not in symbols and rel.symbol not in section_names:
                symbols[rel.symbol] = (None, 0)
                meta = self.module.sym_meta.get(rel.symbol)
                sym_bindings[rel.symbol] = meta.binding if (meta and meta.binding != "local") else "global"
                sym_vis[rel.symbol] = meta.visibility if meta else "default"
                sym_types[rel.symbol] = meta.sym_type if meta else "notype"

        # Also include any `.globl` symbol declared even if external
        for sname, meta in self.module.sym_meta.items():
            if sname in self.equ_map or sname in sym_common:
                continue
            if sname not in symbols and meta.binding == "global":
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
            sym_sizes=sym_sizes,
            sym_absolute=sym_absolute,
            sym_common=sym_common,
            equ_symbols=equ_symbols,
        )


def assemble_att_to_x86(source: str) -> EncodedModule:
    """Convenience entry point: parse AT&T assembly string and encode to IA-32 machine code."""
    from .parser import parse_att_assembly
    mod = parse_att_assembly(source)
    return X86Encoder(mod).encode()
