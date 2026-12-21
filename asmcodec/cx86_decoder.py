"""CX86-v3 Research Decoder (`exp/v3-research`)."""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import struct
from typing import Dict, List, Optional, Tuple

from .ast_nodes import (
    BinOp,
    DataDirective,
    Expr,
    ImmOp,
    Instruction,
    IntLit,
    LabelDef,
    MemOp,
    ModuleIR,
    Operand,
    RegOp,
    SymRef,
)
from .cx86_bitstream import StreamDecoder
from .cx86_coder import (
    C_FMT_TOKENS,
    CX86Config,
    DEFAULT_CONFIG,
    FPU_COMMON_LIST,
    INIT_MRU_R32,
    LOOP_LIST,
    OPCODE_ROOT_PRIORS,
    PREFIX_LIST,
    REG_CLASSES,
    SHIFT32_LIST,
    SSE_SCALAR_LIST,
    STR_GRP_A,
    STR_GRP_B,
    STR_GRP_C,
    UNARY32_LIST,
    UNIVERSAL_BIGRAMS,
    build_target_order,
)
from .cx86_isa import (
    DATA_ALIGN,
    DATA_ASCII,
    DATA_ASCIZ,
    DATA_DOUBLE,
    DATA_FLOAT,
    DATA_LONG,
    DATA_SMALL,
    DATA_SPACE,
    IDENT_ALPHABET,
    MEM_BASE_DISP,
    MEM_EBP_SLOT,
    MEM_ESP_SLOT,
    MEM_FULL_GEN,
    MEM_REG_IND,
    MEM_SYM_DIRECT,
    MEM_SYM_INDEX4,
    MEM_SYM_OFFSET,
    OPCODE_NAMES,
    OP_ALU_IR,
    OP_ALU_MEM,
    OP_ALU_RR,
    OP_BYTE_EXT,
    OP_IMUL,
    OP_INC_DEC,
    OP_JCC,
    OP_JMP_LOOP,
    OP_LEA,
    OP_MOV_IM,
    OP_MOV_IR,
    OP_MOV_MR,
    OP_MOV_RM,
    OP_MOV_RR,
    OP_M_CALL_SEQ,
    OP_M_CMP_JCC,
    OP_M_DIV32,
    OP_M_EPILOGUE,
    OP_M_ESP_CALL,
    OP_M_LOAD_ALU,
    OP_M_LOOP_LATCH,
    OP_M_PROLOGUE,
    OP_M_REPEAT,
    OP_M_SYS_EXIT,
    OP_M_TEST_JCC,
    OP_M_ZERO_REG,
    OP_POP,
    OP_PUSH,
    OP_SHIFT_32,
    OP_SSE_FPU,
    OP_T2_GENERIC,
    OP_UNARY_32,
    STD_ABI_SYMBOLS,
    UNIVERSAL_MNEMONICS,
)
from .parser import REGISTERS, encode_escaped_string
from .x86_encoder import EncodedModule, X86Encoder, format_instruction_att
from .x86_isa import ALU_OPS, CANONICAL_CC

ALU_IDX_TO_NAME = {v: k for k, v in ALU_OPS.items()}

REG_BY_CLS_NUM: Dict[Tuple[str, int], RegOp] = {}
for _rname, _rop in REGISTERS.items():
    if _rname == "st":
        continue
    REG_BY_CLS_NUM[(_rop.cls, _rop.num)] = _rop


class CX86DecodeError(ValueError):
    """Raised on corrupt or invalid `.cx86` binary data."""


@dataclass
class CX86TraceEntry:
    opcode_name: str
    summary: str
    expanded_att: List[str] = field(default_factory=list)


@dataclass
class CX86DecodedResult:
    module: ModuleIR
    raw_bits: bool
    preserve_local_names: bool
    trace: List[CX86TraceEntry]


def get_string_bytes(
    dec: StreamDecoder,
    str_hist: bytearray,
    strip_nl_mode: bool = False,
    use_lang_model: bool = True,
) -> bytes:
    if strip_nl_mode:
        has_nl = dec.bit("str:nl", 550) == 1
        if dec.bit("str:pfmt", 1300) == 1:
            core_f = b"%" + C_FMT_TOKENS[dec.uint_bits("str:pfid", 4)]
            str_hist.extend(core_f)
            if has_nl:
                str_hist.append(0x0A)
                return core_f + b"\n"
            return core_f
    else:
        has_nl = False

    n = dec.var_uint("str:len")
    out = bytearray()
    while len(out) < n:
        rem = n - len(out)
        if len(str_hist) >= 3 and rem >= 3:
            if dec.bit("str:lz", 1750) == 1:
                dist = dec.index("str:lzd", len(str_hist)) + 1
                length = dec.var_uint("str:lzl") + 3
                start_h = len(str_hist) - dist
                chunk = bytes(str_hist[start_h : start_h + length])
                out.extend(chunk)
                str_hist.extend(chunk)
                continue

        prev_b = out[-1] if len(out) > 0 else 0
        if prev_b == 0x25:
            if dec.bit("str:cfmt", 200) == 1:
                tok = C_FMT_TOKENS[dec.uint_bits("str:cfid", 4)]
                out.extend(tok)
                str_hist.extend(tok)
                continue

        if prev_b in (0x2C, 0x3D, 0x3A):
            if dec.bit("str:psp", 300) == 1:
                out.append(0x20)
                str_hist.append(0x20)
                continue

        if 0xC2 <= prev_b <= 0xDF:
            if dec.bit("str:u8c", 40) == 1:
                b = 0x80 + dec.uint_bits("str:u8lo", 6)
                out.append(b)
                str_hist.append(b)
                continue

        if use_lang_model and prev_b in UNIVERSAL_BIGRAMS:
            if dec.bit("str:bi", 800) == 1:
                b = UNIVERSAL_BIGRAMS[prev_b][dec.uint_bits_mix("str:bir", str(prev_b), 3)]
                out.append(b)
                str_hist.append(b)
                continue

        pcls = "sp" if prev_b in (0, 0x20, 0x0A) else ("al" if (97 <= prev_b <= 122) else "ot")
        if dec.bit_mix((f"str:ga:{pcls}", f"str:gab:{prev_b}"), 900) == 1:
            b = STR_GRP_A[dec.uint_bits_mix("str:ca", str(prev_b), 3)]
        elif dec.bit("str:gb", 900) == 1:
            b = STR_GRP_B[dec.uint_bits_mix("str:cb", pcls, 4)]
        elif dec.bit("str:gc", 800) == 1:
            b = STR_GRP_C[dec.uint_bits("str:cc", 5)]
        elif dec.bit("str:gd", 750) == 1:
            b = 65 + dec.index("str:up", 26)
        else:
            b = dec.uint_bits("str:raw", 8)

        out.append(b)
        str_hist.append(b)

    if strip_nl_mode and has_nl:
        out.append(0x0A)
        str_hist.append(0x0A)
    return bytes(out)


def get_identifier(dec: StreamDecoder, str_hist: bytearray, use_lang_model: bool = True) -> str:
    if dec.bit("id:fast", 450) == 1:
        n = dec.var_uint("id:flen") + 1
        chars: List[str] = []
        for _ in range(n):
            if dec.bit("id:t8", 850) == 1:
                idx = dec.uint_bits("id:c8", 3)
            else:
                idx = 8 + dec.index("id:c24", 24)
            chars.append(IDENT_ALPHABET[idx])
        return "".join(chars)
    return get_string_bytes(dec, str_hist, strip_nl_mode=False, use_lang_model=use_lang_model).decode("utf-8")


def _make_sym_offset_expr(sym: Optional[str], const: int) -> Optional[Expr]:
    if sym is None:
        return IntLit(const)
    if const == 0:
        return SymRef(sym)
    if const > 0:
        return BinOp("+", SymRef(sym), IntLit(const))
    return BinOp("-", SymRef(sym), IntLit(-const))


def _float_text_matches_bits(text: str, fmt: str, bits: int) -> bool:
    try:
        parsed = float(text)
        if fmt == "<f":
            return struct.unpack("<I", struct.pack("<f", parsed))[0] == bits
        return struct.unpack("<Q", struct.pack("<d", parsed))[0] == bits
    except (ValueError, OverflowError):
        return False


def _format_float32(u32: int) -> Optional[str]:
    fval = struct.unpack("<f", struct.pack("<I", u32))[0]
    if math.isnan(fval):
        if (u32 & 0x7FFFFFFF) == 0x7FFFFFFF:
            return "-nan" if (u32 >> 31) else "nan"
        return None
    if math.isinf(fval):
        return "-inf" if (u32 >> 31) else "inf"
    for prec in (6, 7, 8, 9):
        s = f"{fval:.{prec}g}"
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        if _float_text_matches_bits(s, "<f", u32):
            return s
    s = repr(fval)
    return s if _float_text_matches_bits(s, "<f", u32) else None


def _format_float64(u64: int) -> Optional[str]:
    dval = struct.unpack("<d", struct.pack("<Q", u64))[0]
    if math.isnan(dval):
        if (u64 & 0x7FFFFFFFFFFFFFFF) == 0x7FFFFFFFFFFFFFFF:
            return "-nan" if (u64 >> 63) else "nan"
        return None
    s = repr(dval)
    if "." not in s and "e" not in s and "E" not in s and not math.isinf(dval):
        s += ".0"
    return s if _float_text_matches_bits(s, "<d", u64) else None


class CX86Decoder:
    def __init__(self, blob: bytes, config: CX86Config = DEFAULT_CONFIG) -> None:
        if not blob:
            raise CX86DecodeError("Empty CX86 binary")
        self.blob = blob
        self.cfg = config
        self.dec = StreamDecoder(blob)
        self.raw_bits = self.dec.raw_mode
        self.preserve_local_names = False
        self.std_layout = True
        self.default_main = True

        self.code_syms: List[str] = []
        self.data_syms: List[str] = []
        self.ext_syms: List[str] = []
        self.all_syms: List[str] = []
        self.mru: List[int] = list(INIT_MRU_R32)
        self.data_mru: List[int] = []
        self.prev_op: int = 0
        self.prev2_op: int = 0
        self.cur_lbl: int = 0
        self.decoded_insns: List[Instruction] = []
        self.str_hist = bytearray()
        self.trace: List[CX86TraceEntry] = []

    def _boost_r32(self, reg_num: int) -> None:
        self.mru.remove(reg_num)
        self.mru.insert(0, reg_num)

    def _get_sym_meta_and_name(self, is_code: bool, mod: ModuleIR, default_prefix: str, idx: int, used_names: set) -> str:
        tag = "csym" if is_code else "dsym"
        if self.dec.bit(f"{tag}:named", 1880) == 0:
            # Defer assigning the canonical `.L0`/`.D0` name until every explicit
            # symbol name has been read, so later named symbols cannot collide.
            return f"\x00{default_prefix}:{idx}"

        if self.dec.bit("sym:b_glob", 550) == 1:
            binding = "global"
        else:
            binding = "local" if self.dec.bit("sym:b_loc", 500) == 1 else "weak"
        vis = "hidden" if self.dec.bit("sym:vis_hid", 1920) == 1 else "default"
        name = get_identifier(self.dec, self.str_hist, use_lang_model=self.cfg.use_lang_model)
        used_names.add(name)
        meta = mod.ensure_sym_meta(name)
        meta.binding = binding
        meta.visibility = vis
        return name

    def _resolve_unnamed_symbols(self, mod: ModuleIR, used_names: set) -> None:
        for syms, prefix in ((self.code_syms, "L"), (self.data_syms, "D")):
            for i, placeholder in enumerate(syms):
                if not placeholder.startswith("\x00"):
                    continue
                _, idx_s = placeholder[1:].split(":", 1)
                idx = int(idx_s)
                cand = f".{prefix}{idx}"
                while cand in used_names:
                    idx += 1
                    cand = f".{prefix}{idx}"
                used_names.add(cand)
                mod.ensure_sym_meta(cand)
                syms[i] = cand

    def _get_r32(self) -> RegOp:
        if self.dec.bit("r32:m0", 1150) == 1:
            rank = 0
        elif self.dec.bit("r32:m1", 1300) == 1:
            rank = 1
        elif self.dec.bit("r32:m2", 1350) == 1:
            rank = 2
        else:
            rank = 3 + self.dec.index("r32:rest", 5)
        rnum = self.mru.pop(rank)
        self.mru.insert(0, rnum)
        return REG_BY_CLS_NUM[("R32", rnum)]

    def _get_r32_excl(self, excl_num: int) -> RegOp:
        avail = [r for r in self.mru if r != excl_num]
        if self.dec.bit("r32:e0", 1150) == 1:
            rank = 0
        elif self.dec.bit("r32:e1", 1300) == 1:
            rank = 1
        else:
            rank = 2 + self.dec.index("r32:er", 5)
        rnum = avail[rank]
        self.mru.remove(rnum)
        self.mru.insert(0, rnum)
        return REG_BY_CLS_NUM[("R32", rnum)]

    def _get_any_reg(self) -> RegOp:
        if self.dec.bit("areg:32", 700) == 1:
            return self._get_r32()
        cls_name = REG_CLASSES[self.dec.index("areg:cls", 6) + 1]
        rnum = self.dec.uint_bits("areg:num", 3)
        return REG_BY_CLS_NUM[(cls_name, rnum)]

    def _get_branch_tgt(self) -> str:
        total = len(self.code_syms)
        if total <= 1:
            return self.code_syms[0]
        order = build_target_order(self.cur_lbl, total)
        if self.dec.bit("tgt:r0", 1000) == 1:
            rank = 0
        elif total == 2:
            rank = 1
        elif self.dec.bit("tgt:r1", 1050) == 1:
            rank = 1
        else:
            rank = 2 + self.dec.index("tgt:rest", total - 2)
        return self.code_syms[order[rank]]

    def _get_data_or_any_sym(self, use_mru: bool = True) -> str:
        if len(self.data_syms) > 0:
            if len(self.all_syms) > len(self.data_syms):
                is_d = self.dec.bit("ref:is_d", 250) == 1
            else:
                is_d = True
            if is_d:
                n_d = len(self.data_syms)
                if use_mru and n_d > 2:
                    if self.dec.bit("ref:m0", 1250) == 1:
                        rank = 0
                    elif self.dec.bit("ref:m1", 1300) == 1:
                        rank = 1
                    else:
                        rank = 2 + self.dec.index("ref:mr", n_d - 2)
                    didx = self.data_mru.pop(rank)
                    self.data_mru.insert(0, didx)
                    return self.data_syms[didx]
                return self.data_syms[self.dec.index("ref:d", n_d)]
        return self.all_syms[self.dec.index("ref:a", len(self.all_syms))]

    def _get_imm_expr(self, role: str = "gen", use_mru: bool = True) -> Expr:
        p0_sym = 1350 if role == "mov" else 1850
        if len(self.all_syms) == 0 or self.dec.bit(f"imm:sym:{role}", p0_sym) == 0:
            if role == "alu":
                if self.dec.bit("imm:am4", 950) == 1:
                    return IntLit((self.dec.var_uint("imm:aw") + 1) * 4)
            return IntLit(self.dec.var_sint("imm:v"))
        sym = self._get_data_or_any_sym(use_mru=use_mru)
        add = self.dec.var_sint("imm:add")
        expr = _make_sym_offset_expr(sym, add)
        assert expr is not None
        return expr

    def _get_mem_mode(self) -> int:
        if self.cfg.use_sgd_mixer:
            return self.dec.uint_bits_sgd("mem:mode", (f"o{self.prev_op}",), 3)
        return self.dec.uint_bits("mem:mode", 3)

    def _get_mem_op(self) -> MemOp:
        mode = self._get_mem_mode()
        if mode == MEM_EBP_SLOT:
            k = self.dec.var_sint("mem:ebp")
            disp = IntLit(k * 4) if k != 0 else None
            return MemOp(disp=disp, base=REGISTERS["ebp"])
        if mode == MEM_ESP_SLOT:
            k = self.dec.var_uint("mem:esp")
            disp = IntLit(k * 4) if k != 0 else None
            return MemOp(disp=disp, base=REGISTERS["esp"])
        if mode == MEM_REG_IND:
            return MemOp(disp=None, base=self._get_r32())
        if mode == MEM_SYM_DIRECT:
            return MemOp(disp=SymRef(self._get_data_or_any_sym()))
        if mode == MEM_SYM_INDEX4:
            sym = self._get_data_or_any_sym()
            idx_r = self._get_r32()
            return MemOp(disp=SymRef(sym), base=None, index=idx_r, scale=4)
        if mode == MEM_BASE_DISP:
            breg = self._get_r32()
            c = self.dec.var_sint("mem:disp")
            return MemOp(disp=(IntLit(c) if c != 0 else None), base=breg)
        if mode == MEM_SYM_OFFSET:
            sym = self._get_data_or_any_sym()
            add = self.dec.var_sint("mem:oadd")
            return MemOp(disp=_make_sym_offset_expr(sym, add))

        seg = None
        if self.dec.bit("mem:g_seg", 1990) == 1:
            seg = REG_BY_CLS_NUM[("SEG", self.dec.index("mem:g_segn", 6))]
        sym_opt = self._get_data_or_any_sym() if self.dec.bit("mem:g_hsym", 1400) == 1 else None
        c = self.dec.var_sint("mem:g_disp")
        base = self._get_any_reg() if self.dec.bit("mem:g_hb") == 1 else None
        index = None
        scale = 1
        if self.dec.bit("mem:g_hi") == 1:
            index = self._get_any_reg()
            scale = (1, 2, 4, 8)[self.dec.uint_bits("mem:g_sc", 2)]

        if sym_opt is None and c == 0 and (base is not None or index is not None):
            disp_e = None
        else:
            disp_e = _make_sym_offset_expr(sym_opt, c)
        return MemOp(disp=disp_e, base=base, index=index, scale=scale, seg=seg)

    def _get_rm32(self) -> Operand:
        if self.dec.bit("rm:isr", 850) == 1:
            return self._get_r32()
        return self._get_mem_op()

    def _get_op32_rim(self, role: str = "gen") -> Operand:
        k = self.dec.index("rim:k", 3)
        if k == 0:
            return self._get_r32()
        if k == 1:
            if role == "push" and len(self.all_syms) > 0:
                if self.dec.bit("parg:sym0", 650) == 1:
                    return ImmOp(SymRef(self._get_data_or_any_sym()))
            return ImmOp(self._get_imm_expr(role=role))
        return self._get_mem_op()

    def _get_generic_operand(self) -> Operand:
        ok = self.dec.index("gop:k", 3)
        if ok == 0:
            return self._get_any_reg()
        if ok == 1:
            return ImmOp(self._get_imm_expr())
        return self._get_mem_op()

    def _get_call_target(self) -> str:
        has_ext = len(self.ext_syms) > 0
        has_code = len(self.code_syms) > 0
        if has_ext and has_code:
            is_ext = self.dec.bit("call:ext", 450) == 1
        else:
            is_ext = has_ext
        if is_ext:
            return self.ext_syms[self.dec.index("call:eid", len(self.ext_syms))]
        return self.code_syms[self.dec.index("call:cid", len(self.code_syms))]

    def _decode_data_directive(self) -> DataDirective:
        dk = self.dec.uint_bits("dk", 3)
        if dk == DATA_ASCIZ:
            cnt = 1 if self.dec.bit("d:multi", 1990) == 0 else (self.dec.var_uint("d:cnt") + 2)
            vals = [get_string_bytes(self.dec, self.str_hist, strip_nl_mode=True, use_lang_model=self.cfg.use_lang_model) for _ in range(cnt)]
            return DataDirective(kind="asciz", values=vals)

        if dk == DATA_ASCII:
            cnt = self.dec.var_uint("d:acnt") + 1
            vals = [get_string_bytes(self.dec, self.str_hist, strip_nl_mode=False, use_lang_model=self.cfg.use_lang_model) for _ in range(cnt)]
            return DataDirective(kind="ascii", values=vals)

        if dk == DATA_LONG:
            cnt = self.dec.var_uint("d:lcnt") + 1
            if self.cfg.use_array_delta and cnt >= 3:
                if self.dec.bit("d:lpat", 1300) == 1:
                    if self.dec.bit("d:lap", 1100) == 1:
                        start = self.dec.var_sint("d:lstart")
                        step = self.dec.var_sint("d:lstep")
                        return DataDirective(kind="long", values=[IntLit(start + j * step) for j in range(cnt)])
                    cur = self.dec.var_sint("d:lstart")
                    out_e: List[Expr] = [IntLit(cur)]
                    for _ in range(cnt - 1):
                        cur += self.dec.var_sint("d:ldel")
                        out_e.append(IntLit(cur))
                    return DataDirective(kind="long", values=out_e)
            exprs = [self._get_imm_expr(role="data", use_mru=False) for _ in range(cnt)]
            return DataDirective(kind="long", values=exprs)

        if dk == DATA_SPACE:
            fill = 0 if self.dec.bit("d:sp_f0", 1990) == 1 else self.dec.uint_bits("d:sp_fb", 8)
            if self.dec.bit("d:sp_m4", 550) == 1:
                sz = self.dec.var_uint("d:sp_w") * 4
            else:
                sz = self.dec.var_uint("d:sp_b")
            return DataDirective(kind="space", values=[IntLit(sz), fill])

        if dk == DATA_FLOAT:
            cnt = self.dec.var_uint("d:fcnt") + 1
            if self.cfg.use_array_delta and cnt >= 3:
                if self.dec.bit("d:fap", 1400) == 1:
                    u0 = self.dec.uint_bits("d:f_hi12", 12) << 20
                    us = self.dec.uint_bits("d:f_hi12", 12) << 20
                    f0 = struct.unpack("<f", struct.pack("<I", u0))[0]
                    fs = struct.unpack("<f", struct.pack("<I", us))[0]
                    try:
                        u32s = [struct.unpack("<I", struct.pack("<f", f0 + j * fs))[0] for j in range(cnt)]
                    except OverflowError:
                        u32s = []
                    if u32s:
                        fstrs = [_format_float32(u) for u in u32s]
                        if all(v is not None for v in fstrs):
                            return DataDirective(kind="float", values=fstrs)  # type: ignore[arg-type]
                        return DataDirective(kind="long", values=[IntLit(u) for u in u32s])
            u32s = []
            for _ in range(cnt):
                if self.dec.bit("d:f_short", 650) == 1:
                    u32 = self.dec.uint_bits("d:f_hi12", 12) << 20
                else:
                    u32 = self.dec.uint_bits("d:f_u32", 32)
                u32s.append(u32)
            fstrs = [_format_float32(u) for u in u32s]
            if all(v is not None for v in fstrs):
                return DataDirective(kind="float", values=fstrs)  # type: ignore[arg-type]
            return DataDirective(kind="long", values=[IntLit(u) for u in u32s])

        if dk == DATA_DOUBLE:
            cnt = self.dec.var_uint("d:dcnt") + 1
            u64s: List[int] = []
            for _ in range(cnt):
                if self.dec.bit("d:d_short", 1024) == 1:
                    u64 = self.dec.uint_bits("d:d_hi16", 16) << 48
                else:
                    lo = self.dec.uint_bits("d:d_lo", 32)
                    hi = self.dec.uint_bits("d:d_hi", 32)
                    u64 = (hi << 32) | lo
                u64s.append(u64)
            dstrs = [_format_float64(u) for u in u64s]
            if all(v is not None for v in dstrs):
                return DataDirective(kind="double", values=dstrs)  # type: ignore[arg-type]
            return DataDirective(kind="quad", values=[IntLit(u) for u in u64s])

        if dk == DATA_SMALL:
            kind = ("byte", "word", "quad")[self.dec.index("d:sm_k", 3)]
            cnt = self.dec.var_uint("d:sm_c") + 1
            exprs = []
            for _ in range(cnt):
                if kind == "quad":
                    exprs.append(IntLit(self.dec.var_uint("d:qval")))
                else:
                    exprs.append(self._get_imm_expr(role="data", use_mru=False))
            return DataDirective(kind=kind, values=exprs)

        if dk == DATA_ALIGN:
            kind = "p2align" if self.dec.bit("d:p2", 1850) == 1 else "balign"
            al_val = self.dec.var_uint("d:alv")
            fill_opt = self.dec.uint_bits("d:fb", 8) if self.dec.bit("d:hf", 1950) == 1 else None
            return DataDirective(kind=kind, values=[IntLit(al_val), fill_opt])

        raise CX86DecodeError(f"Unknown data tag {dk}")

    def _decode_cx86_op(self) -> List[Instruction]:
        if self.cfg.use_sgd_mixer:
            opcode = self.dec.uint_bits_sgd(
                "op",
                (f"p{self.prev_op}", f"pp{self.prev2_op}_{self.prev_op}", f"r{self.mru[0]}"),
                5,
                OPCODE_ROOT_PRIORS,
            )
        else:
            opcode = self.dec.uint_bits_mix("op", str(self.prev_op), 5, OPCODE_ROOT_PRIORS)
        self.prev2_op = self.prev_op
        self.prev_op = opcode
        out: List[Instruction] = []

        if opcode == OP_M_REPEAT:
            avail_len = len(self.decoded_insns)
            dist = self.dec.index("rep:d", avail_len - 1) + 2
            length = self.dec.var_uint("rep:l") + 2
            start = avail_len - dist
            out.extend(self.decoded_insns[start : start + length])

        elif opcode == OP_M_PROLOGUE:
            has_sub = self.dec.bit("pro:hsub") == 1
            sub_bytes = (self.dec.var_uint("pro:subw") + 1) * 4 if has_sub else 0
            nsav = self.dec.index("pro:nsav", 4)
            sub_first = (self.dec.bit("pro:ord") == 1) if (has_sub and nsav > 0) else False
            callee_names = ("ebx", "esi", "edi")
            saved = [REGISTERS[callee_names[self.dec.index("pro:sreg", 3)]] for _ in range(nsav)]

            out.append(Instruction("pushl", operands=[REGISTERS["ebp"]]))
            out.append(Instruction("movl", operands=[REGISTERS["esp"], REGISTERS["ebp"]]))
            if has_sub and sub_first:
                out.append(Instruction("subl", operands=[ImmOp(IntLit(sub_bytes)), REGISTERS["esp"]]))
            for sr in saved:
                out.append(Instruction("pushl", operands=[sr]))
            if has_sub and not sub_first:
                out.append(Instruction("subl", operands=[ImmOp(IntLit(sub_bytes)), REGISTERS["esp"]]))

        elif opcode == OP_M_EPILOGUE:
            eax_mode = (self.dec.index("epi:eaxm", 3) + 1) if self.dec.bit("epi:heax", 1100) == 1 else 0
            add_words = (self.dec.var_uint("epi:addw") + 1) if self.dec.bit("epi:hadd", 1850) == 1 else 0
            popped: List[RegOp] = []
            if self.dec.bit("epi:hpop", 1500) == 1:
                npop = self.dec.index("epi:npop", 3) + 1
                callee_names = ("ebx", "esi", "edi")
                popped = [REGISTERS[callee_names[self.dec.index("epi:preg", 3)]] for _ in range(npop)]
            frame_end = self.dec.index("epi:frm", 3)

            if eax_mode == 1:
                out.append(Instruction("xorl", operands=[REGISTERS["eax"], REGISTERS["eax"]]))
            elif eax_mode == 2:
                out.append(Instruction("movl", operands=[ImmOp(IntLit(0)), REGISTERS["eax"]]))
            elif eax_mode == 3:
                out.append(Instruction("movl", operands=[ImmOp(IntLit(1)), REGISTERS["eax"]]))
            if add_words > 0:
                out.append(Instruction("addl", operands=[ImmOp(IntLit(add_words * 4)), REGISTERS["esp"]]))
            for pr in popped:
                out.append(Instruction("popl", operands=[pr]))
            if frame_end == 0:
                out.append(Instruction("leave"))
            elif frame_end == 1:
                out.append(Instruction("popl", operands=[REGISTERS["ebp"]]))
            out.append(Instruction("ret"))

        elif opcode == OP_M_SYS_EXIT:
            is_xor = self.dec.bit("exit:xor", 1750) == 1
            out.append(Instruction("movl", operands=[ImmOp(IntLit(1)), REGISTERS["eax"]]))
            if is_xor:
                out.append(Instruction("xorl", operands=[REGISTERS["ebx"], REGISTERS["ebx"]]))
            else:
                code = self.dec.var_sint("exit:code")
                out.append(Instruction("movl", operands=[ImmOp(IntLit(code)), REGISTERS["ebx"]]))
            out.append(Instruction("int", operands=[ImmOp(IntLit(0x80))]))

        elif opcode == OP_M_CALL_SEQ:
            pre_w = (self.dec.var_uint("call:psw") + 1) if self.dec.bit("call:psub", 1650) == 1 else 0
            if pre_w > 0:
                out.append(Instruction("subl", operands=[ImmOp(IntLit(pre_w * 4)), REGISTERS["esp"]]))
            np = self.dec.index("call:np", 7)
            for _ in range(np):
                out.append(Instruction("pushl", operands=[self._get_op32_rim(role="push")]))
            csym = self._get_call_target()
            out.append(Instruction("call", operands=[MemOp(disp=SymRef(csym))]))
            cw = (pre_w + np) if self.dec.bit("call:ceq", 550) == 1 else self.dec.var_uint("call:cw")
            if cw > 0:
                out.append(Instruction("addl", operands=[ImmOp(IntLit(cw * 4)), REGISTERS["esp"]]))
            self._boost_r32(0)

        elif opcode == OP_M_ESP_CALL:
            pre_w = (self.dec.var_uint("ec:psw") + 1) if self.dec.bit("ec:psub", 900) == 1 else 0
            if pre_w > 0:
                out.append(Instruction("subl", operands=[ImmOp(IntLit(pre_w * 4)), REGISTERS["esp"]]))
            nslots = self.dec.index("ec:n", 6) + 1
            cur_off = 0
            for _ in range(nslots):
                kind = 0 if self.dec.bit("ec:k0", 600) == 1 else (self.dec.uint_bits("ec:kf", 2) + 1)
                off = cur_off if self.dec.bit("ec:seq", 350) == 1 else (self.dec.uint_bits("ec:off", 4) * 4)
                esp_mem = MemOp(disp=(IntLit(off) if off != 0 else None), base=REGISTERS["esp"])
                if kind == 0:
                    src_op = self._get_op32_rim(role="push")
                    out.append(Instruction("movl", operands=[src_op, esp_mem]))
                elif kind in (1, 2):
                    out.append(Instruction("fstpl" if kind == 1 else "fstps", operands=[esp_mem]))
                else:
                    xr = REG_BY_CLS_NUM[("XMM", self.dec.uint_bits("xmm", 3))]
                    out.append(Instruction("movsd" if kind == 3 else "movss", operands=[xr, esp_mem]))
                cur_off = off + (8 if kind in (1, 3) else 4)
            csym = self._get_call_target()
            out.append(Instruction("call", operands=[MemOp(disp=SymRef(csym))]))
            cw = pre_w if self.dec.bit("ec:ceq", 700) == 1 else self.dec.var_uint("ec:cw")
            if cw > 0:
                out.append(Instruction("addl", operands=[ImmOp(IntLit(cw * 4)), REGISTERS["esp"]]))
            self._boost_r32(0)

        elif opcode == OP_M_LOAD_ALU:
            if self.cfg.use_expr_regfree:
                if self.dec.bit("la:eax", 400) == 1:
                    reg_op = REGISTERS["eax"]
                    self._boost_r32(0)
                else:
                    reg_op = self._get_r32_excl(0)
            else:
                reg_op = self._get_r32()
            src1 = self._get_op32_rim(role="mov")
            alu_id = self.dec.uint_bits("alu", 3)
            src2 = self._get_op32_rim(role="alu")
            out.append(Instruction("movl", operands=[src1, reg_op]))
            out.append(Instruction(ALU_IDX_TO_NAME[alu_id] + "l", operands=[src2, reg_op]))
            if alu_id != 7:
                if self.dec.bit("la:st", 1450) == 1:
                    dst_mem = self._get_mem_op()
                    out.append(Instruction("movl", operands=[reg_op, dst_mem]))
            elif self.cfg.use_expr_regfree:
                if self.dec.bit("la:jcc", 600) == 1:
                    cc = self.dec.uint_bits("cc", 4)
                    tgt = self._get_branch_tgt()
                    out.append(Instruction("j" + CANONICAL_CC[cc], operands=[MemOp(disp=SymRef(tgt))]))

        elif opcode == OP_M_LOOP_LATCH:
            if self.dec.bit("ll:dj", 1024) == 1:
                r = self._get_r32()
                is_jz = self.dec.bit("dj:jz", 1850) == 1
                tgt = self._get_branch_tgt()
                out.append(Instruction("decl", operands=[r]))
                out.append(Instruction("je" if is_jz else "jne", operands=[MemOp(disp=SymRef(tgt))]))
            else:
                is_dec = self.dec.bit("icj:dec", 1750) == 1
                reg_op = self._get_r32()
                bnd_op = self._get_op32_rim(role="alu")
                cc = self.dec.uint_bits("cc", 4)
                tgt = self._get_branch_tgt()
                out.append(Instruction("decl" if is_dec else "incl", operands=[reg_op]))
                out.append(Instruction("cmpl", operands=[bnd_op, reg_op]))
                out.append(Instruction("j" + CANONICAL_CC[cc], operands=[MemOp(disp=SymRef(tgt))]))

        elif opcode == OP_M_DIV32:
            is_unsigned = self.dec.bit("div:u") == 1
            rm_op = self._get_rm32()
            if not is_unsigned:
                out.append(Instruction("cltd"))
                out.append(Instruction("idivl", operands=[rm_op]))
            else:
                out.append(Instruction("xorl", operands=[REGISTERS["edx"], REGISTERS["edx"]]))
                out.append(Instruction("divl", operands=[rm_op]))
            self._boost_r32(2)
            self._boost_r32(0)

        elif opcode == OP_M_CMP_JCC:
            is_byte = self.dec.bit("cj:b", 1850) == 1
            cc = self.dec.uint_bits("cc", 4)
            if not is_byte:
                shape = self.dec.uint_bits("cj:sh", 2)
                if shape == 0:
                    o1: Operand = ImmOp(self._get_imm_expr(role="alu"))
                    o2: Operand = self._get_rm32()
                elif shape == 1:
                    o1 = self._get_r32()
                    o2 = self._get_rm32()
                elif shape == 2:
                    o1 = self._get_mem_op()
                    o2 = self._get_r32()
                else:
                    o1 = self._get_generic_operand()
                    o2 = self._get_generic_operand()
                out.append(Instruction("cmpl", operands=[o1, o2]))
            else:
                o1 = self._get_generic_operand()
                o2 = self._get_generic_operand()
                out.append(Instruction("cmpb", operands=[o1, o2]))
            tgt = self._get_branch_tgt()
            out.append(Instruction("j" + CANONICAL_CC[cc], operands=[MemOp(disp=SymRef(tgt))]))

        elif opcode == OP_M_TEST_JCC:
            r = self._get_r32()
            cc = self.dec.uint_bits("cc", 4)
            tgt = self._get_branch_tgt()
            out.append(Instruction("testl", operands=[r, r]))
            out.append(Instruction("j" + CANONICAL_CC[cc], operands=[MemOp(disp=SymRef(tgt))]))

        elif opcode == OP_M_ZERO_REG:
            if self.dec.bit("zr:xmm", 1850) == 0:
                r = self._get_r32()
                out.append(Instruction("xorl", operands=[r, r]))
            else:
                mn = "xorpd" if self.dec.bit("zr:pd", 1500) == 1 else "xorps"
                xr = REG_BY_CLS_NUM[("XMM", self.dec.uint_bits("xmm", 3))]
                out.append(Instruction(mn, operands=[xr, xr]))

        elif opcode == OP_MOV_RR:
            s_reg = self._get_r32()
            d_reg = self._get_r32_excl(s_reg.num)
            out.append(Instruction("movl", operands=[s_reg, d_reg]))
        elif opcode == OP_MOV_IR:
            out.append(Instruction("movl", operands=[ImmOp(self._get_imm_expr(role="mov")), self._get_r32()]))
        elif opcode == OP_MOV_MR:
            out.append(Instruction("movl", operands=[self._get_mem_op(), self._get_r32()]))
        elif opcode == OP_MOV_RM:
            out.append(Instruction("movl", operands=[self._get_r32(), self._get_mem_op()]))
        elif opcode == OP_MOV_IM:
            out.append(Instruction("movl", operands=[ImmOp(self._get_imm_expr(role="mov")), self._get_mem_op()]))

        elif opcode == OP_ALU_RR:
            alu_id = self.dec.uint_bits("alu", 3)
            mn = ALU_IDX_TO_NAME[alu_id] + "l"
            s_reg = self._get_r32()
            d_reg = self._get_r32_excl(s_reg.num) if alu_id == 6 else self._get_r32()
            out.append(Instruction(mn, operands=[s_reg, d_reg]))
        elif opcode == OP_ALU_IR:
            mn = ALU_IDX_TO_NAME[self.dec.uint_bits("alu", 3)] + "l"
            out.append(Instruction(mn, operands=[ImmOp(self._get_imm_expr(role="alu")), self._get_r32()]))
        elif opcode == OP_ALU_MEM:
            mn = ALU_IDX_TO_NAME[self.dec.uint_bits("alu", 3)] + "l"
            d = self.dec.index("am:dir", 3)
            if d == 0:
                out.append(Instruction(mn, operands=[self._get_mem_op(), self._get_r32()]))
            elif d == 1:
                out.append(Instruction(mn, operands=[self._get_r32(), self._get_mem_op()]))
            else:
                out.append(Instruction(mn, operands=[ImmOp(self._get_imm_expr(role="alu")), self._get_mem_op()]))

        elif opcode == OP_PUSH:
            out.append(Instruction("pushl", operands=[self._get_op32_rim(role="push")]))
        elif opcode == OP_POP:
            out.append(Instruction("popl", operands=[self._get_rm32()]))
        elif opcode == OP_LEA:
            out.append(Instruction("leal", operands=[self._get_mem_op(), self._get_r32()]))
        elif opcode == OP_INC_DEC:
            mn = "decl" if self.dec.bit("id:dec", 1200) == 1 else "incl"
            out.append(Instruction(mn, operands=[self._get_rm32()]))
        elif opcode == OP_JMP_LOOP:
            is_jmp = self.dec.bit("jl:jmp", 450) == 1
            mn = "jmp" if is_jmp else LOOP_LIST[self.dec.uint_bits("lp:k", 2)]
            tgt = self._get_branch_tgt()
            out.append(Instruction(mn, operands=[MemOp(disp=SymRef(tgt))]))
        elif opcode == OP_JCC:
            cc = self.dec.uint_bits("cc", 4)
            tgt = self._get_branch_tgt()
            out.append(Instruction("j" + CANONICAL_CC[cc], operands=[MemOp(disp=SymRef(tgt))]))

        elif opcode == OP_UNARY_32:
            mn = UNARY32_LIST[self.dec.index("u32:k", len(UNARY32_LIST))]
            if mn in ("cltd", "leave"):
                out.append(Instruction(mn))
            else:
                out.append(Instruction(mn, operands=[self._get_rm32()]))

        elif opcode == OP_IMUL:
            k = self.dec.index("im:k", 3)
            if k == 0:
                out.append(Instruction("imull", operands=[self._get_rm32(), self._get_r32()]))
            elif k == 1:
                out.append(Instruction("imull", operands=[ImmOp(self._get_imm_expr(role="alu")), self._get_r32()]))
            else:
                out.append(Instruction("imull", operands=[
                    ImmOp(self._get_imm_expr(role="alu")), self._get_rm32(), self._get_r32()
                ]))

        elif opcode == OP_SHIFT_32:
            mn = SHIFT32_LIST[self.dec.uint_bits("sh:op", 3)]
            ck = self.dec.index("sh:ck", 3)
            if ck == 0:
                cnt_op: Operand = REGISTERS["cl"]
            elif ck == 1:
                cnt_op = ImmOp(IntLit(1))
            else:
                cnt_op = ImmOp(IntLit(self.dec.var_uint("sh:imm")))
            out.append(Instruction(mn, operands=[cnt_op, self._get_rm32()]))

        elif opcode == OP_BYTE_EXT:
            k = self.dec.index("bx:k", 6)
            if k in (0, 1):
                mn = "movzbl" if k == 0 else "movzwl"
                out.append(Instruction(mn, operands=[self._get_generic_operand(), self._get_r32()]))
            elif k in (2, 3, 4):
                mn = ("movb", "addb", "cmpb")[k - 2]
                out.append(Instruction(mn, operands=[self._get_generic_operand(), self._get_generic_operand()]))
            else:
                cc = self.dec.uint_bits("cc", 4)
                out.append(Instruction("set" + CANONICAL_CC[cc], operands=[self._get_generic_operand()]))

        elif opcode == OP_SSE_FPU:
            if self.dec.bit("sf:sse", 700) == 1:
                mn = SSE_SCALAR_LIST[self.dec.index("sse:op", len(SSE_SCALAR_LIST))]
                sops: List[Operand] = []
                for _ in range(2):
                    ok = self.dec.uint_bits("sse:k", 2)
                    if ok == 0:
                        sops.append(REG_BY_CLS_NUM[("XMM", self.dec.uint_bits("xmm", 3))])
                    elif ok == 1:
                        sops.append(self._get_r32())
                    elif ok == 2:
                        sops.append(self._get_mem_op())
                    else:
                        sops.append(self._get_generic_operand())
                out.append(Instruction(mn, operands=sops))
            else:
                mn = FPU_COMMON_LIST[self.dec.index("fpu:op", len(FPU_COMMON_LIST))]
                if mn == "fxch":
                    st = REG_BY_CLS_NUM[("ST", self.dec.uint_bits("fpu:st", 3))]
                    out.append(Instruction("fxch", operands=[st]))
                else:
                    out.append(Instruction(mn, operands=[self._get_mem_op()]))

        elif opcode == OP_T2_GENERIC:
            if self.dec.bit("t2:cat", 1990) == 1:
                mn = UNIVERSAL_MNEMONICS[self.dec.index("t2:mid", len(UNIVERSAL_MNEMONICS))]
            else:
                mn = get_identifier(self.dec, bytearray(), use_lang_model=self.cfg.use_lang_model)
            pfxs: List[str] = []
            if self.dec.bit("t2:hpfx", 1850) == 1:
                npfx = self.dec.var_uint("t2:npfx") + 1
                pfxs = [PREFIX_LIST[self.dec.index("t2:pfx", len(PREFIX_LIST))] for _ in range(npfx)]
            ind = self.dec.bit("t2:ind", 1950) == 1
            nops = self.dec.index("t2:nops", 4)
            gops = [self._get_generic_operand() for _ in range(nops)]
            out.append(Instruction(mn, prefixes=pfxs, operands=gops, indirect=ind))

        else:
            raise CX86DecodeError(f"Unknown CX86 opcode {opcode}")

        self.decoded_insns.extend(out)
        att_lines = [format_instruction_att(ins) for ins in out]
        self.trace.append(
            CX86TraceEntry(
                opcode_name=OPCODE_NAMES[opcode],
                summary=" ; ".join(att_lines),
                expanded_att=att_lines,
            )
        )
        return out

    def decode(self) -> CX86DecodedResult:
        mod = ModuleIR()
        used_names: set = set()

        self.preserve_local_names = self.dec.bit("hdr:pln", 2020) == 1
        self.std_layout = self.dec.bit("hdr:std", 40) == 1
        self.default_main = self.dec.bit("hdr:main", 90) == 1

        if self.std_layout:
            has_ro = self.dec.bit("sh:ro", 750) == 1
            has_da = self.dec.bit("sh:da", 1250) == 1
            has_bs = self.dec.bit("sh:bs", 1450) == 1
            if has_ro:
                mod.get_or_create_section(".rodata")
            if has_da:
                mod.get_or_create_section(".data")
            if has_bs:
                mod.get_or_create_section(".bss")
            mod.get_or_create_section(".text")
        else:
            scnt = self.dec.var_uint("sh:cnt")
            for _ in range(scnt):
                snm = get_string_bytes(self.dec, self.str_hist, use_lang_model=self.cfg.use_lang_model).decode("utf-8")
                sfl = get_string_bytes(self.dec, self.str_hist, use_lang_model=self.cfg.use_lang_model).decode("utf-8")
                snb = self.dec.bit("sh:nb") == 1
                sent = self.dec.var_uint("sh:ent") if self.dec.bit("sh:entnz", 1900) == 1 else 0
                mod.get_or_create_section(snm, flags=sfl, nobits=snb, entsize=sent)

        if self.default_main:
            self.code_syms.append("main")
            used_names.add("main")
            mod.ensure_sym_meta("main").binding = "global"

        ncode_rem = self.dec.var_uint("st:ncode")
        for _ in range(ncode_rem):
            self.code_syms.append(self._get_sym_meta_and_name(True, mod, "L", len(self.code_syms), used_names))

        has_any_data_sec = any(not ("x" in s.flags and not s.nobits) for s in mod.sections)
        if has_any_data_sec:
            ndata = self.dec.var_uint("st:ndata")
            for _ in range(ndata):
                self.data_syms.append(self._get_sym_meta_and_name(False, mod, "D", len(self.data_syms), used_names))

        nabi = self.dec.var_uint("st:nabi")
        prev_abi_idx = 0
        for _ in range(nabi):
            cur_idx = prev_abi_idx + self.dec.var_uint("st:abid")
            prev_abi_idx = cur_idx + 1
            ename = STD_ABI_SYMBOLS[cur_idx]
            used_names.add(ename)
            emeta = mod.ensure_sym_meta(ename)
            emeta.binding = "global"
            if self.dec.bit("st:esp", 2020) == 1:
                if self.dec.bit("st:ewk") == 1:
                    emeta.binding = "weak"
                if self.dec.bit("st:ehd") == 1:
                    emeta.visibility = "hidden"
            self.ext_syms.append(ename)

        if self.dec.bit("st:hcust", 1980) == 1:
            ncust = self.dec.var_uint("st:ncust") + 1
            for _ in range(ncust):
                ename = get_identifier(self.dec, self.str_hist, use_lang_model=self.cfg.use_lang_model)
                used_names.add(ename)
                emeta = mod.ensure_sym_meta(ename)
                emeta.binding = "global"
                if self.dec.bit("st:esp", 2020) == 1:
                    if self.dec.bit("st:ewk") == 1:
                        emeta.binding = "weak"
                    if self.dec.bit("st:ehd") == 1:
                        emeta.visibility = "hidden"
                self.ext_syms.append(ename)

        self._resolve_unnamed_symbols(mod, used_names)
        self.all_syms = self.code_syms + self.data_syms + self.ext_syms

        code_cursor = 0
        data_cursor = 0
        num_code_secs = sum(1 for s in mod.sections if ("x" in s.flags and not s.nobits))

        for sec in mod.sections:
            is_code = "x" in sec.flags and not sec.nobits
            if not is_code:
                nitems = self.dec.var_uint("ds:nitems")
                rem_sec_data_lbls = len(self.data_syms) - data_cursor
                for _ in range(nitems):
                    if rem_sec_data_lbls == 0:
                        nlbl = 0
                    else:
                        nlbl = 1 if self.dec.bit("ds:lbl1", 350) == 1 else self.dec.var_uint("ds:lbln")
                        rem_sec_data_lbls -= nlbl
                    for _ in range(nlbl):
                        sec.items.append(LabelDef(self.data_syms[data_cursor]))
                        data_cursor += 1
                    if sec.nobits and self.dec.bit("bss:sp", 150) == 1:
                        if self.dec.bit("bss:m4", 400) == 1:
                            sz = self.dec.var_uint("bss:w") * 4
                        else:
                            sz = self.dec.var_uint("bss:b")
                        sec.items.append(DataDirective(kind="space", values=[IntLit(sz), 0]))
                    else:
                        sec.items.append(self._decode_data_directive())

                if rem_sec_data_lbls > 0:
                    if self.dec.bit("ds:eofl", 2000) == 1:
                        ecnt = self.dec.var_uint("ds:eoflc") + 1
                        for _ in range(ecnt):
                            sec.items.append(LabelDef(self.data_syms[data_cursor]))
                            data_cursor += 1
            else:
                has_inline_data = self.dec.bit("cs:hdata", 2030) == 1
                self.mru = list(INIT_MRU_R32)
                self.data_mru = list(range(len(self.data_syms)))
                self.prev_op = 0
                self.prev2_op = 0
                self.cur_lbl = code_cursor
                self.decoded_insns = []

                if not has_inline_data:
                    total_ops = self.dec.var_uint("cs:ntot")
                    sec_code_lbl_total = (
                        self.dec.var_uint("cs:scl") if num_code_secs > 1 else len(self.code_syms)
                    )
                    trailing_lbls = 0
                    if sec_code_lbl_total > 0 and self.dec.bit("cs:eofl", 2020) == 1:
                        trailing_lbls = self.dec.var_uint("cs:eoflc") + 1
                    inline_lbls_rem = sec_code_lbl_total - trailing_lbls

                    for op_idx in range(total_ops):
                        rem_slots = total_ops - op_idx
                        nlbl = 0
                        if inline_lbls_rem > 0:
                            if rem_slots == 1:
                                nlbl = inline_lbls_rem
                            else:
                                if op_idx == 0:
                                    has_l = self.dec.bit("cs:hl0", 40) == 1
                                else:
                                    p0_12 = max(32, min(4064, int(round(4096.0 * (1.0 - inline_lbls_rem / rem_slots)))))
                                    has_l = self.dec.bit_exact(p0_12) == 1
                                if has_l:
                                    if inline_lbls_rem == 1 or self.dec.bit("cs:l1", 50) == 1:
                                        nlbl = 1
                                    else:
                                        nlbl = 2 + self.dec.index("cs:lm", inline_lbls_rem - 1)
                            inline_lbls_rem -= nlbl
                            for _ in range(nlbl):
                                sec.items.append(LabelDef(self.code_syms[code_cursor]))
                                code_cursor += 1
                            self.cur_lbl = code_cursor

                        sec.items.extend(self._decode_cx86_op())

                    for _ in range(trailing_lbls):
                        sec.items.append(LabelDef(self.code_syms[code_cursor]))
                        code_cursor += 1
                else:
                    nseg = self.dec.var_uint("cs:nseg")
                    for _ in range(nseg):
                        nlbl = self.dec.var_uint("cs:slbl")
                        for _ in range(nlbl):
                            sec.items.append(LabelDef(self.code_syms[code_cursor]))
                            code_cursor += 1
                        self.cur_lbl = code_cursor
                        if self.dec.bit("cs:is_ins", 1024) == 0:
                            sec.items.append(self._decode_data_directive())
                        else:
                            ncx = self.dec.var_uint("cs:ncx") + 1
                            for _ in range(ncx):
                                sec.items.extend(self._decode_cx86_op())
                    trailing_lbls = self.dec.var_uint("cs:teofl")
                    for _ in range(trailing_lbls):
                        sec.items.append(LabelDef(self.code_syms[code_cursor]))
                        code_cursor += 1

        return CX86DecodedResult(
            module=mod,
            raw_bits=self.raw_bits,
            preserve_local_names=self.preserve_local_names,
            trace=self.trace,
        )


def format_module_att(mod: ModuleIR) -> str:
    lines: List[str] = []

    def _fmt_expr(e: Expr) -> str:
        if isinstance(e, IntLit):
            return str(e.value)
        if isinstance(e, SymRef):
            return e.name
        if isinstance(e, BinOp):
            return f"{_fmt_expr(e.left)}{e.op}{_fmt_expr(e.right)}"
        return str(e)

    defined_syms = {
        it.name
        for sec in mod.sections
        for it in sec.items
        if isinstance(it, LabelDef)
    }

    globl_defined = [s for s, m in mod.sym_meta.items() if s in defined_syms and m.binding == "global"]
    weak_syms = [s for s, m in mod.sym_meta.items() if m.binding == "weak"]
    hidden_syms = [s for s, m in mod.sym_meta.items() if m.visibility == "hidden"]

    standard_sections = {
        ".text": ("ax", False),
        ".data": ("aw", False),
        ".bss": ("aw", True),
        ".rodata": ("a", False),
    }
    emitted_meta = False
    for sec in mod.sections:
        std_attrs = standard_sections.get(sec.name)
        if std_attrs is not None and sec.flags == std_attrs[0] and sec.nobits == std_attrs[1] and sec.entsize == 0:
            lines.append(".section .rodata" if sec.name == ".rodata" else sec.name)
        elif sec.entsize:
            sec_type = "@nobits" if sec.nobits else "@progbits"
            lines.append(f'.section {sec.name}, "{sec.flags}", {sec_type}, {sec.entsize}')
        else:
            nb_part = ", @nobits" if sec.nobits else ""
            lines.append(f'.section {sec.name}, "{sec.flags}"{nb_part}')

        if sec.name == ".text" and not emitted_meta:
            if globl_defined:
                lines.append(f".globl {', '.join(globl_defined)}")
            for ws in weak_syms:
                lines.append(f".weak {ws}")
            for hs in hidden_syms:
                lines.append(f".hidden {hs}")
            emitted_meta = True

        for it in sec.items:
            if isinstance(it, LabelDef):
                lines.append(f"{it.name}:")
            elif isinstance(it, Instruction):
                lines.append("    " + format_instruction_att(it))
            elif isinstance(it, DataDirective):
                k = it.kind
                if k in ("asciz", "ascii"):
                    s_lits = ", ".join(encode_escaped_string(b) for b in it.values)  # type: ignore[arg-type]
                    lines.append(f"    .{k} {s_lits}")
                elif k in ("byte", "word", "long", "quad"):
                    e_lits = ", ".join(_fmt_expr(v) for v in it.values)  # type: ignore[arg-type]
                    lines.append(f"    .{k} {e_lits}")
                elif k in ("float", "double"):
                    f_lits = ", ".join(str(v) for v in it.values)
                    lines.append(f"    .{k} {f_lits}")
                elif k == "space":
                    sz_s = _fmt_expr(it.values[0])  # type: ignore[arg-type]
                    fill_v = int(it.values[1] or 0)  # type: ignore[arg-type]
                    if fill_v == 0:
                        lines.append(f"    .space {sz_s}")
                    else:
                        lines.append(f"    .space {sz_s}, {fill_v}")
                elif k in ("balign", "p2align"):
                    al_s = _fmt_expr(it.values[0])  # type: ignore[arg-type]
                    if it.values[1] is None:
                        lines.append(f"    .{k} {al_s}")
                    else:
                        lines.append(f"    .{k} {al_s}, {int(it.values[1])}")  # type: ignore[arg-type]
        lines.append("")

    if not emitted_meta:
        if globl_defined:
            lines.insert(0, f".globl {', '.join(globl_defined)}")
        for ws in weak_syms:
            lines.insert(0, f".weak {ws}")
        for hs in hidden_syms:
            lines.insert(0, f".hidden {hs}")

    return "\n".join(lines).rstrip() + "\n"


def decode_cx86_to_att(blob: bytes, config: CX86Config = DEFAULT_CONFIG) -> str:
    res = CX86Decoder(blob, config=config).decode()
    return format_module_att(res.module)


def decode_cx86_to_x86(blob: bytes, config: CX86Config = DEFAULT_CONFIG) -> EncodedModule:
    res = CX86Decoder(blob, config=config).decode()
    return X86Encoder(res.module).encode()
