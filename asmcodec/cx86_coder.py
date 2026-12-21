"""CX86-v3 Research Encoder (`exp/v3-research`): Ablation & Combination Testbed.

Supports independent toggling of all 5 research compaction ideas:
  - `use_lang_model`: Universal static RO/EN/C-stdio Order-1 bigram predictor for strings
  - `use_array_delta`: Arithmetic-progression & delta coding for `.long`/`.float` arrays
  - `use_sgd_mixer`: True Online-SGD PAQ8 logistic mixer across 4 contexts (opcodes & mem modes)
  - `use_expr_regfree`: Register-free accumulator expressions (`M_LOAD_CMP_JCC` + implicit `%eax`)
  - `use_semantic`: Safe functional-equivalence peephole canonicalization (preserves runtime behavior)
"""

from __future__ import annotations
from dataclasses import dataclass, field
import struct
from typing import Callable, Dict, List, Optional, Set, Tuple, Union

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
from .cx86_bitstream import StreamEncoder
from .cx86_isa import (
    DATA_ALIGN,
    DATA_ASCII,
    DATA_ASCIZ,
    DATA_DOUBLE,
    DATA_FLOAT,
    DATA_LONG,
    DATA_SMALL,
    DATA_SPACE,
    IDENT_CHAR_TO_IDX,
    MEM_BASE_DISP,
    MEM_EBP_SLOT,
    MEM_ESP_SLOT,
    MEM_FULL_GEN,
    MEM_REG_IND,
    MEM_SYM_DIRECT,
    MEM_SYM_INDEX4,
    MEM_SYM_OFFSET,
    MNEMONIC_TO_IDX,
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
    STD_ABI_SYM_TO_IDX,
)
from .parser import REGISTERS, eval_expr, parse_att_assembly
from .x86_encoder import X86Encoder, _default_common_align, _pack_float_literal
from .x86_isa import ALU_OPS, COND_CODES

UNARY32_LIST = ["negl", "notl", "mull", "divl", "idivl", "imull", "cltd", "leave"]
UNARY32_TO_IDX = {m: i for i, m in enumerate(UNARY32_LIST)}

LOOP_LIST = ["loop", "loope", "loopne", "jecxz"]
LOOP_TO_IDX = {"loop": 0, "loope": 1, "loopz": 1, "loopne": 2, "loopnz": 2, "jecxz": 3}

SHIFT32_LIST = ["shll", "shrl", "sarl", "sall", "rcll", "rcrl", "roll", "rorl"]
SHIFT32_TO_IDX = {m: i for i, m in enumerate(SHIFT32_LIST)}

SSE_SCALAR_LIST = [
    "movss", "movsd", "addss", "addsd", "subss", "subsd",
    "mulss", "mulsd", "divss", "divsd", "sqrtss", "sqrtsd",
    "maxss", "minss", "ucomiss", "ucomisd",
    "cvtss2sd", "cvtsd2ss", "cvtsi2ss", "cvtsi2sd", "cvttss2si", "cvttsd2si",
    "xorps", "xorpd", "movd",
]
SSE_SCALAR_TO_IDX = {m: i for i, m in enumerate(SSE_SCALAR_LIST)}

FPU_COMMON_LIST = ["flds", "fldl", "fstps", "fstpl", "fildl", "fxch"]
FPU_COMMON_TO_IDX = {m: i for i, m in enumerate(FPU_COMMON_LIST)}

PREFIX_LIST = ["rep", "repe", "repz", "repne", "repnz", "lock"]
PREFIX_TO_IDX = {p: i for i, p in enumerate(PREFIX_LIST)}

REG_CLASSES = ["R32", "R8", "R16", "XMM", "ST", "SEG", "MMX"]
REG_CLS_TO_IDX = {c: i for i, c in enumerate(REG_CLASSES)}

INIT_MRU_R32: List[int] = [0, 1, 2, 3, 5, 6, 7, 4]

C_FMT_TOKENS: List[bytes] = [
    b"d", b"ld", b"u", b"lu", b"s", b"g", b"f", b"c",
    b"x", b"lld", b"llu", b"08x", b"hu", b"lf", b"09u", b"06x",
]
_C_FMT_MATCH_ORDER: List[Tuple[bytes, int]] = sorted(
    [(tok, idx) for idx, tok in enumerate(C_FMT_TOKENS)],
    key=lambda x: (-len(x[0]), x[1]),
)
_PURE_FMT_MAP: Dict[bytes, int] = {b"%" + tok: idx for idx, tok in enumerate(C_FMT_TOKENS)}

STR_GRP_A = b" eaitnro"
STR_GRP_B = b"slcudmp%=,.-012:"
STR_GRP_C = b"3456789bfghjkqvwxyz+*/()<>!_?\n\t\""
STR_MAP_A = {b: i for i, b in enumerate(STR_GRP_A)}
STR_MAP_B = {b: i for i, b in enumerate(STR_GRP_B)}
STR_MAP_C = {b: i for i, b in enumerate(STR_GRP_C)}

# Universal Static Order-1 Bigram Table (General Latin / RO / EN / C-stdio text, 8 followers each)
UNIVERSAL_BIGRAMS: Dict[int, bytes] = {
    ord(" "): b"%aeiscpd",
    ord("a"): b" rtnlsci",
    ord("e"): b" rsnatlc",
    ord("i"): b" ntsreac",
    ord("o"): b"rnus ltm",
    ord("u"): b"lnrt sma",
    ord("t"): b"eiar ouh",
    ord("n"): b" teuadci",
    ord("r"): b"eaio utn",
    ord("s"): b"eait uco",
    ord("l"): b"eai uodl",
    ord("c"): b"aeiout r",
    ord("d"): b"eia ourt",
    ord("m"): b"aei uobp",
    ord("p"): b"erao iul",
    ord("b"): b"aeiuorl ",
    ord("f"): b"aeioru t",
    ord("g"): b"aeiour h",
    ord("v"): b"aeiorul ",
    ord("0"): b" 012345.",
    ord("1"): b"0 12345.",
    ord("-"): b" 102345>",
}
UNIVERSAL_BIGRAM_MAPS: Dict[int, Dict[int, int]] = {
    k: {b: i for i, b in enumerate(v)} for k, v in UNIVERSAL_BIGRAMS.items()
}


@dataclass(frozen=True)
class CX86Config:
    use_lang_model: bool = True
    use_array_delta: bool = True
    use_sgd_mixer: bool = True
    use_expr_regfree: bool = True
    use_semantic: bool = False


DEFAULT_CONFIG = CX86Config(
    use_lang_model=True,
    use_array_delta=True,
    use_sgd_mixer=False,
    use_expr_regfree=False,
    use_semantic=False,
)


def _build_opcode_tree_priors() -> Dict[int, int]:
    w = [
        8, 16, 18, 4, 12, 4, 9, 5,
        8, 14, 10, 8, 7, 9, 6, 6,
        3, 4, 2, 3, 3, 4, 4, 3,
        3, 4, 3, 2, 3, 3, 5, 3,
    ]
    priors: Dict[int, int] = {}
    for depth in range(5):
        span = 1 << (5 - depth)
        half = span >> 1
        for idx_in_lvl in range(1 << depth):
            node = (1 << depth) + idx_in_lvl
            lo = idx_in_lvl * span
            w0 = sum(w[lo : lo + half])
            w1 = sum(w[lo + half : lo + span])
            p0 = int(round(2048.0 * w0 / max(1, w0 + w1)))
            priors[node] = max(200, min(1850, p0))
    return priors


OPCODE_ROOT_PRIORS: Dict[int, int] = _build_opcode_tree_priors()


def build_target_order(cur_lbl: int, total_lbls: int) -> List[int]:
    if total_lbls <= 1:
        return list(range(total_lbls))
    order: List[int] = []
    seen: Set[int] = set()
    for c in (cur_lbl % total_lbls, (cur_lbl - 1) % total_lbls, total_lbls - 1, (cur_lbl + 1) % total_lbls, (cur_lbl - 2) % total_lbls):
        if 0 <= c < total_lbls and c not in seen:
            seen.add(c)
            order.append(c)
    for c in range(total_lbls):
        if c not in seen:
            order.append(c)
    return order


# ---------------------------------------------------------------------------
# Idea 3: Safe Semantic Peephole Canonicalization (Preserves Functional Behavior)
# ---------------------------------------------------------------------------

_CLOBBERS_ALL_FLAGS = {
    "cmpl", "cmpb", "cmpw", "testl", "testb", "testw",
    "addl", "subl", "xorl", "andl", "orl", "imull",
    "call", "ret", "leave", "jmp",
}
_NO_CF_JCC = {"je", "jz", "jne", "jnz", "js", "jns", "jle", "jng", "jg", "jnle"}
_READS_CF = {"adcl", "sbbl", "rcll", "rcrl", "jc", "jnc", "jb", "jnae", "jae", "jnb", "ja", "jnbe", "jbe", "jna"}


def canonicalize_module_semantic(mod: ModuleIR, equ_map: Dict[str, EquDef], sym_pos: Dict[str, Tuple[str, int]], item_off: Dict[Tuple[str, int], int]) -> ModuleIR:
    """Apply safe, behavior-preserving x86-32 peephole canonicalizations."""
    new_mod = ModuleIR(
        sections=[], equs=list(mod.equs), commons=list(mod.commons), sym_meta=dict(mod.sym_meta)
    )
    for sec in mod.sections:
        new_sec = SectionIR(
            name=sec.name, flags=sec.flags, nobits=sec.nobits, items=[], entsize=sec.entsize
        )
        if not ("x" in sec.flags and not sec.nobits):
            new_sec.items = list(sec.items)
            new_mod.sections.append(new_sec)
            continue

        items = sec.items
        n = len(items)
        for idx, it in enumerate(items):
            if not isinstance(it, Instruction) or it.prefixes or it.indirect:
                new_sec.items.append(it)
                continue

            nxt = items[idx + 1] if idx + 1 < n else None
            nxt_mn = nxt.mnemonic if isinstance(nxt, Instruction) else None

            # 1. `movl $0, %reg` -> `xorl %reg, %reg` when next insn clobbers all flags or is `int $0x80`
            if (
                it.mnemonic == "movl" and len(it.operands) == 2
                and isinstance(it.operands[0], ImmOp)
                and isinstance(it.operands[1], RegOp) and it.operands[1].cls == "R32"
            ):
                rv = eval_expr(it.operands[0].expr, sym_pos, item_off, equ_map)
                if rv.is_const and rv.const == 0 and (nxt_mn in _CLOBBERS_ALL_FLAGS or nxt_mn == "int"):
                    new_sec.items.append(Instruction("xorl", operands=[it.operands[1], it.operands[1]], line_no=it.line_no))
                    continue

            # 2. `cmpl $0, %reg` before ZF/SF-only Jcc -> `testl %reg, %reg`
            if (
                it.mnemonic == "cmpl" and len(it.operands) == 2
                and isinstance(it.operands[0], ImmOp)
                and isinstance(it.operands[1], RegOp) and it.operands[1].cls == "R32"
                and nxt_mn in _NO_CF_JCC
            ):
                rv = eval_expr(it.operands[0].expr, sym_pos, item_off, equ_map)
                if rv.is_const and rv.const == 0:
                    new_sec.items.append(Instruction("testl", operands=[it.operands[1], it.operands[1]], line_no=it.line_no))
                    continue

            # 3. `addl $1, %r` / `subl $1, %r` -> `incl %r` / `decl %r` when CF is not read next
            if (
                it.mnemonic in ("addl", "subl") and len(it.operands) == 2
                and isinstance(it.operands[0], ImmOp)
                and isinstance(it.operands[1], RegOp) and it.operands[1].cls == "R32"
                and nxt_mn not in _READS_CF
            ):
                rv = eval_expr(it.operands[0].expr, sym_pos, item_off, equ_map)
                if rv.is_const and rv.const == 1:
                    new_sec.items.append(Instruction("incl" if it.mnemonic == "addl" else "decl", operands=[it.operands[1]], line_no=it.line_no))
                    continue

            new_sec.items.append(it)
        new_mod.sections.append(new_sec)
    return new_mod


# ---------------------------------------------------------------------------
# String Compressor (with toggleable Idea 2: Universal Static Bigram LM)
# ---------------------------------------------------------------------------

def _find_best_lz_match(hist: bytearray, target: bytes, pos: int) -> Tuple[int, int]:
    hlen = len(hist)
    rem = len(target) - pos
    if hlen < 3 or rem < 3:
        return 0, 0
    max_l = min(64, rem, hlen)
    best_l = 0
    best_dist = 0
    sub3 = target[pos : pos + 3]
    search_pos = hist.rfind(sub3)
    trials = 0
    while search_pos >= 0 and trials < 16:
        trials += 1
        lim = min(max_l, hlen - search_pos)
        l = 3
        while l < lim and hist[search_pos + l] == target[pos + l]:
            l += 1
        dist = hlen - search_pos
        if l > best_l:
            best_l = l
            best_dist = dist
            if best_l == max_l:
                break
        search_pos = hist.rfind(sub3, 0, search_pos)
    if best_l >= 4 or (best_l == 3 and best_dist <= 32):
        return best_dist, best_l
    return 0, 0


def put_string_bytes(
    enc: StreamEncoder,
    data: bytes,
    str_hist: bytearray,
    strip_nl_mode: bool = False,
    use_lang_model: bool = True,
) -> None:
    if strip_nl_mode:
        has_nl = data.endswith(b"\n")
        enc.bit("str:nl", 1 if has_nl else 0, 550)
        core = data[:-1] if has_nl else data
        if core in _PURE_FMT_MAP:
            enc.bit("str:pfmt", 1, 1300)
            enc.uint_bits("str:pfid", _PURE_FMT_MAP[core], 4)
            str_hist.extend(core)
            if has_nl:
                str_hist.append(0x0A)
            return
        enc.bit("str:pfmt", 0, 1300)
    else:
        has_nl = False
        core = data

    enc.var_uint("str:len", len(core))
    pos = 0
    n = len(core)
    while pos < n:
        if len(str_hist) >= 3 and (n - pos) >= 3:
            dist, length = _find_best_lz_match(str_hist, core, pos)
            if length >= 3:
                enc.bit("str:lz", 1, 1750)
                enc.index("str:lzd", dist - 1, len(str_hist))
                enc.var_uint("str:lzl", length - 3)
                str_hist.extend(core[pos : pos + length])
                pos += length
                continue
            enc.bit("str:lz", 0, 1750)

        prev_b = core[pos - 1] if pos > 0 else 0
        if prev_b == 0x25:
            matched_idx = -1
            matched_tok = b""
            tail = core[pos:]
            for tok, tidx in _C_FMT_MATCH_ORDER:
                if tail.startswith(tok):
                    matched_idx = tidx
                    matched_tok = tok
                    break
            if matched_idx >= 0:
                enc.bit("str:cfmt", 1, 200)
                enc.uint_bits("str:cfid", matched_idx, 4)
                str_hist.extend(matched_tok)
                pos += len(matched_tok)
                continue
            enc.bit("str:cfmt", 0, 200)

        b = core[pos]
        if prev_b in (0x2C, 0x3D, 0x3A):
            if b == 0x20:
                enc.bit("str:psp", 1, 300)
                str_hist.append(b)
                pos += 1
                continue
            enc.bit("str:psp", 0, 300)

        if 0xC2 <= prev_b <= 0xDF:
            if 0x80 <= b <= 0xBF:
                enc.bit("str:u8c", 1, 40)
                enc.uint_bits("str:u8lo", b - 0x80, 6)
                str_hist.append(b)
                pos += 1
                continue
            enc.bit("str:u8c", 0, 40)

        # Idea 2: Universal Static Order-1 Bigram Predictor (RO / EN / C-stdio)
        if use_lang_model and prev_b in UNIVERSAL_BIGRAM_MAPS:
            bmap = UNIVERSAL_BIGRAM_MAPS[prev_b]
            if b in bmap:
                enc.bit("str:bi", 1, 800)
                enc.uint_bits_mix("str:bir", str(prev_b), bmap[b], 3)
                str_hist.append(b)
                pos += 1
                continue
            enc.bit("str:bi", 0, 800)

        pcls = "sp" if prev_b in (0, 0x20, 0x0A) else ("al" if (97 <= prev_b <= 122) else "ot")
        if b in STR_MAP_A:
            enc.bit_mix((f"str:ga:{pcls}", f"str:gab:{prev_b}"), 1, 900)
            enc.uint_bits_mix("str:ca", str(prev_b), STR_MAP_A[b], 3)
        elif b in STR_MAP_B:
            enc.bit_mix((f"str:ga:{pcls}", f"str:gab:{prev_b}"), 0, 900)
            enc.bit("str:gb", 1, 900)
            enc.uint_bits_mix("str:cb", pcls, STR_MAP_B[b], 4)
        elif b in STR_MAP_C:
            enc.bit_mix((f"str:ga:{pcls}", f"str:gab:{prev_b}"), 0, 900)
            enc.bit("str:gb", 0, 900)
            enc.bit("str:gc", 1, 800)
            enc.uint_bits("str:cc", STR_MAP_C[b], 5)
        elif 65 <= b <= 90:
            enc.bit_mix((f"str:ga:{pcls}", f"str:gab:{prev_b}"), 0, 900)
            enc.bit("str:gb", 0, 900)
            enc.bit("str:gc", 0, 800)
            enc.bit("str:gd", 1, 750)
            enc.index("str:up", b - 65, 26)
        else:
            enc.bit_mix((f"str:ga:{pcls}", f"str:gab:{prev_b}"), 0, 900)
            enc.bit("str:gb", 0, 900)
            enc.bit("str:gc", 0, 800)
            enc.bit("str:gd", 0, 750)
            enc.uint_bits("str:raw", b, 8)

        str_hist.append(b)
        pos += 1

    if strip_nl_mode and has_nl:
        str_hist.append(0x0A)


def put_identifier(enc: StreamEncoder, name: str, str_hist: bytearray, use_lang_model: bool = True) -> None:
    raw = name.encode("utf-8")
    all_alpha = all(chr(b) in IDENT_CHAR_TO_IDX for b in raw) and 1 <= len(raw) <= 32
    if all_alpha:
        enc.bit("id:fast", 1, 450)
        enc.var_uint("id:flen", len(raw) - 1)
        for ch in name:
            idx = IDENT_CHAR_TO_IDX[ch]
            if idx < 8:
                enc.bit("id:t8", 1, 850)
                enc.uint_bits("id:c8", idx, 3)
            else:
                enc.bit("id:t8", 0, 850)
                enc.index("id:c24", idx - 8, 24)
    else:
        enc.bit("id:fast", 0, 450)
        put_string_bytes(enc, raw, str_hist, strip_nl_mode=False, use_lang_model=use_lang_model)


@dataclass
class SymTablePlan:
    code_syms: List[str] = field(default_factory=list)
    data_syms: List[str] = field(default_factory=list)
    ext_syms: List[str] = field(default_factory=list)
    abi_ext_syms: List[str] = field(default_factory=list)
    custom_ext_syms: List[str] = field(default_factory=list)
    code_idx: Dict[str, int] = field(default_factory=dict)
    data_idx: Dict[str, int] = field(default_factory=dict)
    ext_idx: Dict[str, int] = field(default_factory=dict)
    all_syms: List[str] = field(default_factory=list)
    all_idx: Dict[str, int] = field(default_factory=dict)


@dataclass
class CodeEncoderState:
    enc: StreamEncoder
    mru: List[int]
    data_mru: List[int]
    prev_op: int
    prev2_op: int = 0
    cur_lbl: int = 0

    def clone(self) -> "CodeEncoderState":
        return CodeEncoderState(self.enc.clone(), list(self.mru), list(self.data_mru), self.prev_op, self.prev2_op, self.cur_lbl)


CX86OpEmitter = Callable[[CodeEncoderState], None]


class CX86Coder:
    """Dynamic CX86-v3 compact machine code encoder."""

    def __init__(
        self,
        module: ModuleIR,
        preserve_local_names: bool = False,
        raw_bits: bool = False,
        config: CX86Config = DEFAULT_CONFIG,
    ) -> None:
        self.preserve_local_names = preserve_local_names
        self.raw_bits = raw_bits
        self.cfg = config

        x86_enc = X86Encoder(module)
        self.x86_result = x86_enc.encode()
        self.equ_map: Dict[str, EquDef] = x86_enc.equ_map
        self.sym_positions = x86_enc.sym_positions
        self.item_offsets = x86_enc.item_offsets

        if self.cfg.use_semantic:
            self.module = canonicalize_module_semantic(module, self.equ_map, self.sym_positions, self.item_offsets)
        else:
            self.module = module
        self.module = self._materialize_local_commons(self.module)

    def _materialize_local_commons(self, mod: ModuleIR) -> ModuleIR:
        """Turn local `.comm`/`.lcomm` allocations into explicit `.bss` items.

        GNU as places local commons at the end of `.bss` in source order; encoding
        them as ordinary alignment/space items lets the compact stream preserve
        `.bss` size, alignment, and local label addresses without extra format bits.
        """
        local = [c for c in mod.commons if c.is_local]
        if not local:
            return mod
        new_sections: List[SectionIR] = []
        added = False
        for sec in mod.sections:
            if sec.name != ".bss":
                new_sections.append(sec)
                continue
            items = list(sec.items)
            for common in local:
                size = self._eval(common.size_expr).const
                if size < 0:
                    raise ValueError(f"Line {common.line_no}: Negative local common size {size}")
                if common.align_expr is not None:
                    align = self._eval(common.align_expr).const
                elif common.is_lcomm:
                    align = _default_common_align(size, 8)
                else:
                    align = 1
                if align < 0:
                    raise ValueError(f"Line {common.line_no}: Negative common alignment {align}")
                if align and (align & (align - 1)):
                    align = 1 << (align - 1).bit_length()
                if align > 1:
                    items.append(DataDirective(kind="balign", values=[IntLit(align), None], line_no=common.line_no))
                items.append(LabelDef(common.name, line_no=common.line_no))
                items.append(DataDirective(kind="space", values=[IntLit(size), 0], line_no=common.line_no))
            new_sections.append(
                SectionIR(
                    name=sec.name, flags=sec.flags, nobits=sec.nobits,
                    items=items, entsize=sec.entsize,
                )
            )
            added = True
        if not added:
            return mod
        return ModuleIR(
            sections=new_sections,
            equs=mod.equs,
            commons=[c for c in mod.commons if not c.is_local],
            sym_meta=mod.sym_meta,
        )

    def _eval(self, expr: Optional[Expr]) -> RelocValue:
        if expr is None:
            return RelocValue(0)
        return eval_expr(expr, self.sym_positions, self.item_offsets, self.equ_map)

    def _canon_insn_key(self, insn: Instruction) -> tuple:
        m = insn.mnemonic
        ops_k = []
        for op in insn.operands:
            if isinstance(op, RegOp):
                ops_k.append(("R", op.cls, op.num))
            elif isinstance(op, ImmOp):
                rv = self._eval(op.expr)
                ops_k.append(("I", rv.pos_sym, rv.const))
            elif isinstance(op, MemOp):
                rv = self._eval(op.disp) if op.disp is not None else RelocValue(0)
                ops_k.append((
                    "M",
                    rv.pos_sym,
                    rv.const,
                    (op.base.cls, op.base.num) if op.base else None,
                    (op.index.cls, op.index.num) if op.index else None,
                    op.scale,
                    op.seg.name if op.seg else None,
                ))
        return (m, tuple(insn.prefixes), insn.indirect, tuple(ops_k))

    def _collect_referenced_symbols(self) -> Set[str]:
        refs: Set[str] = set()
        for sec in self.module.sections:
            for item in sec.items:
                if isinstance(item, DataDirective) and item.kind in ("byte", "word", "long", "quad"):
                    for ve in item.values:
                        assert isinstance(ve, Expr)
                        rv = self._eval(ve)
                        if rv.pos_sym:
                            refs.add(rv.pos_sym)
                elif isinstance(item, Instruction):
                    for op in item.operands:
                        if isinstance(op, ImmOp):
                            rv = self._eval(op.expr)
                            if rv.pos_sym:
                                refs.add(rv.pos_sym)
                        elif isinstance(op, MemOp) and op.disp is not None:
                            rv = self._eval(op.disp)
                            if rv.pos_sym:
                                refs.add(rv.pos_sym)
        return refs

    def _is_standard_sections_layout(self) -> bool:
        expected = {
            ".text": ("ax", False),
            ".data": ("aw", False),
            ".rodata": ("a", False),
            ".bss": ("aw", True),
        }
        seen = set()
        for sec in self.module.sections:
            if sec.name not in expected or sec.name in seen:
                return False
            flags, nobits = expected[sec.name]
            if sec.flags != flags or sec.nobits != nobits or sec.entsize != 0:
                return False
            seen.add(sec.name)
        return ".text" in seen

    def _ordered_sections(self, std_layout: bool) -> List[SectionIR]:
        if not std_layout:
            return list(self.module.sections)
        by_name = {s.name: s for s in self.module.sections}
        order = []
        for nm in (".rodata", ".data", ".bss", ".text"):
            if (nm in by_name and len(by_name[nm].items) > 0) or (nm == ".text" and nm in by_name):
                order.append(by_name[nm])
        return order

    def _keep_label(self, name: str, referenced: Set[str]) -> bool:
        if self.preserve_local_names:
            return True
        if name in referenced:
            return True
        meta = self.module.sym_meta.get(name)
        if meta and (meta.binding != "local" or meta.visibility != "default"):
            return True
        return False

    def _build_sym_plan(self, sections: List[SectionIR], referenced: Set[str]) -> SymTablePlan:
        plan = SymTablePlan()
        defined: Set[str] = set()

        for sec in sections:
            is_code = "x" in sec.flags and not sec.nobits
            for item in sec.items:
                if isinstance(item, LabelDef):
                    if not self._keep_label(item.name, referenced):
                        continue
                    defined.add(item.name)
                    if is_code:
                        plan.code_idx[item.name] = len(plan.code_syms)
                        plan.code_syms.append(item.name)
                    else:
                        plan.data_idx[item.name] = len(plan.data_syms)
                        plan.data_syms.append(item.name)

        raw_exts: Set[str] = set()
        for r in referenced:
            if r not in defined and r not in self.equ_map:
                raw_exts.add(r)
        for sname, meta in self.module.sym_meta.items():
            if sname not in defined and sname not in self.equ_map and meta.binding in ("global", "weak"):
                raw_exts.add(sname)

        abi_exts = sorted([s for s in raw_exts if s in STD_ABI_SYM_TO_IDX], key=lambda x: STD_ABI_SYM_TO_IDX[x])
        cust_exts = sorted([s for s in raw_exts if s not in STD_ABI_SYM_TO_IDX])
        plan.abi_ext_syms = abi_exts
        plan.custom_ext_syms = cust_exts
        plan.ext_syms = abi_exts + cust_exts
        plan.ext_idx = {s: i for i, s in enumerate(plan.ext_syms)}

        plan.all_syms = plan.code_syms + plan.data_syms + plan.ext_syms
        plan.all_idx = {s: i for i, s in enumerate(plan.all_syms)}
        return plan

    # -----------------------------------------------------------------------
    # Register, Symbol, Target & Operand Encoders
    # -----------------------------------------------------------------------

    def _emit_opcode(self, st: CodeEncoderState, opcode: int) -> None:
        if self.cfg.use_sgd_mixer:
            st.enc.uint_bits_sgd(
                "op",
                (f"p{st.prev_op}", f"pp{st.prev2_op}_{st.prev_op}", f"r{st.mru[0]}"),
                opcode,
                5,
                OPCODE_ROOT_PRIORS,
            )
        else:
            st.enc.uint_bits_mix("op", str(st.prev_op), opcode, 5, OPCODE_ROOT_PRIORS)
        st.prev2_op = st.prev_op
        st.prev_op = opcode

    @staticmethod
    def _boost_r32(st: CodeEncoderState, reg_num: int) -> None:
        st.mru.remove(reg_num)
        st.mru.insert(0, reg_num)

    @staticmethod
    def _put_r32(st: CodeEncoderState, reg: RegOp) -> None:
        assert reg.cls == "R32"
        rank = st.mru.index(reg.num)
        if rank == 0:
            st.enc.bit("r32:m0", 1, 1150)
        elif rank == 1:
            st.enc.bit("r32:m0", 0, 1150)
            st.enc.bit("r32:m1", 1, 1300)
        elif rank == 2:
            st.enc.bit("r32:m0", 0, 1150)
            st.enc.bit("r32:m1", 0, 1300)
            st.enc.bit("r32:m2", 1, 1350)
        else:
            st.enc.bit("r32:m0", 0, 1150)
            st.enc.bit("r32:m1", 0, 1300)
            st.enc.bit("r32:m2", 0, 1350)
            st.enc.index("r32:rest", rank - 3, 5)
        st.mru.pop(rank)
        st.mru.insert(0, reg.num)

    @staticmethod
    def _put_r32_excl(st: CodeEncoderState, reg: RegOp, excl_num: int) -> None:
        avail = [r for r in st.mru if r != excl_num]
        rank = avail.index(reg.num)
        if rank == 0:
            st.enc.bit("r32:e0", 1, 1150)
        elif rank == 1:
            st.enc.bit("r32:e0", 0, 1150)
            st.enc.bit("r32:e1", 1, 1300)
        else:
            st.enc.bit("r32:e0", 0, 1150)
            st.enc.bit("r32:e1", 0, 1300)
            st.enc.index("r32:er", rank - 2, 5)
        st.mru.remove(reg.num)
        st.mru.insert(0, reg.num)

    def _put_any_reg(self, st: CodeEncoderState, reg: RegOp) -> None:
        if reg.cls == "R32":
            st.enc.bit("areg:32", 1, 700)
            self._put_r32(st, reg)
        else:
            st.enc.bit("areg:32", 0, 700)
            cidx = REG_CLS_TO_IDX[reg.cls] - 1
            st.enc.index("areg:cls", cidx, 6)
            st.enc.uint_bits("areg:num", reg.num, 3)

    @staticmethod
    def _put_branch_tgt(st: CodeEncoderState, lbl_idx: int, total_lbls: int) -> None:
        if total_lbls <= 1:
            return
        order = build_target_order(st.cur_lbl, total_lbls)
        rank = order.index(lbl_idx)
        if rank == 0:
            st.enc.bit("tgt:r0", 1, 1000)
        elif total_lbls == 2:
            st.enc.bit("tgt:r0", 0, 1000)
        elif rank == 1:
            st.enc.bit("tgt:r0", 0, 1000)
            st.enc.bit("tgt:r1", 1, 1050)
        else:
            st.enc.bit("tgt:r0", 0, 1000)
            st.enc.bit("tgt:r1", 0, 1050)
            st.enc.index("tgt:rest", rank - 2, total_lbls - 2)

    @staticmethod
    def _put_data_or_any_sym(enc: StreamEncoder, sym: str, plan: SymTablePlan, data_mru: Optional[List[int]] = None) -> None:
        if len(plan.data_syms) > 0 and sym in plan.data_idx:
            if len(plan.all_syms) > len(plan.data_syms):
                enc.bit("ref:is_d", 1, 250)
            didx = plan.data_idx[sym]
            n_d = len(plan.data_syms)
            if data_mru is not None and n_d > 2:
                rank = data_mru.index(didx)
                if rank == 0:
                    enc.bit("ref:m0", 1, 1250)
                elif rank == 1:
                    enc.bit("ref:m0", 0, 1250)
                    enc.bit("ref:m1", 1, 1300)
                else:
                    enc.bit("ref:m0", 0, 1250)
                    enc.bit("ref:m1", 0, 1300)
                    enc.index("ref:mr", rank - 2, n_d - 2)
                data_mru.pop(rank)
                data_mru.insert(0, didx)
            else:
                enc.index("ref:d", didx, n_d)
        else:
            if len(plan.data_syms) > 0 and len(plan.all_syms) > len(plan.data_syms):
                enc.bit("ref:is_d", 0, 250)
            enc.index("ref:a", plan.all_idx[sym], len(plan.all_syms))

    def _put_imm_rv(self, enc: StreamEncoder, rv: RelocValue, plan: SymTablePlan, role: str = "gen", data_mru: Optional[List[int]] = None) -> None:
        if rv.pos_sym is None or len(plan.all_syms) == 0:
            if len(plan.all_syms) > 0:
                p0_sym = 1350 if role == "mov" else 1850
                enc.bit(f"imm:sym:{role}", 0, p0_sym)
            sval = rv.const
            if 0x80000000 <= sval <= 0xFFFFFFFF:
                signed_cand = sval - 0x100000000
                if abs(signed_cand) < sval:
                    sval = signed_cand
            if role == "alu" and sval > 0 and sval % 4 == 0:
                enc.bit("imm:am4", 1, 950)
                enc.var_uint("imm:aw", (sval // 4) - 1)
            else:
                if role == "alu":
                    enc.bit("imm:am4", 0, 950)
                enc.var_sint("imm:v", sval)
        else:
            p0_sym = 1350 if role == "mov" else 1850
            enc.bit(f"imm:sym:{role}", 1, p0_sym)
            self._put_data_or_any_sym(enc, rv.pos_sym, plan, data_mru)
            enc.var_sint("imm:add", rv.const)

    def _put_mem_mode(self, st: CodeEncoderState, mode: int) -> None:
        if self.cfg.use_sgd_mixer:
            st.enc.uint_bits_sgd("mem:mode", (f"o{st.prev_op}",), mode, 3)
        else:
            st.enc.uint_bits("mem:mode", mode, 3)

    def _put_mem_op(self, st: CodeEncoderState, mem: MemOp, plan: SymTablePlan) -> None:
        enc = st.enc
        rv = self._eval(mem.disp)
        has_seg = mem.seg is not None
        has_sym = rv.pos_sym is not None
        c = rv.const

        if (
            not has_seg and not has_sym and mem.index is None
            and mem.base is not None and mem.base.name == "ebp"
            and c % 4 == 0 and -64 <= c <= 60
        ):
            self._put_mem_mode(st, MEM_EBP_SLOT)
            enc.var_sint("mem:ebp", c // 4)
            return

        if (
            not has_seg and not has_sym and mem.index is None
            and mem.base is not None and mem.base.name == "esp"
            and c % 4 == 0 and 0 <= c <= 60
        ):
            self._put_mem_mode(st, MEM_ESP_SLOT)
            enc.var_uint("mem:esp", c // 4)
            return

        if (
            not has_seg and not has_sym and c == 0
            and mem.base is not None and mem.base.cls == "R32" and mem.index is None
        ):
            self._put_mem_mode(st, MEM_REG_IND)
            self._put_r32(st, mem.base)
            return

        if not has_seg and has_sym and c == 0 and mem.base is None and mem.index is None:
            self._put_mem_mode(st, MEM_SYM_DIRECT)
            assert rv.pos_sym is not None
            self._put_data_or_any_sym(enc, rv.pos_sym, plan, st.data_mru)
            return

        if (
            not has_seg and has_sym and c == 0 and mem.base is None
            and mem.index is not None and mem.index.cls == "R32" and mem.scale == 4
        ):
            self._put_mem_mode(st, MEM_SYM_INDEX4)
            assert rv.pos_sym is not None
            self._put_data_or_any_sym(enc, rv.pos_sym, plan, st.data_mru)
            self._put_r32(st, mem.index)
            return

        if not has_seg and not has_sym and mem.base is not None and mem.base.cls == "R32" and mem.index is None:
            self._put_mem_mode(st, MEM_BASE_DISP)
            self._put_r32(st, mem.base)
            enc.var_sint("mem:disp", c)
            return

        if not has_seg and has_sym and mem.base is None and mem.index is None:
            self._put_mem_mode(st, MEM_SYM_OFFSET)
            assert rv.pos_sym is not None
            self._put_data_or_any_sym(enc, rv.pos_sym, plan, st.data_mru)
            enc.var_sint("mem:oadd", c)
            return

        self._put_mem_mode(st, MEM_FULL_GEN)
        enc.bit("mem:g_seg", 1 if has_seg else 0, 1990)
        if has_seg and mem.seg is not None:
            enc.index("mem:g_segn", mem.seg.num, 6)
        enc.bit("mem:g_hsym", 1 if has_sym else 0, 1400)
        if has_sym and rv.pos_sym is not None:
            self._put_data_or_any_sym(enc, rv.pos_sym, plan, st.data_mru)
        enc.var_sint("mem:g_disp", c)
        enc.bit("mem:g_hb", 1 if mem.base is not None else 0)
        if mem.base is not None:
            self._put_any_reg(st, mem.base)
        enc.bit("mem:g_hi", 1 if mem.index is not None else 0)
        if mem.index is not None:
            self._put_any_reg(st, mem.index)
            enc.uint_bits("mem:g_sc", {1: 0, 2: 1, 4: 2, 8: 3}[mem.scale], 2)

    def _put_rm32(self, st: CodeEncoderState, op: Operand, plan: SymTablePlan) -> None:
        if isinstance(op, RegOp) and op.cls == "R32":
            st.enc.bit("rm:isr", 1, 850)
            self._put_r32(st, op)
        else:
            assert isinstance(op, MemOp)
            st.enc.bit("rm:isr", 0, 850)
            self._put_mem_op(st, op, plan)

    def _put_op32_rim(self, st: CodeEncoderState, op: Operand, plan: SymTablePlan, role: str = "gen") -> None:
        if isinstance(op, RegOp) and op.cls == "R32":
            st.enc.index("rim:k", 0, 3)
            self._put_r32(st, op)
        elif isinstance(op, ImmOp):
            st.enc.index("rim:k", 1, 3)
            rv = self._eval(op.expr)
            if role == "push" and len(plan.all_syms) > 0:
                if rv.pos_sym is not None and rv.const == 0:
                    st.enc.bit("parg:sym0", 1, 650)
                    self._put_data_or_any_sym(st.enc, rv.pos_sym, plan, st.data_mru)
                    return
                st.enc.bit("parg:sym0", 0, 650)
            self._put_imm_rv(st.enc, rv, plan, role=role, data_mru=st.data_mru)
        else:
            assert isinstance(op, MemOp)
            st.enc.index("rim:k", 2, 3)
            self._put_mem_op(st, op, plan)

    def _put_generic_operand(self, st: CodeEncoderState, op: Operand, plan: SymTablePlan) -> None:
        if isinstance(op, RegOp):
            st.enc.index("gop:k", 0, 3)
            self._put_any_reg(st, op)
        elif isinstance(op, ImmOp):
            st.enc.index("gop:k", 1, 3)
            self._put_imm_rv(st.enc, self._eval(op.expr), plan, data_mru=st.data_mru)
        elif isinstance(op, MemOp):
            st.enc.index("gop:k", 2, 3)
            self._put_mem_op(st, op, plan)
        else:
            raise ValueError(f"Unknown operand {op}")

    def _put_call_target(self, enc: StreamEncoder, call_sym: str, plan: SymTablePlan) -> None:
        has_ext = len(plan.ext_syms) > 0
        has_code = len(plan.code_syms) > 0
        if has_ext and call_sym in plan.ext_idx:
            if has_code:
                enc.bit("call:ext", 1, 450)
            enc.index("call:eid", plan.ext_idx[call_sym], len(plan.ext_syms))
        else:
            if has_ext:
                enc.bit("call:ext", 0, 450)
            enc.index("call:cid", plan.code_idx[call_sym], len(plan.code_syms))

    def _is_code_target(self, mem: MemOp, plan: SymTablePlan) -> bool:
        rv = self._eval(mem.disp)
        return mem.is_bare_expr and rv.const == 0 and (rv.pos_sym in plan.code_idx)

    def _is_const_imm(self, op: Operand) -> Optional[int]:
        if isinstance(op, ImmOp):
            rv = self._eval(op.expr)
            if rv.is_const:
                return rv.const
        return None

    # -----------------------------------------------------------------------
    # Candidate Edges for Viterbi DP
    # -----------------------------------------------------------------------

    def _candidate_edges_at(
        self,
        insns: List[Instruction],
        i: int,
        plan: SymTablePlan,
        prior_keys: List[tuple],
        slice_keys: List[tuple],
    ) -> List[Tuple[int, CX86OpEmitter]]:
        n = len(insns)
        cur = insns[i]
        edges: List[Tuple[int, CX86OpEmitter]] = []

        edges.append((i + 1, lambda st, ins=cur: self._emit_single_insn(st, ins, plan)))

        avail_len = len(prior_keys) + i
        if avail_len >= 2 and n - i >= 2:
            avail = prior_keys + slice_keys[:i]
            k0, k1 = slice_keys[i], slice_keys[i + 1]
            best_len = 0
            best_start = -1
            for s in range(avail_len - 2, -1, -1):
                if avail[s] == k0 and avail[s + 1] == k1:
                    lim = min(32, n - i, avail_len - s)
                    l = 2
                    while l < lim and avail[s + l] == slice_keys[i + l]:
                        l += 1
                    if l > best_len:
                        best_len = l
                        best_start = s
                        if best_len == lim:
                            break
            if best_len >= 2:
                dist = avail_len - best_start
                edges.append((i + best_len, self._make_repeat_emitter(dist, best_len, avail_len)))

        # M_PROLOGUE
        if (
            i + 1 < n
            and not cur.prefixes and cur.mnemonic == "pushl"
            and len(cur.operands) == 1 and isinstance(cur.operands[0], RegOp) and cur.operands[0].name == "ebp"
            and not insns[i + 1].prefixes and insns[i + 1].mnemonic == "movl"
            and len(insns[i + 1].operands) == 2
            and isinstance(insns[i + 1].operands[0], RegOp) and insns[i + 1].operands[0].name == "esp"
            and isinstance(insns[i + 1].operands[1], RegOp) and insns[i + 1].operands[1].name == "ebp"
        ):
            j = i + 2
            sub_bytes = 0
            has_sub = False
            sub_first = False
            saved_regs: List[str] = []

            if j < n and not insns[j].prefixes and insns[j].mnemonic == "subl" and len(insns[j].operands) == 2:
                c_imm = self._is_const_imm(insns[j].operands[0])
                dst_r = insns[j].operands[1]
                if c_imm is not None and c_imm > 0 and c_imm % 4 == 0 and isinstance(dst_r, RegOp) and dst_r.name == "esp":
                    edges.append((i + 2, self._make_prologue_emitter(False, 0, [], False)))
                    sub_bytes = c_imm
                    has_sub = True
                    sub_first = True
                    j += 1

            while j < n and len(saved_regs) < 3 and not insns[j].prefixes and insns[j].mnemonic == "pushl" and len(insns[j].operands) == 1:
                r_op = insns[j].operands[0]
                if isinstance(r_op, RegOp) and r_op.name in ("ebx", "esi", "edi"):
                    saved_regs.append(r_op.name)
                    j += 1
                else:
                    break

            if not has_sub and j < n and not insns[j].prefixes and insns[j].mnemonic == "subl" and len(insns[j].operands) == 2:
                c_imm = self._is_const_imm(insns[j].operands[0])
                dst_r = insns[j].operands[1]
                if c_imm is not None and c_imm > 0 and c_imm % 4 == 0 and isinstance(dst_r, RegOp) and dst_r.name == "esp":
                    edges.append((j, self._make_prologue_emitter(False, 0, list(saved_regs), False)))
                    sub_bytes = c_imm
                    has_sub = True
                    sub_first = False
                    j += 1

            edges.append((j, self._make_prologue_emitter(has_sub, sub_bytes, saved_regs, sub_first)))

        # M_SYS_EXIT
        if (
            i + 2 < n
            and not cur.prefixes and cur.mnemonic == "movl" and len(cur.operands) == 2
            and self._is_const_imm(cur.operands[0]) == 1
            and isinstance(cur.operands[1], RegOp) and cur.operands[1].name == "eax"
            and not insns[i + 2].prefixes and insns[i + 2].mnemonic == "int" and len(insns[i + 2].operands) == 1
            and self._is_const_imm(insns[i + 2].operands[0]) == 0x80
        ):
            mid = insns[i + 1]
            if not mid.prefixes and mid.mnemonic == "movl" and len(mid.operands) == 2:
                ec = self._is_const_imm(mid.operands[0])
                if ec is not None and isinstance(mid.operands[1], RegOp) and mid.operands[1].name == "ebx":
                    edges.append((i + 3, self._make_sys_exit_emitter(0, ec)))
            elif (
                not mid.prefixes and mid.mnemonic == "xorl" and len(mid.operands) == 2
                and isinstance(mid.operands[0], RegOp) and mid.operands[0].name == "ebx"
                and isinstance(mid.operands[1], RegOp) and mid.operands[1].name == "ebx"
            ):
                edges.append((i + 3, self._make_sys_exit_emitter(1, 0)))

        # M_EPILOGUE
        ep_res = self._try_match_epilogue(insns, i)
        if ep_res is not None:
            end_j, eax_mode, add_words, popped_regs, frame_end = ep_res
            edges.append((end_j, self._make_epilogue_emitter(eax_mode, add_words, popped_regs, frame_end)))

        # M_CALL_SEQ
        for end_j, pre_w, pushes, csym, clean_w in self._match_call_seqs(insns, i, plan):
            edges.append((end_j, self._make_call_seq_emitter(pre_w, pushes, csym, clean_w, plan)))

        # M_ESP_CALL
        esp_call = self._try_match_esp_call(insns, i, plan)
        if esp_call is not None:
            end_j, pre_w, slot_items, csym, clean_w = esp_call
            edges.append((end_j, self._make_esp_call_emitter(pre_w, slot_items, csym, clean_w, plan)))

        # M_LOAD_ALU (including Idea 1: register-free `M_LOAD_CMP_JCC`!)
        for end_j, reg_op, src1, alu_id, src2, dst_mem, jcc_info in self._match_load_alu(insns, i, plan):
            edges.append((end_j, self._make_load_alu_emitter(reg_op, src1, alu_id, src2, dst_mem, jcc_info, plan)))

        # M_LOOP_LATCH
        if (
            i + 2 < n
            and not cur.prefixes and cur.mnemonic in ("incl", "decl") and len(cur.operands) == 1
            and isinstance(cur.operands[0], RegOp) and cur.operands[0].cls == "R32"
            and not insns[i + 1].prefixes and insns[i + 1].mnemonic == "cmpl" and len(insns[i + 1].operands) == 2
            and insns[i + 1].operands[1] == cur.operands[0]
            and (
                (isinstance(insns[i + 1].operands[0], RegOp) and insns[i + 1].operands[0].cls == "R32")
                or isinstance(insns[i + 1].operands[0], (ImmOp, MemOp))
            )
            and not insns[i + 2].prefixes and insns[i + 2].mnemonic.startswith("j")
            and insns[i + 2].mnemonic[1:] in COND_CODES
            and len(insns[i + 2].operands) == 1 and isinstance(insns[i + 2].operands[0], MemOp)
            and self._is_code_target(insns[i + 2].operands[0], plan)
        ):
            is_dec = cur.mnemonic == "decl"
            r_op = cur.operands[0]
            bnd_op = insns[i + 1].operands[0]
            cc = COND_CODES[insns[i + 2].mnemonic[1:]]
            lbl_sym = self._eval(insns[i + 2].operands[0].disp).pos_sym
            assert lbl_sym is not None
            edges.append((i + 3, self._make_inc_cmp_jcc_emitter(is_dec, r_op, bnd_op, cc, lbl_sym, plan)))

        if (
            i + 1 < n
            and not cur.prefixes and cur.mnemonic == "decl" and len(cur.operands) == 1
            and isinstance(cur.operands[0], RegOp) and cur.operands[0].cls == "R32"
            and not insns[i + 1].prefixes
            and insns[i + 1].mnemonic in ("jnz", "jne", "jz", "je")
            and len(insns[i + 1].operands) == 1 and isinstance(insns[i + 1].operands[0], MemOp)
            and self._is_code_target(insns[i + 1].operands[0], plan)
        ):
            is_jz = insns[i + 1].mnemonic in ("jz", "je")
            lbl_sym = self._eval(insns[i + 1].operands[0].disp).pos_sym
            assert lbl_sym is not None
            edges.append((i + 2, self._make_dec_jnz_emitter(cur.operands[0], is_jz, lbl_sym, plan)))

        # M_DIV32
        if i + 1 < n and not cur.prefixes and not insns[i + 1].prefixes and len(insns[i + 1].operands) == 1:
            nxt = insns[i + 1]
            rm_op = nxt.operands[0]
            valid_rm = (isinstance(rm_op, RegOp) and rm_op.cls == "R32") or isinstance(rm_op, MemOp)
            if valid_rm and cur.mnemonic == "cltd" and len(cur.operands) == 0 and nxt.mnemonic == "idivl":
                edges.append((i + 2, self._make_div32_emitter(0, rm_op, plan)))
            elif (
                valid_rm and cur.mnemonic == "xorl" and len(cur.operands) == 2
                and isinstance(cur.operands[0], RegOp) and cur.operands[0].name == "edx"
                and isinstance(cur.operands[1], RegOp) and cur.operands[1].name == "edx"
                and nxt.mnemonic == "divl"
            ):
                edges.append((i + 2, self._make_div32_emitter(1, rm_op, plan)))

        # M_CMP_JCC
        if (
            i + 1 < n
            and not cur.prefixes and cur.mnemonic in ("cmpl", "cmpb") and len(cur.operands) == 2
            and not insns[i + 1].prefixes
            and insns[i + 1].mnemonic.startswith("j") and insns[i + 1].mnemonic[1:] in COND_CODES
            and len(insns[i + 1].operands) == 1 and isinstance(insns[i + 1].operands[0], MemOp)
            and self._is_code_target(insns[i + 1].operands[0], plan)
        ):
            is_byte = cur.mnemonic == "cmpb"
            cc = COND_CODES[insns[i + 1].mnemonic[1:]]
            lbl_sym = self._eval(insns[i + 1].operands[0].disp).pos_sym
            assert lbl_sym is not None
            edges.append((i + 2, self._make_cmp_jcc_emitter(is_byte, cur.operands[0], cur.operands[1], cc, lbl_sym, plan)))

        # M_TEST_JCC
        if (
            i + 1 < n
            and not cur.prefixes and cur.mnemonic == "testl" and len(cur.operands) == 2
            and isinstance(cur.operands[0], RegOp) and cur.operands[0].cls == "R32"
            and cur.operands[1] == cur.operands[0]
            and not insns[i + 1].prefixes
            and insns[i + 1].mnemonic.startswith("j") and insns[i + 1].mnemonic[1:] in COND_CODES
            and len(insns[i + 1].operands) == 1 and isinstance(insns[i + 1].operands[0], MemOp)
            and self._is_code_target(insns[i + 1].operands[0], plan)
        ):
            cc = COND_CODES[insns[i + 1].mnemonic[1:]]
            lbl_sym = self._eval(insns[i + 1].operands[0].disp).pos_sym
            assert lbl_sym is not None
            edges.append((i + 2, self._make_test_jcc_emitter(cur.operands[0], cc, lbl_sym, plan)))

        return edges

    # -----------------------------------------------------------------------
    # Emitter Factories
    # -----------------------------------------------------------------------

    def _make_repeat_emitter(self, dist: int, length: int, avail_len: int) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_REPEAT)
            st.enc.index("rep:d", dist - 2, avail_len - 1)
            st.enc.var_uint("rep:l", length - 2)
        return _emit

    def _make_prologue_emitter(self, has_sub: bool, sub_bytes: int, saved_regs: List[str], sub_first: bool) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_PROLOGUE)
            st.enc.bit("pro:hsub", 1 if has_sub else 0)
            if has_sub:
                st.enc.var_uint("pro:subw", (sub_bytes // 4) - 1)
            st.enc.index("pro:nsav", len(saved_regs), 4)
            if has_sub and len(saved_regs) > 0:
                st.enc.bit("pro:ord", 1 if sub_first else 0)
            cmap = {"ebx": 0, "esi": 1, "edi": 2}
            for sr in saved_regs:
                st.enc.index("pro:sreg", cmap[sr], 3)
        return _emit

    def _make_sys_exit_emitter(self, exit_kind: int, exit_code: int) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_SYS_EXIT)
            st.enc.bit("exit:xor", exit_kind, 1750)
            if exit_kind == 0:
                st.enc.var_sint("exit:code", exit_code)
        return _emit

    def _make_epilogue_emitter(self, eax_mode: int, add_words: int, popped_regs: List[str], frame_end: int) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_EPILOGUE)
            st.enc.bit("epi:heax", 1 if eax_mode > 0 else 0, 1100)
            if eax_mode > 0:
                st.enc.index("epi:eaxm", eax_mode - 1, 3)
            st.enc.bit("epi:hadd", 1 if add_words > 0 else 0, 1850)
            if add_words > 0:
                st.enc.var_uint("epi:addw", add_words - 1)
            st.enc.bit("epi:hpop", 1 if len(popped_regs) > 0 else 0, 1500)
            if len(popped_regs) > 0:
                st.enc.index("epi:npop", len(popped_regs) - 1, 3)
                cmap = {"ebx": 0, "esi": 1, "edi": 2}
                for pr in popped_regs:
                    st.enc.index("epi:preg", cmap[pr], 3)
            st.enc.index("epi:frm", frame_end, 3)
        return _emit

    def _make_call_seq_emitter(self, pre_w: int, pushes: List[Operand], csym: str, clean_w: int, plan: SymTablePlan) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_CALL_SEQ)
            st.enc.bit("call:psub", 1 if pre_w > 0 else 0, 1650)
            if pre_w > 0:
                st.enc.var_uint("call:psw", pre_w - 1)
            st.enc.index("call:np", len(pushes), 7)
            for pop_arg in pushes:
                self._put_op32_rim(st, pop_arg, plan, role="push")
            self._put_call_target(st.enc, csym, plan)
            expected_clean = pre_w + len(pushes)
            if clean_w == expected_clean:
                st.enc.bit("call:ceq", 1, 550)
            else:
                st.enc.bit("call:ceq", 0, 550)
                st.enc.var_uint("call:cw", clean_w)
            self._boost_r32(st, 0)
        return _emit

    def _make_esp_call_emitter(
        self,
        pre_w: int,
        slot_items: List[Tuple[int, int, Optional[Operand]]],
        csym: str,
        clean_w: int,
        plan: SymTablePlan,
    ) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_ESP_CALL)
            st.enc.bit("ec:psub", 1 if pre_w > 0 else 0, 900)
            if pre_w > 0:
                st.enc.var_uint("ec:psw", pre_w - 1)
            st.enc.index("ec:n", len(slot_items) - 1, 6)
            cur_off = 0
            for kind, off, op_opt in slot_items:
                if kind == 0:
                    st.enc.bit("ec:k0", 1, 600)
                else:
                    st.enc.bit("ec:k0", 0, 600)
                    st.enc.uint_bits("ec:kf", kind - 1, 2)
                if off == cur_off:
                    st.enc.bit("ec:seq", 1, 350)
                else:
                    st.enc.bit("ec:seq", 0, 350)
                    st.enc.uint_bits("ec:off", off // 4, 4)
                if kind == 0:
                    assert op_opt is not None
                    self._put_op32_rim(st, op_opt, plan, role="push")
                elif kind in (3, 4):
                    assert isinstance(op_opt, RegOp)
                    st.enc.uint_bits("xmm", op_opt.num, 3)
                cur_off = off + (8 if kind in (1, 3) else 4)
            self._put_call_target(st.enc, csym, plan)
            if clean_w == pre_w:
                st.enc.bit("ec:ceq", 1, 700)
            else:
                st.enc.bit("ec:ceq", 0, 700)
                st.enc.var_uint("ec:cw", clean_w)
            self._boost_r32(st, 0)
        return _emit

    def _make_load_alu_emitter(
        self,
        reg_op: RegOp,
        src1: Operand,
        alu_id: int,
        src2: Operand,
        dst_mem: Optional[MemOp],
        jcc_info: Optional[Tuple[int, str]],
        plan: SymTablePlan,
    ) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_LOAD_ALU)
            if self.cfg.use_expr_regfree:
                if reg_op.num == 0:
                    st.enc.bit("la:eax", 1, 400)
                    self._boost_r32(st, 0)
                else:
                    st.enc.bit("la:eax", 0, 400)
                    self._put_r32_excl(st, reg_op, 0)
            else:
                self._put_r32(st, reg_op)
            self._put_op32_rim(st, src1, plan, role="mov")
            st.enc.uint_bits("alu", alu_id, 3)
            self._put_op32_rim(st, src2, plan, role="alu")
            if alu_id != 7:
                st.enc.bit("la:st", 1 if dst_mem is not None else 0, 1450)
                if dst_mem is not None:
                    self._put_mem_op(st, dst_mem, plan)
            elif self.cfg.use_expr_regfree:
                st.enc.bit("la:jcc", 1 if jcc_info is not None else 0, 600)
                if jcc_info is not None:
                    cc, lbl_sym = jcc_info
                    st.enc.uint_bits("cc", cc, 4)
                    self._put_branch_tgt(st, plan.code_idx[lbl_sym], len(plan.code_syms))
        return _emit

    def _make_inc_cmp_jcc_emitter(
        self, is_dec: bool, reg_op: RegOp, bnd_op: Operand, cc: int, lbl_sym: str, plan: SymTablePlan
    ) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_LOOP_LATCH)
            st.enc.bit("ll:dj", 0, 1024)
            st.enc.bit("icj:dec", 1 if is_dec else 0, 1750)
            self._put_r32(st, reg_op)
            self._put_op32_rim(st, bnd_op, plan, role="alu")
            st.enc.uint_bits("cc", cc, 4)
            self._put_branch_tgt(st, plan.code_idx[lbl_sym], len(plan.code_syms))
        return _emit

    def _make_dec_jnz_emitter(self, reg_op: RegOp, is_jz: bool, lbl_sym: str, plan: SymTablePlan) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_LOOP_LATCH)
            st.enc.bit("ll:dj", 1, 1024)
            self._put_r32(st, reg_op)
            st.enc.bit("dj:jz", 1 if is_jz else 0, 1850)
            self._put_branch_tgt(st, plan.code_idx[lbl_sym], len(plan.code_syms))
        return _emit

    def _make_div32_emitter(self, kind: int, rm_op: Operand, plan: SymTablePlan) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_DIV32)
            st.enc.bit("div:u", kind)
            self._put_rm32(st, rm_op, plan)
            self._boost_r32(st, 2)
            self._boost_r32(st, 0)
        return _emit

    def _make_cmp_jcc_emitter(
        self, is_byte: bool, op1: Operand, op2: Operand, cc: int, lbl_sym: str, plan: SymTablePlan
    ) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_CMP_JCC)
            st.enc.bit("cj:b", 1 if is_byte else 0, 1850)
            st.enc.uint_bits("cc", cc, 4)
            if not is_byte:
                if isinstance(op1, ImmOp) and ((isinstance(op2, RegOp) and op2.cls == "R32") or isinstance(op2, MemOp)):
                    st.enc.uint_bits("cj:sh", 0, 2)
                    self._put_imm_rv(st.enc, self._eval(op1.expr), plan, role="alu", data_mru=st.data_mru)
                    self._put_rm32(st, op2, plan)
                elif isinstance(op1, RegOp) and op1.cls == "R32" and ((isinstance(op2, RegOp) and op2.cls == "R32") or isinstance(op2, MemOp)):
                    st.enc.uint_bits("cj:sh", 1, 2)
                    self._put_r32(st, op1)
                    self._put_rm32(st, op2, plan)
                elif isinstance(op1, MemOp) and isinstance(op2, RegOp) and op2.cls == "R32":
                    st.enc.uint_bits("cj:sh", 2, 2)
                    self._put_mem_op(st, op1, plan)
                    self._put_r32(st, op2)
                else:
                    st.enc.uint_bits("cj:sh", 3, 2)
                    self._put_generic_operand(st, op1, plan)
                    self._put_generic_operand(st, op2, plan)
            else:
                self._put_generic_operand(st, op1, plan)
                self._put_generic_operand(st, op2, plan)
            self._put_branch_tgt(st, plan.code_idx[lbl_sym], len(plan.code_syms))
        return _emit

    def _make_test_jcc_emitter(self, reg_op: RegOp, cc: int, lbl_sym: str, plan: SymTablePlan) -> CX86OpEmitter:
        def _emit(st: CodeEncoderState) -> None:
            self._emit_opcode(st, OP_M_TEST_JCC)
            self._put_r32(st, reg_op)
            st.enc.uint_bits("cc", cc, 4)
            self._put_branch_tgt(st, plan.code_idx[lbl_sym], len(plan.code_syms))
        return _emit

    # -----------------------------------------------------------------------
    # Pattern Matchers
    # -----------------------------------------------------------------------

    def _try_match_epilogue(self, insns: List[Instruction], start: int) -> Optional[Tuple[int, int, int, List[str], int]]:
        n = len(insns)
        j = start
        eax_mode = 0

        if j < n and not insns[j].prefixes:
            ins = insns[j]
            if (
                ins.mnemonic == "xorl" and len(ins.operands) == 2
                and isinstance(ins.operands[0], RegOp) and ins.operands[0].name == "eax"
                and isinstance(ins.operands[1], RegOp) and ins.operands[1].name == "eax"
            ):
                eax_mode = 1
                j += 1
            elif (
                ins.mnemonic == "movl" and len(ins.operands) == 2
                and isinstance(ins.operands[1], RegOp) and ins.operands[1].name == "eax"
            ):
                cv = self._is_const_imm(ins.operands[0])
                if cv == 0:
                    eax_mode = 2
                    j += 1
                elif cv == 1:
                    eax_mode = 3
                    j += 1

        add_words = 0
        if j < n and not insns[j].prefixes and insns[j].mnemonic == "addl" and len(insns[j].operands) == 2:
            cv = self._is_const_imm(insns[j].operands[0])
            dst = insns[j].operands[1]
            if cv is not None and cv > 0 and cv % 4 == 0 and isinstance(dst, RegOp) and dst.name == "esp":
                add_words = cv // 4
                j += 1

        popped: List[str] = []
        while j < n and len(popped) < 3 and not insns[j].prefixes and insns[j].mnemonic == "popl" and len(insns[j].operands) == 1:
            rop = insns[j].operands[0]
            if isinstance(rop, RegOp) and rop.name in ("ebx", "esi", "edi"):
                popped.append(rop.name)
                j += 1
            else:
                break

        frame_end = 2
        if j < n and not insns[j].prefixes:
            if insns[j].mnemonic == "leave" and len(insns[j].operands) == 0:
                frame_end = 0
                j += 1
            elif (
                insns[j].mnemonic == "popl" and len(insns[j].operands) == 1
                and isinstance(insns[j].operands[0], RegOp) and insns[j].operands[0].name == "ebp"
            ):
                frame_end = 1
                j += 1

        if j < n and not insns[j].prefixes and insns[j].mnemonic == "ret" and len(insns[j].operands) == 0:
            j += 1
            if j - start >= 2:
                return (j, eax_mode, add_words, popped, frame_end)
        return None

    def _match_call_seqs(
        self, insns: List[Instruction], start: int, plan: SymTablePlan
    ) -> List[Tuple[int, int, List[Operand], str, int]]:
        n = len(insns)
        j = start
        pre_sub_words = 0

        if j < n and not insns[j].prefixes and insns[j].mnemonic == "subl" and len(insns[j].operands) == 2:
            cv = self._is_const_imm(insns[j].operands[0])
            dst = insns[j].operands[1]
            if cv is not None and cv > 0 and cv % 4 == 0 and isinstance(dst, RegOp) and dst.name == "esp":
                pre_sub_words = cv // 4
                j += 1

        pushes: List[Operand] = []
        while j < n and len(pushes) < 6 and not insns[j].prefixes and insns[j].mnemonic == "pushl" and len(insns[j].operands) == 1:
            op = insns[j].operands[0]
            if (isinstance(op, RegOp) and op.cls == "R32") or isinstance(op, (ImmOp, MemOp)):
                pushes.append(op)
                j += 1
            else:
                break

        if j >= n:
            return []
        c_ins = insns[j]
        if c_ins.prefixes or c_ins.indirect or c_ins.mnemonic != "call" or len(c_ins.operands) != 1:
            return []
        cop = c_ins.operands[0]
        if not isinstance(cop, MemOp) or not cop.is_bare_expr:
            return []
        rv = self._eval(cop.disp)
        if rv.const != 0 or rv.pos_sym is None:
            return []
        if rv.pos_sym not in plan.ext_idx and rv.pos_sym not in plan.code_idx:
            return []
        j += 1

        res: List[Tuple[int, int, List[Operand], str, int]] = []
        clean_words = 0
        if j < n and not insns[j].prefixes and insns[j].mnemonic == "addl" and len(insns[j].operands) == 2:
            cv = self._is_const_imm(insns[j].operands[0])
            dst = insns[j].operands[1]
            if cv is not None and cv > 0 and cv % 4 == 0 and isinstance(dst, RegOp) and dst.name == "esp":
                res.append((j, pre_sub_words, pushes, rv.pos_sym, 0))
                clean_words = cv // 4
                j += 1
        res.append((j, pre_sub_words, pushes, rv.pos_sym, clean_words))
        return res

    def _is_esp_slot_mem(self, op: Operand) -> Optional[int]:
        if not isinstance(op, MemOp) or op.seg is not None or op.index is not None:
            return None
        if op.base is None or op.base.name != "esp":
            return None
        rv = self._eval(op.disp)
        if not rv.is_const or rv.const < 0 or rv.const > 60 or rv.const % 4 != 0:
            return None
        return rv.const

    def _try_match_esp_call(
        self, insns: List[Instruction], start: int, plan: SymTablePlan
    ) -> Optional[Tuple[int, int, List[Tuple[int, int, Optional[Operand]]], str, int]]:
        n = len(insns)
        j = start
        pre_w = 0
        if j < n and not insns[j].prefixes and insns[j].mnemonic == "subl" and len(insns[j].operands) == 2:
            cv = self._is_const_imm(insns[j].operands[0])
            dst = insns[j].operands[1]
            if cv is not None and cv > 0 and cv % 4 == 0 and isinstance(dst, RegOp) and dst.name == "esp":
                pre_w = cv // 4
                j += 1

        slots: List[Tuple[int, int, Optional[Operand]]] = []
        while j < n and len(slots) < 6 and not insns[j].prefixes:
            ins = insns[j]
            m = ins.mnemonic
            ops = ins.operands
            if m == "movl" and len(ops) == 2:
                off = self._is_esp_slot_mem(ops[1])
                src = ops[0]
                if off is not None and ((isinstance(src, RegOp) and src.cls == "R32") or isinstance(src, (ImmOp, MemOp))):
                    slots.append((0, off, src))
                    j += 1
                    continue
            elif m in ("fstpl", "fstps") and len(ops) == 1:
                off = self._is_esp_slot_mem(ops[0])
                if off is not None:
                    slots.append((1 if m == "fstpl" else 2, off, None))
                    j += 1
                    continue
            elif m in ("movsd", "movss") and len(ops) == 2 and isinstance(ops[0], RegOp) and ops[0].cls == "XMM":
                off = self._is_esp_slot_mem(ops[1])
                if off is not None:
                    slots.append((3 if m == "movsd" else 4, off, ops[0]))
                    j += 1
                    continue
            break

        if not slots or j >= n:
            return None
        c_ins = insns[j]
        if c_ins.prefixes or c_ins.indirect or c_ins.mnemonic != "call" or len(c_ins.operands) != 1:
            return None
        cop = c_ins.operands[0]
        if not isinstance(cop, MemOp) or not cop.is_bare_expr:
            return None
        rv = self._eval(cop.disp)
        if rv.const != 0 or rv.pos_sym is None or (rv.pos_sym not in plan.ext_idx and rv.pos_sym not in plan.code_idx):
            return None
        j += 1

        clean_w = 0
        if j < n and not insns[j].prefixes and insns[j].mnemonic == "addl" and len(insns[j].operands) == 2:
            cv = self._is_const_imm(insns[j].operands[0])
            dst = insns[j].operands[1]
            if cv is not None and cv > 0 and cv % 4 == 0 and isinstance(dst, RegOp) and dst.name == "esp":
                clean_w = cv // 4
                j += 1

        return (j, pre_w, slots, rv.pos_sym, clean_w)

    def _match_load_alu(
        self, insns: List[Instruction], start: int, plan: SymTablePlan
    ) -> List[Tuple[int, RegOp, Operand, int, Operand, Optional[MemOp], Optional[Tuple[int, str]]]]:
        n = len(insns)
        if start + 1 >= n:
            return []
        i0, i1 = insns[start], insns[start + 1]
        if i0.prefixes or i1.prefixes or i0.mnemonic != "movl" or len(i0.operands) != 2:
            return []
        src1, reg_op = i0.operands[0], i0.operands[1]
        if not (isinstance(reg_op, RegOp) and reg_op.cls == "R32"):
            return []
        if isinstance(src1, RegOp) and src1.name == "esp" and reg_op.name == "ebp":
            return []
        if not ((isinstance(src1, RegOp) and src1.cls == "R32") or isinstance(src1, (ImmOp, MemOp))):
            return []

        if not (i1.mnemonic.endswith("l") and i1.mnemonic[:-1] in ALU_OPS and len(i1.operands) == 2):
            return []
        if i1.operands[1] != reg_op:
            return []
        src2 = i1.operands[0]
        if not ((isinstance(src2, RegOp) and src2.cls == "R32") or isinstance(src2, (ImmOp, MemOp))):
            return []
        alu_id = ALU_OPS[i1.mnemonic[:-1]]
        if alu_id == 6 and src2 == reg_op:
            return []

        matches: List[Tuple[int, RegOp, Operand, int, Operand, Optional[MemOp], Optional[Tuple[int, str]]]] = [
            (start + 2, reg_op, src1, alu_id, src2, None, None)
        ]
        if alu_id != 7 and start + 2 < n:
            i2 = insns[start + 2]
            if (
                not i2.prefixes and i2.mnemonic == "movl" and len(i2.operands) == 2
                and i2.operands[0] == reg_op and isinstance(i2.operands[1], MemOp)
            ):
                matches.append((start + 3, reg_op, src1, alu_id, src2, i2.operands[1], None))
        elif alu_id == 7 and self.cfg.use_expr_regfree and start + 2 < n:
            i2 = insns[start + 2]
            if (
                not i2.prefixes and i2.mnemonic.startswith("j") and i2.mnemonic[1:] in COND_CODES
                and len(i2.operands) == 1 and isinstance(i2.operands[0], MemOp)
                and self._is_code_target(i2.operands[0], plan)
            ):
                lbl_sym = self._eval(i2.operands[0].disp).pos_sym
                assert lbl_sym is not None
                matches.append((start + 3, reg_op, src1, alu_id, src2, None, (COND_CODES[i2.mnemonic[1:]], lbl_sym)))
        return matches

    # -----------------------------------------------------------------------
    # Single-Instruction Emitter
    # -----------------------------------------------------------------------

    def _emit_single_insn(self, st: CodeEncoderState, insn: Instruction, plan: SymTablePlan) -> None:
        enc = st.enc
        m = insn.mnemonic
        ops = insn.operands

        if not insn.prefixes and not insn.indirect:
            if m == "ret" and len(ops) == 0:
                self._make_epilogue_emitter(0, 0, [], 2)(st)
                return

            if (
                m == "xorl" and len(ops) == 2
                and isinstance(ops[0], RegOp) and ops[0].cls == "R32" and ops[1] == ops[0]
            ):
                self._emit_opcode(st, OP_M_ZERO_REG)
                enc.bit("zr:xmm", 0, 1850)
                self._put_r32(st, ops[0])
                return
            if (
                m in ("xorps", "xorpd") and len(ops) == 2
                and isinstance(ops[0], RegOp) and ops[0].cls == "XMM" and ops[1] == ops[0]
            ):
                self._emit_opcode(st, OP_M_ZERO_REG)
                enc.bit("zr:xmm", 1, 1850)
                enc.bit("zr:pd", 1 if m == "xorpd" else 0, 1500)
                enc.uint_bits("xmm", ops[0].num, 3)
                return

            if m == "movl" and len(ops) == 2:
                src, dst = ops[0], ops[1]
                if isinstance(src, RegOp) and src.cls == "R32" and isinstance(dst, RegOp) and dst.cls == "R32" and src.num != dst.num:
                    self._emit_opcode(st, OP_MOV_RR)
                    self._put_r32(st, src)
                    self._put_r32_excl(st, dst, src.num)
                    return
                if isinstance(src, ImmOp) and isinstance(dst, RegOp) and dst.cls == "R32":
                    self._emit_opcode(st, OP_MOV_IR)
                    self._put_imm_rv(enc, self._eval(src.expr), plan, role="mov", data_mru=st.data_mru)
                    self._put_r32(st, dst)
                    return
                if isinstance(src, MemOp) and isinstance(dst, RegOp) and dst.cls == "R32":
                    self._emit_opcode(st, OP_MOV_MR)
                    self._put_mem_op(st, src, plan)
                    self._put_r32(st, dst)
                    return
                if isinstance(src, RegOp) and src.cls == "R32" and isinstance(dst, MemOp):
                    self._emit_opcode(st, OP_MOV_RM)
                    self._put_r32(st, src)
                    self._put_mem_op(st, dst, plan)
                    return
                if isinstance(src, ImmOp) and isinstance(dst, MemOp):
                    self._emit_opcode(st, OP_MOV_IM)
                    self._put_imm_rv(enc, self._eval(src.expr), plan, role="mov", data_mru=st.data_mru)
                    self._put_mem_op(st, dst, plan)
                    return

            if m.endswith("l") and m[:-1] in ALU_OPS and len(ops) == 2:
                alu_id = ALU_OPS[m[:-1]]
                src, dst = ops[0], ops[1]
                if isinstance(src, RegOp) and src.cls == "R32" and isinstance(dst, RegOp) and dst.cls == "R32":
                    self._emit_opcode(st, OP_ALU_RR)
                    enc.uint_bits("alu", alu_id, 3)
                    self._put_r32(st, src)
                    if alu_id == 6 and src.num != dst.num:
                        self._put_r32_excl(st, dst, src.num)
                    else:
                        self._put_r32(st, dst)
                    return
                if isinstance(src, ImmOp) and isinstance(dst, RegOp) and dst.cls == "R32":
                    self._emit_opcode(st, OP_ALU_IR)
                    enc.uint_bits("alu", alu_id, 3)
                    self._put_imm_rv(enc, self._eval(src.expr), plan, role="alu", data_mru=st.data_mru)
                    self._put_r32(st, dst)
                    return
                if isinstance(src, MemOp) and isinstance(dst, RegOp) and dst.cls == "R32":
                    self._emit_opcode(st, OP_ALU_MEM)
                    enc.uint_bits("alu", alu_id, 3)
                    enc.index("am:dir", 0, 3)
                    self._put_mem_op(st, src, plan)
                    self._put_r32(st, dst)
                    return
                if isinstance(src, RegOp) and src.cls == "R32" and isinstance(dst, MemOp):
                    self._emit_opcode(st, OP_ALU_MEM)
                    enc.uint_bits("alu", alu_id, 3)
                    enc.index("am:dir", 1, 3)
                    self._put_r32(st, src)
                    self._put_mem_op(st, dst, plan)
                    return
                if isinstance(src, ImmOp) and isinstance(dst, MemOp):
                    self._emit_opcode(st, OP_ALU_MEM)
                    enc.uint_bits("alu", alu_id, 3)
                    enc.index("am:dir", 2, 3)
                    self._put_imm_rv(enc, self._eval(src.expr), plan, role="alu", data_mru=st.data_mru)
                    self._put_mem_op(st, dst, plan)
                    return

            if m == "pushl" and len(ops) == 1 and (
                (isinstance(ops[0], RegOp) and ops[0].cls == "R32") or isinstance(ops[0], (ImmOp, MemOp))
            ):
                self._emit_opcode(st, OP_PUSH)
                self._put_op32_rim(st, ops[0], plan, role="push")
                return

            if m == "popl" and len(ops) == 1 and (
                (isinstance(ops[0], RegOp) and ops[0].cls == "R32") or isinstance(ops[0], MemOp)
            ):
                self._emit_opcode(st, OP_POP)
                self._put_rm32(st, ops[0], plan)
                return

            if m == "leal" and len(ops) == 2 and isinstance(ops[0], MemOp) and isinstance(ops[1], RegOp) and ops[1].cls == "R32":
                self._emit_opcode(st, OP_LEA)
                self._put_mem_op(st, ops[0], plan)
                self._put_r32(st, ops[1])
                return

            if m in ("incl", "decl") and len(ops) == 1 and (
                (isinstance(ops[0], RegOp) and ops[0].cls == "R32") or isinstance(ops[0], MemOp)
            ):
                self._emit_opcode(st, OP_INC_DEC)
                enc.bit("id:dec", 1 if m == "decl" else 0, 1200)
                self._put_rm32(st, ops[0], plan)
                return

            if m == "jmp" and len(ops) == 1 and isinstance(ops[0], MemOp) and self._is_code_target(ops[0], plan):
                lbl = self._eval(ops[0].disp).pos_sym
                assert lbl is not None
                self._emit_opcode(st, OP_JMP_LOOP)
                enc.bit("jl:jmp", 1, 450)
                self._put_branch_tgt(st, plan.code_idx[lbl], len(plan.code_syms))
                return

            if m in LOOP_TO_IDX and len(ops) == 1 and isinstance(ops[0], MemOp) and self._is_code_target(ops[0], plan):
                lbl = self._eval(ops[0].disp).pos_sym
                assert lbl is not None
                self._emit_opcode(st, OP_JMP_LOOP)
                enc.bit("jl:jmp", 0, 450)
                enc.uint_bits("lp:k", LOOP_TO_IDX[m], 2)
                self._put_branch_tgt(st, plan.code_idx[lbl], len(plan.code_syms))
                return

            if m.startswith("j") and m[1:] in COND_CODES and len(ops) == 1 and isinstance(ops[0], MemOp) and self._is_code_target(ops[0], plan):
                lbl = self._eval(ops[0].disp).pos_sym
                assert lbl is not None
                self._emit_opcode(st, OP_JCC)
                enc.uint_bits("cc", COND_CODES[m[1:]], 4)
                self._put_branch_tgt(st, plan.code_idx[lbl], len(plan.code_syms))
                return

            if m in UNARY32_TO_IDX:
                if m in ("cltd", "leave") and len(ops) == 0:
                    self._emit_opcode(st, OP_UNARY_32)
                    enc.index("u32:k", UNARY32_TO_IDX[m], len(UNARY32_LIST))
                    return
                if m not in ("cltd", "leave") and len(ops) == 1 and (
                    (isinstance(ops[0], RegOp) and ops[0].cls == "R32") or isinstance(ops[0], MemOp)
                ):
                    self._emit_opcode(st, OP_UNARY_32)
                    enc.index("u32:k", UNARY32_TO_IDX[m], len(UNARY32_LIST))
                    self._put_rm32(st, ops[0], plan)
                    return

            if m == "imull" and len(ops) in (2, 3) and isinstance(ops[-1], RegOp) and ops[-1].cls == "R32":
                if len(ops) == 2 and not isinstance(ops[0], ImmOp) and (
                    (isinstance(ops[0], RegOp) and ops[0].cls == "R32") or isinstance(ops[0], MemOp)
                ):
                    self._emit_opcode(st, OP_IMUL)
                    enc.index("im:k", 0, 3)
                    self._put_rm32(st, ops[0], plan)
                    self._put_r32(st, ops[1])
                    return
                if len(ops) == 2 and isinstance(ops[0], ImmOp):
                    self._emit_opcode(st, OP_IMUL)
                    enc.index("im:k", 1, 3)
                    self._put_imm_rv(enc, self._eval(ops[0].expr), plan, role="alu", data_mru=st.data_mru)
                    self._put_r32(st, ops[1])
                    return
                if len(ops) == 3 and isinstance(ops[0], ImmOp) and (
                    (isinstance(ops[1], RegOp) and ops[1].cls == "R32") or isinstance(ops[1], MemOp)
                ):
                    self._emit_opcode(st, OP_IMUL)
                    enc.index("im:k", 2, 3)
                    self._put_imm_rv(enc, self._eval(ops[0].expr), plan, role="alu", data_mru=st.data_mru)
                    self._put_rm32(st, ops[1], plan)
                    self._put_r32(st, ops[2])
                    return

            if m in SHIFT32_TO_IDX and len(ops) == 2 and (
                (isinstance(ops[1], RegOp) and ops[1].cls == "R32") or isinstance(ops[1], MemOp)
            ):
                cnt = ops[0]
                if isinstance(cnt, RegOp) and cnt.name == "cl":
                    self._emit_opcode(st, OP_SHIFT_32)
                    enc.uint_bits("sh:op", SHIFT32_TO_IDX[m], 3)
                    enc.index("sh:ck", 0, 3)
                    self._put_rm32(st, ops[1], plan)
                    return
                cval = self._is_const_imm(cnt)
                if cval is not None:
                    self._emit_opcode(st, OP_SHIFT_32)
                    enc.uint_bits("sh:op", SHIFT32_TO_IDX[m], 3)
                    if cval == 1:
                        enc.index("sh:ck", 1, 3)
                    else:
                        enc.index("sh:ck", 2, 3)
                        enc.var_uint("sh:imm", cval & 0xFF)
                    self._put_rm32(st, ops[1], plan)
                    return

            if m in ("movzbl", "movzwl") and len(ops) == 2 and isinstance(ops[1], RegOp) and ops[1].cls == "R32":
                self._emit_opcode(st, OP_BYTE_EXT)
                enc.index("bx:k", 0 if m == "movzbl" else 1, 6)
                self._put_generic_operand(st, ops[0], plan)
                self._put_r32(st, ops[1])
                return
            if m in ("movb", "addb", "cmpb") and len(ops) == 2:
                self._emit_opcode(st, OP_BYTE_EXT)
                enc.index("bx:k", {"movb": 2, "addb": 3, "cmpb": 4}[m], 6)
                self._put_generic_operand(st, ops[0], plan)
                self._put_generic_operand(st, ops[1], plan)
                return
            if m.startswith("set") and m[3:] in COND_CODES and len(ops) == 1:
                self._emit_opcode(st, OP_BYTE_EXT)
                enc.index("bx:k", 5, 6)
                enc.uint_bits("cc", COND_CODES[m[3:]], 4)
                self._put_generic_operand(st, ops[0], plan)
                return

            if m in SSE_SCALAR_TO_IDX and len(ops) == 2:
                self._emit_opcode(st, OP_SSE_FPU)
                enc.bit("sf:sse", 1, 700)
                enc.index("sse:op", SSE_SCALAR_TO_IDX[m], len(SSE_SCALAR_LIST))
                for o in ops:
                    if isinstance(o, RegOp) and o.cls == "XMM":
                        enc.uint_bits("sse:k", 0, 2)
                        enc.uint_bits("xmm", o.num, 3)
                    elif isinstance(o, RegOp) and o.cls == "R32":
                        enc.uint_bits("sse:k", 1, 2)
                        self._put_r32(st, o)
                    elif isinstance(o, MemOp):
                        enc.uint_bits("sse:k", 2, 2)
                        self._put_mem_op(st, o, plan)
                    else:
                        enc.uint_bits("sse:k", 3, 2)
                        self._put_generic_operand(st, o, plan)
                return

            if m in FPU_COMMON_TO_IDX:
                if m == "fxch" and len(ops) == 1 and isinstance(ops[0], RegOp) and ops[0].cls == "ST":
                    self._emit_opcode(st, OP_SSE_FPU)
                    enc.bit("sf:sse", 0, 700)
                    enc.index("fpu:op", FPU_COMMON_TO_IDX[m], len(FPU_COMMON_LIST))
                    enc.uint_bits("fpu:st", ops[0].num, 3)
                    return
                if m != "fxch" and len(ops) == 1 and isinstance(ops[0], MemOp):
                    self._emit_opcode(st, OP_SSE_FPU)
                    enc.bit("sf:sse", 0, 700)
                    enc.index("fpu:op", FPU_COMMON_TO_IDX[m], len(FPU_COMMON_LIST))
                    self._put_mem_op(st, ops[0], plan)
                    return

        # TIER-2 UNIVERSAL FALLBACK
        self._emit_opcode(st, OP_T2_GENERIC)
        if m in MNEMONIC_TO_IDX:
            enc.bit("t2:cat", 1, 1990)
            enc.index("t2:mid", MNEMONIC_TO_IDX[m], len(MNEMONIC_TO_IDX))
        else:
            enc.bit("t2:cat", 0, 1990)
            put_identifier(enc, m, bytearray(), use_lang_model=self.cfg.use_lang_model)

        enc.bit("t2:hpfx", 1 if insn.prefixes else 0, 1850)
        if insn.prefixes:
            enc.var_uint("t2:npfx", len(insn.prefixes) - 1)
            for p in insn.prefixes:
                enc.index("t2:pfx", PREFIX_TO_IDX[p], len(PREFIX_LIST))

        enc.bit("t2:ind", 1 if insn.indirect else 0, 1950)
        enc.index("t2:nops", len(ops), 4)
        for op in ops:
            self._put_generic_operand(st, op, plan)

    def _optimal_parse_block(
        self,
        init_state: CodeEncoderState,
        insns: List[Instruction],
        plan: SymTablePlan,
        prior_keys: List[tuple],
    ) -> Tuple[List[CX86OpEmitter], CodeEncoderState, List[tuple]]:
        n = len(insns)
        slice_keys = [self._canon_insn_key(ins) for ins in insns]
        if n == 0:
            return [], init_state, []

        best_cost: List[float] = [1e18] * (n + 1)
        best_state: List[Optional[CodeEncoderState]] = [None] * (n + 1)
        best_path: List[List[CX86OpEmitter]] = [[] for _ in range(n + 1)]

        best_cost[0] = init_state.enc.bit_cost
        best_state[0] = init_state

        for i in range(n):
            st_i = best_state[i]
            assert st_i is not None
            for nxt_j, emitter in self._candidate_edges_at(insns, i, plan, prior_keys, slice_keys):
                cand_st = st_i.clone()
                emitter(cand_st)
                c = cand_st.enc.bit_cost
                if c < best_cost[nxt_j]:
                    best_cost[nxt_j] = c
                    best_state[nxt_j] = cand_st
                    best_path[nxt_j] = best_path[i] + [emitter]

        final_st = best_state[n]
        assert final_st is not None
        return best_path[n], final_st, slice_keys

    # -----------------------------------------------------------------------
    # Section Data Encoder (with toggleable Idea 5a: Array Progression / Delta)
    # -----------------------------------------------------------------------

    def _encode_data_directive(
        self, enc: StreamEncoder, item: DataDirective, plan: SymTablePlan, str_hist: bytearray
    ) -> None:
        k = item.kind
        if k == "asciz":
            enc.uint_bits("dk", DATA_ASCIZ, 3)
            enc.bit("d:multi", 1 if len(item.values) > 1 else 0, 1990)
            if len(item.values) > 1:
                enc.var_uint("d:cnt", len(item.values) - 2)
            for bv in item.values:
                assert isinstance(bv, bytes)
                put_string_bytes(enc, bv, str_hist, strip_nl_mode=True, use_lang_model=self.cfg.use_lang_model)
            return

        if k == "ascii":
            enc.uint_bits("dk", DATA_ASCII, 3)
            enc.var_uint("d:acnt", len(item.values) - 1)
            for bv in item.values:
                assert isinstance(bv, bytes)
                put_string_bytes(enc, bv, str_hist, strip_nl_mode=False, use_lang_model=self.cfg.use_lang_model)
            return

        if k == "long":
            enc.uint_bits("dk", DATA_LONG, 3)
            nvals = len(item.values)
            enc.var_uint("d:lcnt", nvals - 1)
            rvs = [self._eval(ve) for ve in item.values]  # type: ignore[arg-type]
            if self.cfg.use_array_delta and nvals >= 3 and all(rv.is_const for rv in rvs):
                cvals = [rv.const for rv in rvs]
                step = cvals[1] - cvals[0]
                is_ap = all((cvals[j] - cvals[j - 1]) == step for j in range(2, nvals))
                if is_ap:
                    enc.bit("d:lpat", 1, 1300)
                    enc.bit("d:lap", 1, 1100)
                    enc.var_sint("d:lstart", cvals[0])
                    enc.var_sint("d:lstep", step)
                    return
                deltas = [cvals[j] - cvals[j - 1] for j in range(1, nvals)]
                if sum(abs(d) for d in deltas) < sum(abs(v) for v in cvals[1:]):
                    enc.bit("d:lpat", 1, 1300)
                    enc.bit("d:lap", 0, 1100)
                    enc.var_sint("d:lstart", cvals[0])
                    for d in deltas:
                        enc.var_sint("d:ldel", d)
                    return
                enc.bit("d:lpat", 0, 1300)
            elif self.cfg.use_array_delta and nvals >= 3:
                enc.bit("d:lpat", 0, 1300)
            for rv in rvs:
                self._put_imm_rv(enc, rv, plan, role="data")
            return

        if k == "space":
            enc.uint_bits("dk", DATA_SPACE, 3)
            sz_expr, fill_val = item.values[0], int(item.values[1] or 0)  # type: ignore[arg-type]
            assert isinstance(sz_expr, Expr)
            sz = self._eval(sz_expr).const
            enc.bit("d:sp_f0", 1 if fill_val == 0 else 0, 1990)
            if fill_val != 0:
                enc.uint_bits("d:sp_fb", fill_val & 0xFF, 8)
            if sz % 4 == 0:
                enc.bit("d:sp_m4", 1, 550)
                enc.var_uint("d:sp_w", sz // 4)
            else:
                enc.bit("d:sp_m4", 0, 550)
                enc.var_uint("d:sp_b", sz)
            return

        if k == "float":
            enc.uint_bits("dk", DATA_FLOAT, 3)
            nvals = len(item.values)
            enc.var_uint("d:fcnt", nvals - 1)
            u32s = [struct.unpack("<I", _pack_float_literal("<f", str(fs)))[0] for fs in item.values]
            if self.cfg.use_array_delta and nvals >= 3:
                fvals = [struct.unpack("<f", struct.pack("<I", u))[0] for u in u32s]
                step = fvals[1] - fvals[0]
                try:
                    step_u32 = struct.unpack("<I", struct.pack("<f", step))[0]
                except OverflowError:
                    step_u32 = None
                if step_u32 is not None and (u32s[0] & 0xFFFFF) == 0 and (step_u32 & 0xFFFFF) == 0:
                    start_u32 = (u32s[0] >> 20 & 0xFFF) << 20
                    stored_step_u32 = (step_u32 >> 20 & 0xFFF) << 20
                    f0_stored = struct.unpack("<f", struct.pack("<I", start_u32))[0]
                    fs_stored = struct.unpack("<f", struct.pack("<I", stored_step_u32))[0]
                    try:
                        rebuilt = [
                            struct.unpack("<I", struct.pack("<f", f0_stored + j * fs_stored))[0]
                            for j in range(nvals)
                        ]
                    except OverflowError:
                        rebuilt = []
                    if rebuilt == u32s:
                        enc.bit("d:fap", 1, 1400)
                        enc.uint_bits("d:f_hi12", (start_u32 >> 20) & 0xFFF, 12)
                        enc.uint_bits("d:f_hi12", (stored_step_u32 >> 20) & 0xFFF, 12)
                        return
                enc.bit("d:fap", 0, 1400)
            for u32 in u32s:
                if (u32 & 0xFFFFF) == 0:
                    enc.bit("d:f_short", 1, 650)
                    enc.uint_bits("d:f_hi12", (u32 >> 20) & 0xFFF, 12)
                else:
                    enc.bit("d:f_short", 0, 650)
                    enc.uint_bits("d:f_u32", u32, 32)
            return

        if k == "double":
            enc.uint_bits("dk", DATA_DOUBLE, 3)
            enc.var_uint("d:dcnt", len(item.values) - 1)
            for ds in item.values:
                u64 = struct.unpack("<Q", _pack_float_literal("<d", str(ds)))[0]
                if (u64 & 0xFFFFFFFFFFFF) == 0:
                    enc.bit("d:d_short", 1, 1024)
                    enc.uint_bits("d:d_hi16", (u64 >> 48) & 0xFFFF, 16)
                else:
                    enc.bit("d:d_short", 0, 1024)
                    enc.uint_bits("d:d_lo", u64 & 0xFFFFFFFF, 32)
                    enc.uint_bits("d:d_hi", (u64 >> 32) & 0xFFFFFFFF, 32)
            return

        if k in ("byte", "word", "quad"):
            enc.uint_bits("dk", DATA_SMALL, 3)
            sub_k = {"byte": 0, "word": 1, "quad": 2}[k]
            enc.index("d:sm_k", sub_k, 3)
            enc.var_uint("d:sm_c", len(item.values) - 1)
            for ve in item.values:
                assert isinstance(ve, Expr)
                rv = self._eval(ve)
                if k == "quad":
                    enc.var_uint("d:qval", rv.const & 0xFFFFFFFFFFFFFFFF)
                else:
                    self._put_imm_rv(enc, rv, plan, role="data")
            return

        if k in ("balign", "p2align"):
            enc.uint_bits("dk", DATA_ALIGN, 3)
            enc.bit("d:p2", 1 if k == "p2align" else 0, 1850)
            al_expr, fill_opt = item.values[0], item.values[1]
            assert isinstance(al_expr, Expr)
            al_val = self._eval(al_expr).const
            enc.var_uint("d:alv", al_val)
            enc.bit("d:hf", 1 if fill_opt is not None else 0, 1950)
            if fill_opt is not None:
                enc.uint_bits("d:fb", int(fill_opt) & 0xFF, 8)
            return

        raise ValueError(f"Unsupported DataDirective kind {k}")

    def _put_sym_meta_and_name(self, enc: StreamEncoder, is_code: bool, name: str, str_hist: bytearray) -> None:
        tag = "csym" if is_code else "dsym"
        meta = self.module.sym_meta.get(name)
        binding = meta.binding if meta else "local"
        vis = meta.visibility if meta else "default"
        need_name = self.preserve_local_names or binding != "local" or vis != "default"
        if not need_name:
            enc.bit(f"{tag}:named", 0, 1880)
            return
        enc.bit(f"{tag}:named", 1, 1880)
        if binding == "global":
            enc.bit("sym:b_glob", 1, 550)
        else:
            enc.bit("sym:b_glob", 0, 550)
            enc.bit("sym:b_loc", 1 if binding == "local" else 0, 500)
        enc.bit("sym:vis_hid", 1 if vis == "hidden" else 0, 1920)
        put_identifier(enc, name, str_hist, use_lang_model=self.cfg.use_lang_model)

    def encode(self) -> bytes:
        referenced = self._collect_referenced_symbols()
        std_layout = self._is_standard_sections_layout()
        sections = self._ordered_sections(std_layout)
        plan = self._build_sym_plan(sections, referenced)
        str_hist = bytearray()

        default_main = False
        if plan.code_syms and plan.code_syms[0] == "main":
            mmeta = self.module.sym_meta.get("main")
            if mmeta and mmeta.binding == "global" and mmeta.visibility == "default":
                default_main = True

        enc = StreamEncoder(raw_mode=self.raw_bits)

        enc.bit("hdr:pln", 1 if self.preserve_local_names else 0, 2020)
        enc.bit("hdr:std", 1 if std_layout else 0, 40)
        enc.bit("hdr:main", 1 if default_main else 0, 90)

        if std_layout:
            sec_names = {s.name for s in sections}
            enc.bit("sh:ro", 1 if ".rodata" in sec_names else 0, 750)
            enc.bit("sh:da", 1 if ".data" in sec_names else 0, 1250)
            enc.bit("sh:bs", 1 if ".bss" in sec_names else 0, 1450)
        else:
            enc.var_uint("sh:cnt", len(sections))
            for sec in sections:
                put_string_bytes(enc, sec.name.encode("utf-8"), str_hist, use_lang_model=self.cfg.use_lang_model)
                put_string_bytes(enc, sec.flags.encode("utf-8"), str_hist, use_lang_model=self.cfg.use_lang_model)
                enc.bit("sh:nb", 1 if sec.nobits else 0)
                enc.bit("sh:entnz", 1 if sec.entsize else 0, 1900)
                if sec.entsize:
                    enc.var_uint("sh:ent", sec.entsize)

        code_start = 1 if default_main else 0
        enc.var_uint("st:ncode", len(plan.code_syms) - code_start)
        for sname in plan.code_syms[code_start:]:
            self._put_sym_meta_and_name(enc, True, sname, str_hist)

        has_any_data_sec = any(not ("x" in s.flags and not s.nobits) for s in sections)
        if has_any_data_sec:
            enc.var_uint("st:ndata", len(plan.data_syms))
            for sname in plan.data_syms:
                self._put_sym_meta_and_name(enc, False, sname, str_hist)

        enc.var_uint("st:nabi", len(plan.abi_ext_syms))
        prev_abi_idx = 0
        for sname in plan.abi_ext_syms:
            cur_idx = STD_ABI_SYM_TO_IDX[sname]
            enc.var_uint("st:abid", cur_idx - prev_abi_idx)
            prev_abi_idx = cur_idx + 1
            meta = self.module.sym_meta.get(sname)
            is_sp = meta is not None and (meta.binding == "weak" or meta.visibility == "hidden")
            enc.bit("st:esp", 1 if is_sp else 0, 2020)
            if is_sp and meta is not None:
                enc.bit("st:ewk", 1 if meta.binding == "weak" else 0)
                enc.bit("st:ehd", 1 if meta.visibility == "hidden" else 0)

        enc.bit("st:hcust", 1 if len(plan.custom_ext_syms) > 0 else 0, 1980)
        if len(plan.custom_ext_syms) > 0:
            enc.var_uint("st:ncust", len(plan.custom_ext_syms) - 1)
            for sname in plan.custom_ext_syms:
                put_identifier(enc, sname, str_hist, use_lang_model=self.cfg.use_lang_model)
                meta = self.module.sym_meta.get(sname)
                is_sp = meta is not None and (meta.binding == "weak" or meta.visibility == "hidden")
                enc.bit("st:esp", 1 if is_sp else 0, 2020)
                if is_sp and meta is not None:
                    enc.bit("st:ewk", 1 if meta.binding == "weak" else 0)
                    enc.bit("st:ehd", 1 if meta.visibility == "hidden" else 0)

        next_code_lbl_cursor = 0
        next_data_lbl_cursor = 0
        num_code_secs = sum(1 for s in sections if ("x" in s.flags and not s.nobits))

        for sec in sections:
            is_code = "x" in sec.flags and not sec.nobits
            if not is_code:
                pending_lbls = 0
                data_entries: List[Tuple[int, DataDirective]] = []
                for it in sec.items:
                    if isinstance(it, LabelDef):
                        if self._keep_label(it.name, referenced):
                            pending_lbls += 1
                    elif isinstance(it, DataDirective):
                        data_entries.append((pending_lbls, it))
                        pending_lbls = 0
                has_eof_lbls = pending_lbls > 0

                enc.var_uint("ds:nitems", len(data_entries))
                rem_sec_data_lbls = len(plan.data_syms) - next_data_lbl_cursor
                for nlbl, ditem in data_entries:
                    if rem_sec_data_lbls > 0:
                        if nlbl == 1:
                            enc.bit("ds:lbl1", 1, 350)
                        else:
                            enc.bit("ds:lbl1", 0, 350)
                            enc.var_uint("ds:lbln", nlbl)
                        next_data_lbl_cursor += nlbl
                        rem_sec_data_lbls -= nlbl

                    if sec.nobits and ditem.kind == "space" and int(ditem.values[1] or 0) == 0:  # type: ignore[arg-type]
                        enc.bit("bss:sp", 1, 150)
                        sz_e = ditem.values[0]
                        assert isinstance(sz_e, Expr)
                        sz = self._eval(sz_e).const
                        if sz % 4 == 0:
                            enc.bit("bss:m4", 1, 400)
                            enc.var_uint("bss:w", sz // 4)
                        else:
                            enc.bit("bss:m4", 0, 400)
                            enc.var_uint("bss:b", sz)
                    else:
                        if sec.nobits:
                            enc.bit("bss:sp", 0, 150)
                        self._encode_data_directive(enc, ditem, plan, str_hist)

                if rem_sec_data_lbls > 0:
                    enc.bit("ds:eofl", 1 if has_eof_lbls else 0, 2000)
                    if has_eof_lbls:
                        enc.var_uint("ds:eoflc", pending_lbls - 1)
                        next_data_lbl_cursor += pending_lbls
            else:
                has_inline_data = any(isinstance(it, DataDirective) for it in sec.items)
                enc.bit("cs:hdata", 1 if has_inline_data else 0, 2030)

                segments: List[Tuple[int, Union[List[Instruction], DataDirective]]] = []
                pending_lbls = 0
                cur_slice: List[Instruction] = []
                for it in sec.items:
                    if isinstance(it, LabelDef):
                        if self._keep_label(it.name, referenced):
                            if cur_slice:
                                segments.append((pending_lbls, cur_slice))
                                cur_slice = []
                                pending_lbls = 0
                            pending_lbls += 1
                    elif isinstance(it, Instruction):
                        cur_slice.append(it)
                    elif isinstance(it, DataDirective):
                        if cur_slice:
                            segments.append((pending_lbls, cur_slice))
                            cur_slice = []
                            pending_lbls = 0
                        segments.append((pending_lbls, it))
                        pending_lbls = 0
                if cur_slice:
                    segments.append((pending_lbls, cur_slice))
                    pending_lbls = 0
                trailing_lbls = pending_lbls

                init_dmru = list(range(len(plan.data_syms)))

                if not has_inline_data:
                    sim_state = CodeEncoderState(enc.clone(), list(INIT_MRU_R32), list(init_dmru), 0, 0, next_code_lbl_cursor)
                    flat_ops: List[Tuple[int, CX86OpEmitter]] = []
                    prior_keys: List[tuple] = []
                    for nlbl, payload in segments:
                        assert isinstance(payload, list)
                        sim_state.cur_lbl += nlbl
                        emitters, sim_state, skeys = self._optimal_parse_block(sim_state, payload, plan, prior_keys)
                        prior_keys.extend(skeys)
                        for e_idx, em in enumerate(emitters):
                            flat_ops.append((nlbl if e_idx == 0 else 0, em))

                    total_ops = len(flat_ops)
                    enc.var_uint("cs:ntot", total_ops)
                    sec_code_lbl_total = sum(nl for nl, _ in flat_ops) + trailing_lbls
                    if num_code_secs > 1:
                        enc.var_uint("cs:scl", sec_code_lbl_total)

                    if sec_code_lbl_total > 0:
                        enc.bit("cs:eofl", 1 if trailing_lbls > 0 else 0, 2020)
                        if trailing_lbls > 0:
                            enc.var_uint("cs:eoflc", trailing_lbls - 1)
                    inline_lbls_rem = sec_code_lbl_total - trailing_lbls

                    live_state = CodeEncoderState(enc, list(INIT_MRU_R32), list(init_dmru), 0, 0, next_code_lbl_cursor)
                    for op_idx, (nlbl, emitter) in enumerate(flat_ops):
                        rem_slots = total_ops - op_idx
                        if inline_lbls_rem > 0:
                            if rem_slots == 1:
                                assert nlbl == inline_lbls_rem
                            else:
                                if op_idx == 0:
                                    enc.bit("cs:hl0", 1 if nlbl > 0 else 0, 40)
                                else:
                                    p0_12 = max(32, min(4064, int(round(4096.0 * (1.0 - inline_lbls_rem / rem_slots)))))
                                    enc.bit_exact(1 if nlbl > 0 else 0, p0_12)
                                if nlbl > 0 and inline_lbls_rem > 1:
                                    if nlbl == 1:
                                        enc.bit("cs:l1", 1, 50)
                                    else:
                                        enc.bit("cs:l1", 0, 50)
                                        enc.index("cs:lm", nlbl - 2, inline_lbls_rem - 1)
                            inline_lbls_rem -= nlbl
                            next_code_lbl_cursor += nlbl
                            live_state.cur_lbl = next_code_lbl_cursor

                        emitter(live_state)

                    next_code_lbl_cursor += trailing_lbls
                else:
                    enc.var_uint("cs:nseg", len(segments))
                    live_state = CodeEncoderState(enc, list(INIT_MRU_R32), list(init_dmru), 0, 0, next_code_lbl_cursor)
                    prior_keys = []
                    for nlbl, payload in segments:
                        enc.var_uint("cs:slbl", nlbl)
                        next_code_lbl_cursor += nlbl
                        live_state.cur_lbl = next_code_lbl_cursor
                        if isinstance(payload, DataDirective):
                            enc.bit("cs:is_ins", 0, 1024)
                            self._encode_data_directive(enc, payload, plan, str_hist)
                        else:
                            enc.bit("cs:is_ins", 1, 1024)
                            emitters, _, skeys = self._optimal_parse_block(live_state.clone(), payload, plan, prior_keys)
                            prior_keys.extend(skeys)
                            enc.var_uint("cs:ncx", len(emitters) - 1)
                            for em in emitters:
                                em(live_state)
                    enc.var_uint("cs:teofl", trailing_lbls)
                    next_code_lbl_cursor += trailing_lbls

        assert next_code_lbl_cursor == len(plan.code_syms)
        assert next_data_lbl_cursor == len(plan.data_syms)

        return enc.finish()


def encode_att_to_cx86(
    source: str,
    preserve_local_names: bool = False,
    raw_bits: bool = False,
    config: CX86Config = DEFAULT_CONFIG,
) -> bytes:
    mod = parse_att_assembly(source)
    return CX86Coder(mod, preserve_local_names=preserve_local_names, raw_bits=raw_bits, config=config).encode()
